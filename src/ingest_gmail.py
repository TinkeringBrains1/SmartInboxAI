import os
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
import base64
from bs4 import BeautifulSoup
import re

# --- CONFIGURATION ---
load_dotenv()

CHROMA_HOST = os.getenv("CHROMA_HOST")
CHROMA_PORT = int(os.getenv("CHROMA_PORT"))
EMBED_MODEL = os.getenv("EMBED_MODEL")
SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']

def compress_text(text):
    """Collapses multiple spaces and newlines into one space."""
    if not text:
        return ""
    return re.sub(r'\s+', ' ', text).strip()

def get_gmail_service():
    """Authenticates with Gmail."""
    creds = None
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file('src/credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
    return build('gmail', 'v1', credentials=creds)

def clean_body(payload):
    """Extracts text from email body (handles HTML)."""
    try:
        if 'parts' in payload:
            for part in payload['parts']:
                if part['mimeType'] == 'text/plain':
                    data = part['body'].get('data')
                    if data:
                        return base64.urlsafe_b64decode(data).decode()
        elif 'body' in payload:
             data = payload['body'].get('data')
             if data:
                 return base64.urlsafe_b64decode(data).decode()
    except Exception:
        return ""
    return ""

def ingest_real_mail():
    chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    # Delete old real-data collection if exists to avoid duplicates for now
    try:
        chroma_client.delete_collection("personal_inbox")
    except:
        pass
    collection = chroma_client.create_collection("personal_inbox")
    model = SentenceTransformer(EMBED_MODEL)
    
    # 2. Connect to Gmail
    print("PARSING REAL EMAILS FROM GMAIL")
    service = get_gmail_service()
    
    # FETCH SETTINGS: Get last 50 emails
    results = service.users().messages().list(userId='me', maxResults=50).execute()
    messages = results.get('messages', [])
    
    print(f"Found {len(messages)} emails. Processing...")
    
    documents = []
    metadatas = []
    ids = []
    
    for msg_meta in messages:
        try:
            msg = service.users().messages().get(userId='me', id=msg_meta['id']).execute()
            payload = msg['payload']
            headers = payload.get("headers", [])
            
            subject = next((h['value'] for h in headers if h['name'] == 'Subject'), "No Subject")
            sender = next((h['value'] for h in headers if h['name'] == 'From'), "Unknown")
            date = next((h['value'] for h in headers if h['name'] == 'Date'), "Unknown")
            
            # Get body
            # Get body
            snippet = msg.get('snippet', '')
            full_body = clean_body(payload) or snippet

            # --- NEW: Compress the text so "Dear Student [100 lines] Grade" becomes "Dear Student Grade" ---
            compressed_body = compress_text(full_body)

            # Combine (Increased limit to 2000 chars now that space is saved)
            combined_text = f"Subject: {subject} | From: {sender} | Content: {compressed_body[:2000]}"

            documents.append(combined_text)
            # We now save the compressed snippet so the UI doesn't look empty
            metadatas.append({"subject": subject, "sender": sender, "date": date, "snippet": compressed_body[:300]})
            ids.append(msg_meta['id'])
            
            print(f"   -> Processed: {subject[:30]}...")
            
        except Exception as e:
            print(f"Skipped an email due to error: {e}")

    # 3. Vectorize & Save
    if documents:
        # Generate Embeddings
        embeddings = model.encode(documents).tolist()
        
        collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        print("DONE!")
    else:
        print("No emails found.")

if __name__ == "__main__":
    ingest_real_mail()