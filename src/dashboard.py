import streamlit as st
import google.generativeai as genai
import chromadb
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv

# --- CONFIGURATION ---
load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
CHROMA_HOST = os.getenv("CHROMA_HOST")
CHROMA_PORT = int(os.getenv("CHROMA_PORT"))
EMBED_MODEL = os.getenv("EMBED_MODEL")

# Configure Gemini
if GEMINI_KEY:
    genai.configure(api_key=GEMINI_KEY)
    llm = genai.GenerativeModel('gemini-1.5-flash')
else:
    st.error("Missing GEMINI_API_KEY in .env file!")

# Page Config
st.set_page_config(page_title="SMARTINBOXAI", page_icon="📧", layout="wide")

# --- BACKEND FUNCTIONS ---

# @st.cache_resource
def load_brain():
    """Connects to the Brain (Chroma) and Model once."""
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    
    # CRITICAL FIX: Look for 'personal_inbox' (Your Gmail), not 'email_archive'
    try:
        collection = client.get_collection("personal_inbox")
    except Exception:
        # Fallback if ingestion hasn't run yet
        st.warning("No Inbox Found! Did you run 'python src/ingest_gmail.py'?")
        collection = client.get_or_create_collection("personal_inbox")
        
    model = SentenceTransformer(EMBED_MODEL)
    return collection, model

# Load resources (Cached so it doesn't reload every click)
collection, embed_model = load_brain()

def vector_search(query, n_results=5):
    """Searches your inbox for meaning."""
    # Convert query to numbers
    vec = embed_model.encode(query).tolist()
    
    # Search DB
    results = collection.query(query_embeddings=[vec], n_results=n_results)
    
    clean_results = []
    if results['documents']:
        for i in range(len(results['documents'][0])):
            clean_results.append({
                "subject": results['metadatas'][0][i].get("subject", "No Subject"),
                "sender": results['metadatas'][0][i].get("sender", "Unknown"),
                "snippet": results['documents'][0][i], # The full text text we stored
                "score": results['distances'][0][i]
            })
    return clean_results

def ask_gemini(user_question, context_emails):
    """Sends the emails + question to Gemini."""
    prompt = f"""
    You are Jeevan AI, a helpful personal email assistant.
    Here are some emails from the user's inbox:
    
    {context_emails}
    
    User Question: {user_question}
    
    Answer the user based ONLY on the emails above. 
    If the answer isn't in the emails, say "I couldn't find that in your recent emails."
    """
    try:
        response = llm.generate_content(prompt)
        return response.text
    except Exception as e:
        return f" AI Error: {str(e)}"

# --- UI LAYOUT ---

st.title("SMARTINBOXAI")

# SIDEBAR: Smart Filters
with st.sidebar:
    st.header("Quick Filters")