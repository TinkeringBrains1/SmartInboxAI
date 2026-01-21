import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# --- CONFIGURATION ---
load_dotenv()

# Initialize the App
app = FastAPI(
    title="SmartInboxAI", 
    version="1.0",
    description="API for searching and analyzing mails"
)

# Load Environment Variables
CHROMA_HOST = os.getenv("CHROMA_HOST")
CHROMA_PORT = int(os.getenv("CHROMA_PORT"))
EMBED_MODEL = os.getenv("EMBED_MODEL")

# --- LOAD RESOURCES ---

# 1. Load the AI Model
model = SentenceTransformer(EMBED_MODEL)

# 2. Connect to Vector Database
chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
collection = chroma_client.get_collection("email_archive")

# --- DATA MODELS ---
# This defines what the user sends to us
class SearchQuery(BaseModel):
    query: str
    limit: int = 5

# --- API ENDPOINTS ---

@app.get("/")
def home():
    """Simple check to see if server is alive."""
    return {"status": "online", "message": "Jeevan AI is ready."}

@app.post("/search")
async def search_emails(payload: SearchQuery):
    """
    Semantic Search Endpoint.
    Takes a query (text) and returns the most relevant emails.
    """
    try:
        # 1. Convert the text query into numbers (Vector)
        query_vector = model.encode(payload.query).tolist()
        
        # 2. Ask the Database for the closest matches
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=payload.limit
        )
        
        # 3. Format the messy database result into clean JSON
        clean_results = []
        
        # Check if we found anything
        if results['documents']:
            # Loop through the matches found
            for i in range(len(results['documents'][0])):
                clean_results.append({
                    "subject": results['metadatas'][0][i].get('subject', 'No Subject'),
                    "sender": results['metadatas'][0][i].get('sender', 'Unknown'),
                    "snippet": results['documents'][0][i][:300] + "...", # First 300 chars
                    "score": results['distances'][0][i]  # Distance score (lower is usually better)
                })
        
        return {
            "query": payload.query,
            "count": len(clean_results),
            "results": clean_results
        }

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))