from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
import chromadb

# --- CONFIGURATION ---
MODEL_PATH = "./models/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf"
CHROMA_HOST = "vector_db" # Hostname in Docker
CHROMA_PORT = 8000

app = FastAPI(title="Smart Inbox Brain")

# n_ctx=2048 allows the model to read long email threads
llm = Llama(model_path=MODEL_PATH, n_ctx=2048, verbose=False)

print("🔎 Loading Embedding Model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

print("🔌 Connecting to Memory...")
chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
# Safer method: Get it if it exists, otherwise create an empty one
collection = chroma_client.get_or_create_collection("email_archive")

class QueryRequest(BaseModel):
    question: str

@app.post("/ask")
def ask_inbox(request: QueryRequest):
    """
    RAG Pipeline: Retrieve relevant emails -> Generate Answer
    """
    # 1. Embed the user's question
    query_vec = embedder.encode(request.question).tolist()
    
    # 2. Retrieve top 3 relevant emails
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=3
    )
    
    # 3. Construct Context
    context_text = ""
    for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
        context_text += f"Email from {meta['sender']}: {doc}\n---\n"
    
    # 4. Generate Answer with LLM
    prompt = f"""
    [INST] You are a helpful inbox assistant. Answer the question based ONLY on the emails below.
    
    EMAILS:
    {context_text}
    
    QUESTION: {request.question}
    [/INST]
    """
    
    output = llm(prompt, max_tokens=200, stop=["[INST]"], echo=False)
    
    return {
        "answer": output['choices'][0]['text'].strip(),
        "sources": results['metadatas'][0]
    }

@app.get("/health")
def health_check():
    return {"status": "ACTIVE"}