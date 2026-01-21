import os
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# 1. Load Config
load_dotenv()
CHROMA_HOST = os.getenv("CHROMA_HOST")
CHROMA_PORT = int(os.getenv("CHROMA_PORT"))
EMBED_MODEL = os.getenv("EMBED_MODEL")

def test_brain():
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    collection = client.get_collection("email_archive")
    model = SentenceTransformer(EMBED_MODEL)
    
    # 3. The Query
    query_text = "deadlines for project submissions"
    print(f"Searching for: '{query_text}'")
    
    # 4. Generate Vector for the Query
    query_vector = model.encode(query_text).tolist()
    
    # 5. Ask Chroma
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=3  # Give me the top 3 matches
    )
    
    # 6. Show Results
    print("\n--- TOP MATCHES ---")
    for i, doc in enumerate(results['documents'][0]):
        meta = results['metadatas'][0][i]
        print(f"\n[Result {i+1}]")
        print(f"Subject: {meta.get('subject', 'N/A')}")
        print(f"From:    {meta.get('sender', 'N/A')}")
        print(f"Snippet: {doc[:200]}...") # Show first 200 chars

if __name__ == "__main__":
    test_brain()