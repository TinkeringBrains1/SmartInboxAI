import os
import pandas as pd
import chromadb
import uuid
import time
from sqlalchemy import create_engine, Column, String, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from dotenv import load_dotenv  # <--- NEW: Imports the environment loader

# 1. Load the .env file immediately
load_dotenv()

# --- CONFIGURATION (Dynamic from .env) ---
PARQUET_FILE = os.getenv("PARQUET_FILE")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL")

# Construct DB URL safely
DB_USER = os.getenv("POSTGRES_USER")
DB_PASS = os.getenv("POSTGRES_PASSWORD")
DB_HOST = os.getenv("POSTGRES_HOST")
DB_PORT = os.getenv("POSTGRES_PORT")
DB_NAME = os.getenv("POSTGRES_DB",)

DB_URL = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# Chroma Configuration
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT")) # Must be integer

# --- SQL DATABASE SETUP ---
Base = declarative_base()

class EmailMeta(Base):
    __tablename__ = "emails"
    id = Column(String, primary_key=True)
    date = Column(String)
    sender = Column(String)
    subject = Column(String)
    body = Column(Text)
    category = Column(String, default="Unprocessed")

# --- MAIN INGESTION LOGIC ---
def main():
    print("Starting Ingestion Protocol...")
    print(f"Configuration: Using DB at {DB_HOST} and Chroma at {CHROMA_HOST}")

    # 1. Load Data
    if not os.path.exists(PARQUET_FILE):
        print(f"Error: File '{PARQUET_FILE}' not found.")
        return

    print(f"Reading {PARQUET_FILE}...")
    try:
        df = pd.read_parquet(PARQUET_FILE)
        # Sanitization
        df['subject'] = df['subject'].fillna("(No Subject)")
        df['body'] = df['body'].fillna("")
        df['from'] = df['from'].fillna("Unknown")
        print(f"Loaded {len(df)} emails.")
    except Exception as e:
        print(f"Error reading Parquet: {e}")
        return

    # 2. Connect to Docker Databases
    print("Connecting to Docker Brain...")
    
    # Postgres Connection
    try:
        engine = create_engine(DB_URL)
        Base.metadata.create_all(engine) 
        Session = sessionmaker(bind=engine)
        session = Session()
        print("   -> SQL Database Connected.")
    except Exception as e:
        print(f"SQL Connection Failed: {e}")
        return

    # ChromaDB Connection
    try:
        chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        # Optional: Reset collection for a clean slate
        try:
            chroma_client.delete_collection("email_archive")
            print("   -> Cleared old memories.")
        except:
            pass # Collection didn't exist, which is fine
        
        collection = chroma_client.create_collection(name="email_archive")
        print("   -> Vector Database Connected.")
    except Exception as e:
        print(f"ChromaDB Connection Failed: {e}")
        return

    # 3. Load Embedding Model
    print(f"Loading AI Model ({EMBED_MODEL_NAME})...")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    # 4. Processing Loop
    print("🌊 Streaming data into the Brain...")
    batch_size = 100
    
    # Using tqdm for a nice progress bar
    for i in tqdm(range(0, len(df), batch_size), desc="Ingesting"):
        batch = df.iloc[i : i + batch_size]
        
        ids = []
        documents = []
        metadatas = []
        sql_objects = []

        for _, row in batch.iterrows():
            email_id = str(uuid.uuid4())
            
            # Combine for AI Reading (Subject + first 2000 chars of body)
            text_content = f"Subject: {row['subject']}\n\n{row['body'][:2000]}"
            
            ids.append(email_id)
            documents.append(text_content)
            
            # Metadata for filtering
            metadatas.append({
                "subject": str(row['subject'])[:100], 
                "sender": str(row['from'])[:100]
            })

            # Full storage for retrieval
            sql_objects.append(EmailMeta(
                id=email_id,
                date=str(row['date']),
                sender=str(row['from']),
                subject=str(row['subject']),
                body=str(row['body'])
            ))

        # Embed and Push
        if documents:
            # Generate Vectors
            embeddings = model.encode(documents).tolist()

            # Save to Vector DB
            collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents
            )

            # Save to SQL DB
            session.add_all(sql_objects)
            session.commit()

    print("\n DONE.")
    print(f" Successfully indexed {len(df)} emails.")

if __name__ == "__main__":
    main()