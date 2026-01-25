import streamlit as st
import google.generativeai as genai
import chromadb
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv

# --- CONFIGURATION ---
st.set_page_config(page_title="SmartInboxAI", page_icon="📧", layout="wide")
load_dotenv()

# Load Secrets
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
CHROMA_HOST = os.getenv("CHROMA_HOST")
CHROMA_PORT = int(os.getenv("CHROMA_PORT"))
EMBED_MODEL = os.getenv("EMBED_MODEL")

# Configure Gemini
if GEMINI_KEY:
    genai.configure(api_key=GEMINI_KEY)
    llm = genai.GenerativeModel('gemini-2.5-flash-lite')
else:
    st.error("Missing GEMINI_API_KEY in .env file!")
    st.stop()

# --- BACKEND CONNECTION ---
@st.cache_resource
def load_brain():
    """Connects to ChromaDB and loads the Neural Network."""
    try:
        # 1. Connect to Database
        client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        # We use 'get_or_create' to avoid errors if the collection is missing
        collection = client.get_or_create_collection("personal_inbox")
        
        # 2. Load Model
        model = SentenceTransformer(EMBED_MODEL)
        return collection, model
    except Exception as e:
        st.error(f" Connection Error: {e}")
        st.stop()

collection, embed_model = load_brain()

def vector_search(query, n_results=5):
    """Finds emails relevant to the user's query."""
    vec = embed_model.encode(query).tolist()
    results = collection.query(query_embeddings=[vec], n_results=n_results)
    
    clean_results = []
    if results['documents']:
        for i in range(len(results['documents'][0])):
            clean_results.append({
                "subject": results['metadatas'][0][i].get("subject", "No Subject"),
                "sender": results['metadatas'][0][i].get("sender", "Unknown"),
                "snippet": results['documents'][0][i], # The full text we stored
                "score": results['distances'][0][i]
            })
    return clean_results

def ask_gemini_with_context(user_question):
    """The RAG Pipeline: Search -> Context -> Answer."""
    
    # 1. Search the Brain for relevant emails
    relevant_emails = vector_search(user_question, n_results=5)
    
    if not relevant_emails:
        return "I couldn't find any emails in your inbox related to that.", ""

    # 2. Prepare the context block for the AI
    context_text = "\n\n".join([
        f"--- EMAIL {i+1} ---\nFrom: {e['sender']}\nSubject: {e['subject']}\nContent: {e['snippet']}" 
        for i, e in enumerate(relevant_emails)
    ])
    
    # 3. Construct the Prompt
    prompt = f"""
    You are SmartInboxAI, a smart email assistant.
    The user asked: "{user_question}"

    Here is the RELEVANT CONTEXT from their inbox:
    {context_text}

    INSTRUCTIONS:
    1. Answer the user's question directly using ONLY the context above.
    2. If the answer isn't in the emails, say "I don't see that in the emails you provided."
    3. Be professional and concise.
    """
    
    # 4. Get Answer
    try:
        response = llm.generate_content(prompt)
        return response.text, context_text
    except Exception as e:
        return f"AI Error: {str(e)}", ""

# --- UI LAYOUT ---

st.title("SmartInboxAI")

# SIDEBAR: Smart Filters
with st.sidebar:
    st.header("Filters")
    filter_mode = st.radio("View:", ["All Mail", "Important / Urgent", "Tasks & To-Dos", "Potential Spam"])
    st.markdown("---")
    st.caption(f"Connected to: {CHROMA_HOST}")

# MAIN COLUMNS
col_left, col_right = st.columns([1.3, 1])

# --- EMAIL FEED ---
with col_left:
    st.subheader("Inbox Feed")
    
    # Logic for Filters
    if filter_mode == "Important / Urgent":
        query = "urgent deadline high priority immediate action overdue"
        st.info("Showing Urgent Items")
    elif filter_mode == "Tasks & To-Dos":
        query = "please schedule assignment task to-do homework submit by"
        st.info("Showing Tasks")
    elif filter_mode == "Potential Spam":
        query = "lottery wire transfer inheritance nigerian bank password"
        st.warning("Showing Suspicious Items")
    else:
        query = "recent conversations"
    
    # Run Search
    results = vector_search(query, n_results=10)
    
    if not results:
        st.write("No emails found. (Try running `python src/ingest_gmail.py` again!)")
    
    for email in results:
        with st.expander(f"{email['subject']}"):
            st.caption(f"From: {email['sender']}")
            st.write(email['snippet'])

# --- CHATBOT ---
with col_right:
    st.subheader("SmartInboxAI Chat")
    
    # Chat Input
    user_input = st.chat_input("Ask about your emails")
    
    # Session State to hold chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Handle New Input
    if user_input:
        # 1. Show User Message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.write(user_input)
        
        # 2. Get AI Response 
        with st.spinner("Reading your emails"):
            answer, context_used = ask_gemini_with_context(user_input)
        
        # 3. Show AI Response
        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.write(answer)
            with st.expander("Look at the emails being read"):
                st.text(context_used)
