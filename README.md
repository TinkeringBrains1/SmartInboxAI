## **SmartInboxAI : RAG GenAI Email Assistant**

## **Overview**

SmartInboxAI represents a cognitive engine for personal email management. Unlike traditional keyword-based search methods, this application utilizes **Vector Embeddings** to interpret the semantic meaning of email content.

The system is built upon a **RAG (Retrieval-Augmented Generation) Architecture**:

1. **Ingestion:** Securely fetches emails via the Gmail API.  
2. **Vectorization:** Processes and stores email content in a local ChromaDB instance using the all-MiniLM-L6-v2 model.  
3. **Retrieval:** Identifies relevant context based on user queries using cosine similarity.  
4. **Generation:** Synthesizes natural language responses using Google's Gemini 1.5 Flash Large Language Model (LLM).

## **Key Capabilities**

* **Semantic Search:** Enables content discovery based on meaning and context rather than exact subject line matches.  
* **AI Chat Assistant:** Facilitates natural language queries regarding inbox content, including summarization, deadline tracking, and action item extraction.  
* **Zero-Shot Filtering:** Categorizes emails by intent (e.g., "Urgent," "Tasks," "Spam") utilizing semantic proximity rather than pre-trained classifiers.  
* **Privacy-First Architecture:** Ensures data sovereignty by storing email vectors in a local ChromaDB instance rather than external cloud storage.  
* **Data Cleaning Pipeline:** Implements intelligent whitespace compression to normalize poorly formatted automated correspondence.

## **Technical Stack**

* **Language:** Python 3.10+  
* **Large Language Model:** Google Gemini 1.5 Flash  
* **Embedding Model:** all-MiniLM-L6-v2 (Hugging Face)  
* **Vector Database:** ChromaDB (Containerized via Docker, v0.5.23)  
* **Metadata Storage:** PostgreSQL (Containerized via Docker)  
* **Frontend Framework:** Streamlit  
* **Authentication:** OAuth 2.0 (Google Cloud Platform)

## **Installation and Setup**

### **1\. Prerequisites**

* Python 3.10 or higher  
* Docker Desktop (required for the database containers)  
* Google Cloud Project with the **Gmail API** enabled

### **2\. Repository Setup**

Clone the repository and navigate to the project directory:

```bash
git clone \[https://github.com/yourusername/smartinboxai.git\](https://github.com/yourusername/smartinboxai.git)  
cd smartinboxai
```

### **3\. Dependency Installation**

Execute the following commands to install the required packages. Note the specific numpy version requirement to prevent compatibility issues.

```bash
pip install "numpy\<2.0"  
pip install \-r requirements.txt
```

### **4\. Environment Configuration**

Create a .env file in the root directory with the following variables:  

```bash
GEMINI\_API\_KEY=AIzaSy... (Obtain from Google AI Studio)  
CHROMA\_HOST=localhost  
CHROMA\_PORT=8000  
EMBED\_MODEL=all-MiniLM-L6-v2
```

### **5\. Google OAuth Configuration**

1. Navigate to the [Google Cloud Console](https://console.cloud.google.com/).  
2. Generate OAuth 2.0 credentials for a **Desktop Application**.  
3. Download the JSON credentials file, rename it to credentials.json, and place it in the src/ directory.  
4. Add the target email address to the **Test Users** list within the OAuth Consent Screen configuration.

## **Usage**

### **Step 1: Initialize Architecture**

Launch the local ChromaDB and PostgreSQL instances using Docker Compose:  

```bash
docker-compose up -d
```

### **Step 2: Data Ingestion**

Fetch recent emails and generate vector embeddings. The initial run will trigger a browser-based authentication flow.  

```bash
python src/ingest\_gmail.py
```

### **Step 3: Launch Interface**

Start the Streamlit interface to interact with the system.  
```bash
streamlit run src/dashboard.py
```


## **Future Roadmap**

* **Serverless Deployment:** Transition from local Docker containers to a serverless architecture (e.g., Cloud Run) for scalability.  
* **Draft Generation:** Implementation of "Draft Reply" functionality using the Gemini API.  
* **Document Analysis:** Support for parsing and indexing PDF attachments.  
* **UI Enhancements:** Implementation of Dark Mode and advanced filtering options.