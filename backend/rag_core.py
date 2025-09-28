import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_qdrant import Qdrant
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from qdrant_client.models import Distance, VectorParams # Imports for collection creation

# Load environment variables
dotenv_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path)

# --- Configuration ---
# Keys are retrieved from the .env file loaded above
QDRANT_CLOUD_URL = os.getenv("QDRANT_CLOUD_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384 # Dimension for 'sentence-transformers/all-MiniLM-L6-v2'

if not all([QDRANT_CLOUD_URL, QDRANT_API_KEY, GOOGLE_API_KEY]):
    missing_keys = [k for k, v in {"QDRANT_CLOUD_URL": QDRANT_CLOUD_URL, "QDRANT_API_KEY": QDRANT_API_KEY, "GEMINI_API_KEY": GOOGLE_API_KEY}.items() if not v]
    raise EnvironmentError(f"One or more required environment variables are not set: {', '.join(missing_keys)}. Check your .env file.")

COLLECTION_NAME = "research_paper_analyzer"
QDRANT_CLIENT = None
VECTOR_STORE = None

def get_qdrant_client():
    """Initializes and returns a Qdrant client."""
    global QDRANT_CLIENT
    if QDRANT_CLIENT is None:
        QDRANT_CLIENT = QdrantClient(
            url=QDRANT_CLOUD_URL,
            api_key=QDRANT_API_KEY
        )
    return QDRANT_CLIENT

def delete_vector_store():
    """Deletes the Qdrant collection entirely. Used by the /delete-papers/ endpoint."""
    global VECTOR_STORE
    qdrant_client = get_qdrant_client()
    try:
        # Check if collection exists before attempting deletion
        collections = qdrant_client.get_collections()
        if COLLECTION_NAME in [c.name for c in collections.collections]:
            qdrant_client.delete_collection(collection_name=COLLECTION_NAME)
            print(f"Collection '{COLLECTION_NAME}' successfully deleted.")
        else:
            print(f"Collection '{COLLECTION_NAME}' does not exist, skipping deletion.")
            
        VECTOR_STORE = None
    except Exception as e:
        # Raise a runtime error to inform the caller (main.py)
        raise RuntimeError(f"Failed to delete Qdrant collection: {e}") from e


def create_vector_store(papers_path: str):
    """
    Loads research papers, splits them, creates embeddings, and upserts them
    to a Qdrant collection, ensuring the collection is correctly initialized first.
    """
    global VECTOR_STORE
    print(f"Loading research papers from '{papers_path}'...")
    loader = DirectoryLoader(
        papers_path,
        glob="*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
        use_multithreading=True
    )
    documents = loader.load()

    if not documents:
        raise ValueError(f"No PDF files found in '{papers_path}'.")

    print(f"Splitting {len(documents)} document(s) into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)

    print("Generating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    qdrant_client = get_qdrant_client()
    print(f"Upserting documents to Qdrant collection '{COLLECTION_NAME}'...")
    
    # --- STABILITY FIX: Explicitly create collection before inserting documents ---
    
    # 1. Check if collection exists and delete it to ensure a clean start
    collections = qdrant_client.get_collections()
    if COLLECTION_NAME in [c.name for c in collections.collections]:
        qdrant_client.delete_collection(collection_name=COLLECTION_NAME)
        print(f"Deleted existing collection '{COLLECTION_NAME}'.")

    # 2. Explicitly create the collection with the correct vector size (384)
    qdrant_client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIMENSION, distance=Distance.COSINE),
    )
    print(f"Recreated Qdrant collection '{COLLECTION_NAME}' with size {EMBEDDING_DIMENSION}.")

    # --- END STABILITY FIX ---

    # 3. Insert documents by passing credentials directly to LangChain
    VECTOR_STORE = Qdrant.from_documents(
        texts,
        embeddings,
        collection_name=COLLECTION_NAME,
        url=QDRANT_CLOUD_URL,        
        api_key=QDRANT_API_KEY,      
    )
    
    print("Documents successfully added to Qdrant.")

# --- Multi-Agent RAG System ---

class Agent:
    def __init__(self, llm_model, vector_store, prompt_template):
        self.retriever = vector_store.as_retriever(search_kwargs={"k": 3})
        self.chain = RetrievalQA.from_chain_type(
            llm=llm_model,
            chain_type="stuff",
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt_template},
        )
    
    def get_answer(self, query: str) -> dict:
        print(f"Running query with agent: '{self.__class__.__name__}'")
        return self.chain.invoke({"query": query})

class AgentRouter:
    def __init__(self):
        # Initialize vector store connection
        self.vector_store = self._get_or_create_vector_store()
        
        # LLM initialization with direct API key injection
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            temperature=0.2,
            google_api_key=GOOGLE_API_KEY # Explicitly pass the key
        )
        
        # Summarizer Agent definition
        summarize_prompt = PromptTemplate(
            template="""You are a professional research paper summarizer. Your task is to provide a brief a maximum of 10 lines, high-level summary of the provided context. Focus only on the main findings and key conclusions.
            Context: {context}
            Question: {question}
            Summary:""",
            input_variables=["context", "question"],
        )
        self.summarizer_agent = Agent(llm, self.vector_store, summarize_prompt)
        
        # Analyzer Agent definition
        analyze_prompt = PromptTemplate(
            template="""You are a research analyst. Your task is to analyze the provided context and answer the question in brief maximum of 10 lines. Provide an brief comparative analysis of the methodologies, data, and conclusions. Be critical and thorough.
            Context: {context}
            Question: {question}
            Analysis:""",
            input_variables=["context", "question"],
        )
        self.analyzer_agent = Agent(llm, self.vector_store, analyze_prompt)
        
        # Chatbot Agent definition (General Q&A)
        chatbot_prompt = PromptTemplate(
            template="""You are a helpful chatbot that answers questions about research papers. Answer the question based only on the provided context. If the answer is not in the context, state that you cannot find the answer.
            Context: {context}
            Question: {question}
            Answer:""",
            input_variables=["context", "question"],
        )
        self.chatbot_agent = Agent(llm, self.vector_store, chatbot_prompt)

    def _get_or_create_vector_store(self):
        """Initializes the vector store from an existing Qdrant collection."""
        global VECTOR_STORE
        if VECTOR_STORE is None:
            print("Initializing Qdrant vector store from existing collection...")
            
            # Use HuggingFace Embeddings for consistency
            embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
            
            qdrant_client = get_qdrant_client()
            VECTOR_STORE = Qdrant(
                client=qdrant_client,
                collection_name=COLLECTION_NAME,
                embeddings=embeddings,
            )
        return VECTOR_STORE

    def route_query(self, query: str) -> dict:
        """Routes the query to the appropriate agent based on keywords."""
        lower_query = query.lower()
        if "summarize" in lower_query or "summary" in lower_query:
            return self.summarizer_agent.get_answer(query)
        elif "analyze" in lower_query or "analysis" in lower_query or "what is" in lower_query or "explain" in lower_query:
            return self.analyzer_agent.get_answer(query)
        else:
            return self.chatbot_agent.get_answer(query)
