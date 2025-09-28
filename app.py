import streamlit as st
import requests
import os
from io import BytesIO

# --- Configuration ---

# IMPORTANT: Set your backend URL here. 
# It reads FASTAPI_BACKEND_URL from environment variables or defaults to localhost:8000.
BACKEND_URL = "http://localhost:8000"

# --- Streamlit Setup ---
st.set_page_config(
    page_title="AI Research Paper Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply custom styling for a cleaner look
st.markdown("""
<style>
.stApp { background-color: #f0f2f6; }
.stTextArea, .stTextInput, .stFileUploader {
    border-radius: 12px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
}
.stButton>button {
    border-radius: 8px;
    background-color: #1e88e5;
    color: white;
    font-weight: bold;
    transition: background-color 0.3s;
    padding: 10px 20px;
}
.stButton>button:hover { background-color: #1565c0; }
.answer-box {
    padding: 15px;
    border-radius: 10px;
    background-color: white;
    border-left: 5px solid #1e88e5;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    margin-top: 15px;
    white-space: pre-wrap;
    font-size: 0.95em;
}
.source-tag {
    display: inline-block;
    padding: 5px 10px;
    margin-right: 5px;
    margin-bottom: 5px;
    border-radius: 5px;
    background-color: #e3f2fd;
    color: #1e88e5;
    font-size: 0.85em;
    font-weight: 500;
}
.delete-button>button {
    background-color: #f44336 !important;
}
.delete-button>button:hover {
    background-color: #d32f2f !important;
}
</style>
""", unsafe_allow_html=True)

# --- Session State Management ---
if 'processed' not in st.session_state: st.session_state.processed = False
if 'summary' not in st.session_state: st.session_state.summary = "No papers processed yet."
if 'analysis' not in st.session_state: st.session_state.analysis = "No papers processed yet."
if 'query_answer' not in st.session_state: st.session_state.query_answer = ""
if 'query_sources' not in st.session_state: st.session_state.query_sources = []
if 'uploaded_files_list' not in st.session_state: st.session_state.uploaded_files_list = []

# --- Helper Functions ---

def clear_session_state():
    """Resets all session state variables."""
    st.session_state.processed = False
    st.session_state.summary = "No papers processed yet."
    st.session_state.analysis = "No papers processed yet."
    st.session_state.query_answer = ""
    st.session_state.query_sources = []
    st.session_state.uploaded_files_list = []

def delete_knowledge_base():
    """Sends request to delete the Qdrant collection and local files."""
    try:
        response = requests.post(f"{BACKEND_URL}/delete-papers/")
        if response.status_code == 200:
            clear_session_state()
            st.success("Knowledge base and uploaded files successfully deleted.")
        else:
            st.error(f"Error deleting knowledge base: {response.json().get('detail', 'Unknown error')}")
    except requests.exceptions.ConnectionError:
        st.error(f"Connection Error: Could not reach the backend at {BACKEND_URL}.")
    st.rerun()

def send_files_to_backend(uploaded_files):
    """Sends files to the FastAPI backend for processing and automatic analysis."""
    files_to_send = []
    for uploaded_file in uploaded_files:
        files_to_send.append(
            ("files", (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type))
        )
    
    st.info("Processing papers and generating automatic analysis (may take 1-2 minutes)...")
    
    try:
        response = requests.post(
            f"{BACKEND_URL}/process-research-papers/", 
            files=files_to_send,
            timeout=300
        )
        
        if response.status_code == 200:
            data = response.json()
            st.session_state.processed = True
            st.session_state.summary = data.get("summary", "Summary not available.")
            st.session_state.analysis = data.get("analysis", "Analysis not available.")
            st.session_state.uploaded_files_list = data.get("files", [])
            st.success("Papers processed, knowledge base built, and analysis complete!")
        else:
            st.error(f"Error processing files: {response.status_code} - {response.json().get('detail', 'Unknown error')}")
            clear_session_state()
            
    except requests.exceptions.ConnectionError:
        st.error(f"Connection Error: Could not reach the backend at {BACKEND_URL}.")
        clear_session_state()
    except requests.exceptions.RequestException as e:
        st.error(f"An unexpected error occurred during processing: {e}")
        clear_session_state()

def send_query_to_backend(query):
    """Sends a question to the FastAPI backend for multi-agent RAG."""
    if not st.session_state.processed:
        st.warning("Please upload and process research papers first.")
        return

    payload = {"query": query}
    
    try:
        with st.spinner("Analyzing papers with the RAG agents..."):
            response = requests.post(
                f"{BACKEND_URL}/ask/",
                json=payload,
                timeout=120
            )

        if response.status_code == 200:
            data = response.json()
            st.session_state.query_answer = data.get("answer", "No answer found.")
            st.session_state.query_sources = data.get("sources", [])
        else:
            error_detail = response.json().get("detail", "The backend failed to process the query.")
            st.error(f"Error querying the API: {error_detail}")
            st.session_state.query_answer = "Error: Could not retrieve answer."
            st.session_state.query_sources = []

    except requests.exceptions.ConnectionError:
        st.error(f"Connection Error: Could not reach the backend at {BACKEND_URL}.")
    except requests.exceptions.RequestException as e:
        st.error(f"An unexpected error occurred during the query: {e}")

# --- UI Layout ---

st.title("🔬 AI Research Paper Analyzer")

col1, col2 = st.columns([1, 2])

with col1:
    st.header("1. Control Panel")
    st.markdown("Upload PDFs to build your knowledge base.")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True,
        help="All previous data will be cleared upon new upload.",
        key="uploader"
    )
    
    col_btn_1, col_btn_2 = st.columns(2)

    with col_btn_1:
        if col_btn_1.button("Build Knowledge Base", key="process_btn", disabled=not uploaded_files):
            if uploaded_files:
                send_files_to_backend(uploaded_files)

    with col_btn_2:
        st.markdown('<div class="delete-button">', unsafe_allow_html=True)
        if st.button("Delete KB", key="delete_btn", disabled=not st.session_state.processed):
            delete_knowledge_base()
        st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.uploaded_files_list:
        st.subheader("Files Processed:")
        st.markdown(", ".join(st.session_state.uploaded_files_list))

    # st.markdown("---")
    # st.header("Backend Status")
    # try:
    #     status_response = requests.get(f"{BACKEND_URL}/", timeout=5)
    #     if status_response.status_code == 200:
    #         st.success(f"Backend: {status_response.json().get('status', 'OK')}")
    #     else:
    #         st.error(f"Backend unreachable (Status: {status_response.status_code})")
    # except requests.exceptions.RequestException:
    #     st.error("Backend unreachable. Check the URL and server status.")
    
    # st.markdown(f"**Target API URL:** `{BACKEND_URL}`")


with col2:
    if st.session_state.processed:
        st.header("2. Automatic Analysis")
        st.success("Knowledge Base is Ready! Results are below.")

        tab1, tab2 = st.tabs(["📊 Comparative Analysis", "📝 Global Summary"])

        with tab1:
            st.markdown("### Deep Comparative Analysis")
            st.markdown("This is a detailed analysis generated automatically after processing.")
            st.markdown(f'<div class="answer-box">{st.session_state.analysis}</div>', unsafe_allow_html=True)

        with tab2:
            st.markdown("### High-Level Summary")
            st.markdown("This provides the key takeaways and findings from all documents combined.")
            st.markdown(f'<div class="answer-box">{st.session_state.summary}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.header("3. Chatbot Q&A")
        
        user_query = st.text_area(
            "Enter your query (The router picks the best agent for you):",
            placeholder="e.g., Explain the core methodology, or summarize the results section of file A.",
            height=100
        )
        
        if st.button("Get Answer (Chatbot)", key="query_btn", disabled=not user_query):
            send_query_to_backend(user_query)

        # --- Display Query Results ---
        if st.session_state.query_answer:
            st.subheader("🤖 Chatbot Response")
            st.markdown(f'<div class="answer-box">{st.session_state.query_answer}</div>', unsafe_allow_html=True)
            
            if st.session_state.query_sources:
                st.subheader("📚 Sources Used")
                source_html = "".join([
                    f'<span class="source-tag">{source}</span>' 
                    for source in sorted(set(st.session_state.query_sources))
                ])
                st.markdown(f'<div>{source_html}</div>', unsafe_allow_html=True)
            else:
                st.info("No explicit source documents were retrieved for this answer.")

    else:
        st.header("2. Analysis & Chatbot")
        st.warning("Upload and process papers in the left panel to unlock automatic analysis and the Q&A features.")
