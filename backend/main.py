import os
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from dotenv import load_dotenv

import rag_core # Import our RAG logic
import json
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
dotenv_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path)

# --- Global Cache for Automatic Results ---
# Stores the summary and analysis generated right after processing.
GLOBAL_ANALYSIS_CACHE = {
    "summary": "No papers processed yet.",
    "analysis": "No papers processed yet.",
}

# Initialize the FastAPI app
app = FastAPI(
    title="AI Research Paper Analyzer API",
    description="An API for processing research papers and answering questions using a RAG pipeline.",
)

# Configure CORS (Cross-Origin Resource Sharing)
origins = [
    "http://localhost",
    "http://localhost:8000",
    "http://127.0.0.1",
    "http://127.0.0.1:8000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic model for the question request body
class Question(BaseModel):
    query: str

# Dependency to get the RAG agent router
async def get_agent_router():
    return rag_core.AgentRouter()

# --- API Endpoints ---

@app.get("/", summary="Root endpoint to check server status")
def read_root():
    return {"status": "AI Research Paper Analyzer API is running."}

@app.post("/process-research-papers/", summary="Upload and process research papers")
async def process_research_papers(files: List[UploadFile] = File(...)):
    """
    Uploads and processes files, then triggers the automatic summary and analysis.
    """
    global GLOBAL_ANALYSIS_CACHE
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    # Use a temporary uploads folder inside the backend directory
    research_papers_dir = os.path.join(os.path.dirname(__file__), "uploads")
    os.makedirs(research_papers_dir, exist_ok=True)
    
    # Clean old files from the upload directory
    for f in os.listdir(research_papers_dir):
        os.remove(os.path.join(research_papers_dir, f))
    
    saved_files = []
    for file in files:
        file_path = os.path.join(research_papers_dir, file.filename)
        try:
            with open(file_path, "wb") as buffer:
                buffer.write(await file.read())
            saved_files.append(file.filename)
        except Exception as e:
            logger.error(f"Error saving file {file.filename}: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to save file: {file.filename}")

    try:
        # 1. Create the Vector Store
        rag_core.create_vector_store(research_papers_dir)
        
        # 2. Initialize Agent Router (which initializes the QA chain)
        router = rag_core.AgentRouter()
        
        # 3. Automatic Summary (Directly call the Summarizer Agent)
        summary_query = "Provide a high-level summary of all the key findings across the documents."
        summary_result = router.summarizer_agent.get_answer(summary_query)
        
        # 4. Automatic Analysis (Directly call the Analyzer Agent)
        analysis_query = "Provide a deep comparative analysis of the methodologies and conclusions presented in the documents."
        analysis_result = router.analyzer_agent.get_answer(analysis_query)

        # 5. Update Global Cache
        GLOBAL_ANALYSIS_CACHE["summary"] = summary_result.get("result", "Summary generation failed.")
        GLOBAL_ANALYSIS_CACHE["analysis"] = analysis_result.get("result", "Analysis generation failed.")
        
        return {
            "message": f"Successfully processed {len(saved_files)} research papers.",
            "summary": GLOBAL_ANALYSIS_CACHE["summary"],
            "analysis": GLOBAL_ANALYSIS_CACHE["analysis"],
            "files": saved_files
        }
    except Exception as e:
        logger.error(f"Error during RAG processing: {e}")
        # Clear cache on failure
        GLOBAL_ANALYSIS_CACHE = {"summary": "Processing failed.", "analysis": "Processing failed."}
        raise HTTPException(status_code=500, detail=f"Failed to process research papers: {str(e)}")

@app.post("/ask/", summary="Ask a question using the chatbot agent")
async def ask_question(question: Question, router: rag_core.AgentRouter = Depends(get_agent_router)):
    """
    Routes the query to the appropriate agent (Summarize/Analyze/Chatbot).
    """
    try:
        # The router decides which agent to use based on the query keywords
        answer_data = router.route_query(question.query)
        
        # Prepare sources for clean display
        sources = [
            os.path.basename(doc.metadata.get('source', 'Unknown'))
            for doc in answer_data.get("source_documents", [])
        ]

        return {
            "answer": answer_data.get("result", "No answer found."),
            "sources": sources,
        }
    except Exception as e:
        error_message = str(e)
        logger.error(f"Error querying question: {error_message}")
        if "The collection" in error_message and "not exist" in error_message:
             raise HTTPException(status_code=400, detail="The knowledge base is not initialized. Please upload and process research papers first.")
        else:
            raise HTTPException(status_code=500, detail=error_message)

@app.post("/delete-papers/", summary="Delete the Qdrant vector store and uploaded files")
async def delete_papers():
    """
    Deletes the Qdrant collection and clears the local upload directory.
    """
    global GLOBAL_ANALYSIS_CACHE
    try:
        # 1. Delete Qdrant collection
        rag_core.delete_vector_store()

        # 2. Clear local cache
        GLOBAL_ANALYSIS_CACHE = {
            "summary": "No papers processed yet.",
            "analysis": "No papers processed yet.",
        }

        # 3. Clear local upload directory
        research_papers_dir = os.path.join(os.path.dirname(__file__), "uploads")
        if os.path.exists(research_papers_dir):
            for f in os.listdir(research_papers_dir):
                os.remove(os.path.join(research_papers_dir, f))
            # Note: os.rmdir() only removes empty directories.
            
        return {"message": "Knowledge base successfully deleted. Upload new papers to start over."}
    except Exception as e:
        logger.error(f"Error deleting knowledge base: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete knowledge base: {str(e)}")
