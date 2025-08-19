"""FastAPI backend for session-aware document chatbot."""
import uuid
import time
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import logging

from ..core.session_rag_pipeline import SessionRAGPipeline
from ..utils.enhanced_document_loader import EnhancedDocumentLoader
from ..config.settings import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Document Chatbot API",
    description="Session-aware document chatbot with Redis backend",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG pipeline
rag_pipeline = SessionRAGPipeline(
    enable_reranking=settings.enable_reranking,
    enable_semantic_chunking=True
)

# Pydantic models
class SessionCreate(BaseModel):
    metadata: Optional[Dict[str, Any]] = None

class SessionResponse(BaseModel):
    session_id: str
    created: bool
    message: str

class ChatMessage(BaseModel):
    session_id: str = Field(..., description="Session identifier")
    tab_id: str = Field(..., description="Tab identifier")
    message: str = Field(..., description="User message")
    include_history: bool = Field(True, description="Include chat history in context")

class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    confidence: int
    session_id: str
    tab_id: str
    message_id: str
    processing_time: float

class MessageEdit(BaseModel):
    session_id: str
    tab_id: str
    message_id: str
    new_content: str

class DocumentUploadResponse(BaseModel):
    success: bool
    session_id: str
    tab_id: str
    original_documents: int
    processed_chunks: int
    processing_time: float
    chunking_method: str
    message: str

# Monitoring and metrics
request_count = 0
error_count = 0

@app.middleware("http")
async def add_metrics_middleware(request, call_next):
    """Add basic metrics middleware."""
    global request_count
    start_time = time.time()
    request_count += 1
    
    response = await call_next(request)
    
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    response.headers["X-Request-Count"] = str(request_count)
    
    return response

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for monitoring."""
    global error_count
    error_count += 1
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    
    return HTTPException(
        status_code=500,
        detail=f"Internal server error: {str(exc)}"
    )

# Health check endpoint
@app.get("/health")
async def health_check():
    """Check system health."""
    try:
        health_status = rag_pipeline.health_check()
        health_status['api'] = {
            'status': 'healthy',
            'requests_processed': request_count,
            'errors': error_count,
            'timestamp': datetime.utcnow().isoformat()
        }
        return health_status
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Service unhealthy")

# Session management endpoints
@app.post("/sessions", response_model=SessionResponse)
async def create_session(session_data: SessionCreate):
    """Create a new chat session."""
    try:
        session_id = str(uuid.uuid4())
        success = rag_pipeline.create_session(session_id, session_data.metadata)
        
        if success:
            logger.info(f"Created session: {session_id}")
            return SessionResponse(
                session_id=session_id,
                created=True,
                message="Session created successfully"
            )
        else:
            raise HTTPException(status_code=500, detail="Failed to create session")
    
    except Exception as e:
        logger.error(f"Error creating session: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/{session_id}/stats")
async def get_session_stats(session_id: str):
    """Get session statistics."""
    try:
        stats = rag_pipeline.get_session_stats(session_id)
        if not stats:
            raise HTTPException(status_code=404, detail="Session not found")
        return stats
    except Exception as e:
        logger.error(f"Error getting session stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear entire session."""
    try:
        success = rag_pipeline.session_manager.clear_session(session_id)
        if success:
            return {"message": "Session cleared successfully"}
        else:
            raise HTTPException(status_code=404, detail="Session not found")
    except Exception as e:
        logger.error(f"Error clearing session: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/sessions/{session_id}/tabs/{tab_id}")
async def clear_tab(session_id: str, tab_id: str):
    """Clear specific tab in session."""
    try:
        success = rag_pipeline.clear_tab(session_id, tab_id)
        if success:
            return {"message": f"Tab {tab_id} cleared successfully"}
        else:
            raise HTTPException(status_code=404, detail="Session or tab not found")
    except Exception as e:
        logger.error(f"Error clearing tab: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Document management endpoints
@app.post("/sessions/{session_id}/tabs/{tab_id}/documents", response_model=DocumentUploadResponse)
async def upload_documents(
    session_id: str,
    tab_id: str,
    files: List[UploadFile] = File(...),
    background_tasks: BackgroundTasks = None
):
    """Upload documents to a specific session/tab."""
    try:
        if not files:
            raise HTTPException(status_code=400, detail="No files provided")
        
        # Load documents
        loader = EnhancedDocumentLoader()
        all_documents = []
        
        for file in files:
            # Validate file type
            if not file.filename.lower().endswith(('.pdf', '.txt', '.docx', '.md')):
                raise HTTPException(
                    status_code=400, 
                    detail=f"Unsupported file type: {file.filename}"
                )
            
            # Save file temporarily and load
            import tempfile
            import os
            
            with tempfile.NamedTemporaryFile(
                delete=False, 
                suffix=Path(file.filename).suffix
            ) as temp_file:
                content = await file.read()
                temp_file.write(content)
                temp_file_path = temp_file.name
            
            try:
                docs, file_metadata = loader.load_document(temp_file_path)
                # Add file metadata
                for doc in docs:
                    doc.metadata['filename'] = file.filename
                    doc.metadata['upload_time'] = time.time()
                all_documents.extend(docs)
            finally:
                # Clean up temp file
                os.unlink(temp_file_path)
        
        # Process documents with RAG pipeline
        result = rag_pipeline.add_documents(session_id, tab_id, all_documents)
        
        if result['success']:
            logger.info(f"Successfully uploaded {len(files)} files to {session_id}:{tab_id}")
            return DocumentUploadResponse(
                success=True,
                session_id=session_id,
                tab_id=tab_id,
                original_documents=result['original_documents'],
                processed_chunks=result['processed_chunks'],
                processing_time=result['processing_time'],
                chunking_method=result['chunking_method'],
                message=f"Successfully processed {len(files)} files into {result['processed_chunks']} chunks"
            )
        else:
            raise HTTPException(status_code=500, detail=result.get('error', 'Unknown error'))
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Chat endpoints
@app.post("/chat", response_model=ChatResponse)
async def chat(message: ChatMessage):
    """Send a chat message and get AI response."""
    try:
        # Query the RAG pipeline
        result = rag_pipeline.query(
            session_id=message.session_id,
            tab_id=message.tab_id,
            question=message.message,
            include_chat_history=message.include_history
        )
        
        # Generate message ID for the response
        message_id = str(uuid.uuid4())
        
        return ChatResponse(
            answer=result['answer'],
            sources=[
                {
                    'content': doc.page_content[:200] + '...' if len(doc.page_content) > 200 else doc.page_content,
                    'metadata': {k: v for k, v in doc.metadata.items() if k != 'embedding'},
                    'score': doc.metadata.get('score', 0)
                }
                for doc in result['sources']
            ],
            confidence=result['confidence'],
            session_id=message.session_id,
            tab_id=message.tab_id,
            message_id=message_id,
            processing_time=result['processing_time']
        )
    
    except Exception as e:
        logger.error(f"Error in chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/{session_id}/tabs/{tab_id}/history")
async def get_chat_history(session_id: str, tab_id: str, limit: int = 50):
    """Get chat history for a session/tab."""
    try:
        history = rag_pipeline.get_chat_history(session_id, tab_id, limit)
        return {
            'session_id': session_id,
            'tab_id': tab_id,
            'messages': history,
            'count': len(history)
        }
    except Exception as e:
        logger.error(f"Error getting chat history: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.put("/chat/edit")
async def edit_message(edit_data: MessageEdit):
    """Edit a chat message."""
    try:
        success = rag_pipeline.edit_message(
            edit_data.session_id,
            edit_data.tab_id,
            edit_data.message_id,
            edit_data.new_content
        )
        
        if success:
            return {"message": "Message edited successfully"}
        else:
            raise HTTPException(status_code=404, detail="Message not found")
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error editing message: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Metrics endpoint
@app.get("/metrics")
async def get_metrics():
    """Get API metrics."""
    try:
        redis_health = rag_pipeline.session_manager.health_check()
        
        return {
            'api_metrics': {
                'total_requests': request_count,
                'total_errors': error_count,
                'error_rate': error_count / max(request_count, 1),
                'uptime_seconds': time.time() - app.state.start_time if hasattr(app.state, 'start_time') else 0
            },
            'redis_metrics': redis_health,
            'timestamp': datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize app state on startup."""
    app.state.start_time = time.time()
    logger.info("Document Chatbot API started successfully")

# Example usage endpoints for testing
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Document Chatbot API",
        "version": "1.0.0",
        "description": "Session-aware document chatbot with Redis backend",
        "endpoints": {
            "health": "/health",
            "create_session": "POST /sessions",
            "upload_documents": "POST /sessions/{session_id}/tabs/{tab_id}/documents",
            "chat": "POST /chat",
            "get_history": "GET /sessions/{session_id}/tabs/{tab_id}/history",
            "metrics": "/metrics"
        },
        "features": [
            "Session and tab isolation",
            "Redis-based storage",
            "Semantic chunking",
            "Document reranking",
            "Chat history management",
            "Performance monitoring"
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 