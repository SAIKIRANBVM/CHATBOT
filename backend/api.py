"""
FastAPI Backend for RAG-based Document Chatbot
Production-ready API with Redis session management, document processing, and comprehensive error handling.
"""

import os
import uuid
import time
import json
import asyncio
import tempfile
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Depends, status, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import JSONResponse
from websocket_manager import manager
from streaming import stream_openai_response
from pydantic import BaseModel, Field, validator
# Import Document class properly
try:
    from langchain.schema import Document
except ImportError:
    from langchain_core.documents import Document

# Import your enhanced components
from document_chatbot.core.enhanced_session_rag_pipeline import EnhancedSessionRAGPipeline
from document_chatbot.core.session_manager import RedisSessionManager, SessionInfo
from document_chatbot.utils.enhanced_document_loader import EnhancedDocumentLoader
from document_chatbot.utils.text_splitter import DocumentSplitter
from document_chatbot.core.connection_manager import connection_manager, initialize_connections
from document_chatbot.config.settings import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('backend.log')
    ]
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Document Chatbot API",
    description="Production-ready RAG-based document chatbot with session management",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Security
security = HTTPBearer(auto_error=False)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",    # Vite dev server default
        "http://localhost:5173",    # Vite dev server alternative
        "http://127.0.0.1:3000",    # Alternative localhost
        "http://127.0.0.1:5173",    # Alternative localhost
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"]
)

# ============================================================================
# PYDANTIC MODELS FOR REQUEST/RESPONSE VALIDATION
# ============================================================================

class SessionCreateRequest(BaseModel):
    """Request model for creating a new session."""
    user_name: Optional[str] = Field(None, description="Optional user name for personalization")
    domain: str = Field("default", description="Prompt domain (default, education, technical)")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional session metadata")

    @validator('domain')
    def validate_domain(cls, v):
        allowed_domains = ['default', 'education', 'technical', 'customer_service']
        if v not in allowed_domains:
            raise ValueError(f'Domain must be one of {allowed_domains}')
        return v

class SessionResponse(BaseModel):
    """Response model for session operations."""
    session_id: str = Field(..., description="Unique session identifier")
    tab_id: str = Field(..., description="Unique tab identifier")
    created: bool = Field(..., description="Whether operation was successful")
    message: str = Field(..., description="Human-readable status message")
    expires_at: Optional[datetime] = Field(None, description="Session expiration time")

class DocumentUploadResponse(BaseModel):
    """Response model for document upload."""
    success: bool = Field(..., description="Whether upload was successful")
    session_id: str = Field(..., description="Session identifier")
    tab_id: str = Field(..., description="Tab identifier")
    files_processed: int = Field(..., description="Number of files processed")
    chunks_created: int = Field(..., description="Total text chunks created")
    processing_time: float = Field(..., description="Processing time in seconds")
    files_status: List[Dict[str, Any]] = Field(..., description="Per-file processing status")
    hybrid_retriever_built: bool = Field(..., description="Whether hybrid retriever was built")

class QueryRequest(BaseModel):
    """Request model for querying the knowledge base."""
    query: str = Field(..., min_length=1, max_length=2000, description="User query")
    domain: Optional[str] = Field("default", description="Override prompt domain")
    user_name: Optional[str] = Field(None, description="User name for personalization")
    top_k: int = Field(5, ge=1, le=20, description="Number of documents to retrieve")
    rerank_top_k: int = Field(3, ge=1, le=10, description="Number of documents after reranking")
    enable_debug: bool = Field(False, description="Include debug information")
    prompt_overrides: Optional[Dict[str, Any]] = Field(None, description="Runtime prompt overrides")

class QueryResponse(BaseModel):
    """Response model for queries."""
    success: bool = Field(..., description="Whether query was successful")
    answer: str = Field(..., description="Enhanced AI response")
    raw_answer: Optional[str] = Field(None, description="Raw LLM response (if debug enabled)")
    confidence: int = Field(..., ge=0, le=100, description="Confidence score")
    sources_count: int = Field(..., description="Number of source documents used")
    processing_time: float = Field(..., description="Query processing time")
    session_info: Dict[str, str] = Field(..., description="Session metadata")
    prompt_info: Optional[Dict[str, Any]] = Field(None, description="Prompt configuration used")
    retrieval_info: Optional[Dict[str, Any]] = Field(None, description="Retrieval method details")
    sources: Optional[List[Dict[str, Any]]] = Field(None, description="Source documents (if debug enabled)")

class HealthResponse(BaseModel):
    """Response model for health checks."""
    status: str = Field(..., description="Overall health status")
    timestamp: datetime = Field(..., description="Health check timestamp")
    version: str = Field(..., description="API version")
    services: Dict[str, Dict[str, Any]] = Field(..., description="Individual service status")
    uptime: float = Field(..., description="Service uptime in seconds")

class SessionStatsResponse(BaseModel):
    """Response model for session statistics."""
    session_id: str = Field(..., description="Session identifier")
    created_at: float = Field(..., description="Session creation timestamp")
    last_accessed: float = Field(..., description="Last access timestamp")
    tabs_count: int = Field(..., description="Number of tabs")
    total_messages: int = Field(..., description="Total messages across all tabs")
    documents_count: int = Field(..., description="Number of documents uploaded")
    features: Dict[str, bool] = Field(..., description="Enabled features")

# ============================================================================
# GLOBAL VARIABLES AND INITIALIZATION
# ============================================================================

# Global variables
rag_pipeline: Optional[EnhancedSessionRAGPipeline] = None
session_manager: Optional[RedisSessionManager] = None
document_loader: Optional[EnhancedDocumentLoader] = None
document_splitter: Optional[DocumentSplitter] = None
app_start_time = time.time()

# ============================================================================
# DEPENDENCY INJECTION
# ============================================================================

async def get_pipeline() -> EnhancedSessionRAGPipeline:
    """Dependency to get RAG pipeline instance."""
    if rag_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG pipeline not initialized"
        )
    return rag_pipeline

async def get_session_manager() -> RedisSessionManager:
    """Dependency to get session manager instance."""
    if session_manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session manager not initialized"
        )
    return session_manager

async def verify_session(
    session_id: str,
    tab_id: str,
    session_mgr: RedisSessionManager = Depends(get_session_manager)
) -> SessionInfo:
    """Dependency to verify session exists and is valid."""
    session_info = session_mgr.get_session_info(session_id)
    if not session_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found"
        )
    
    if tab_id not in session_info.tabs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Tab {tab_id} not found in session {session_id}"
        )
    
    return session_info

# ============================================================================
# STARTUP AND SHUTDOWN EVENTS
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    global rag_pipeline, session_manager, document_loader, document_splitter
    
    try:
        logger.info("🚀 Starting Document Chatbot API...")
        
        # Initialize connections
        logger.info("Initializing service connections...")
        initialize_connections()
        
        # Initialize document processing components
        document_loader = EnhancedDocumentLoader()
        document_splitter = DocumentSplitter()
        logger.info("✅ Document processing components initialized")
        
        # Initialize session manager
        session_manager = RedisSessionManager()
        logger.info("✅ Redis session manager initialized")
        
        # Initialize enhanced RAG pipeline
        rag_pipeline = EnhancedSessionRAGPipeline(
            llm_model="gpt-4.1-mini",
            temperature=0.7,
            enable_hybrid_retrieval=True,
            enable_reranking=True,
            enable_semantic_chunking=True,
            default_domain="default"
        )
        logger.info("✅ Enhanced RAG pipeline initialized")
        
        # Get Milvus statistics
        logger.info("📊 Checking Milvus system status...")
        stats = rag_pipeline.milvus_manager.get_stats()
        logger.info(f"📊 Milvus stats: {stats}")
        
        logger.info("🎉 Document Chatbot API started successfully!")
        
    except Exception as e:
        logger.error(f"❌ Failed to start API: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("🛑 Shutting down Document Chatbot API...")
    
    # Stop connection monitoring
    if hasattr(connection_manager, 'stop_monitoring'):
        connection_manager.stop_monitoring()
    
    logger.info("✅ API shutdown complete")

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Comprehensive health check endpoint.
    Returns status of all services and dependencies.
    """
    try:
        # Check individual services
        services = {}
        
        # Check Redis
        try:
            services["redis"] = {
                "status": "healthy" if connection_manager.is_service_healthy("redis") else "unhealthy",
                "description": "Session storage and caching"
            }
        except Exception as e:
            services["redis"] = {
                "status": "unhealthy",
                "error": str(e),
                "description": "Session storage and caching"
            }
        
        # Check Milvus
        try:
            services["milvus"] = {
                "status": "healthy" if connection_manager.is_service_healthy("milvus") else "unhealthy",
                "description": "Vector database for embeddings"
            }
        except Exception as e:
            services["milvus"] = {
                "status": "unhealthy",
                "error": str(e),
                "description": "Vector database for embeddings"
            }
        
        # Check RAG Pipeline
        services["rag_pipeline"] = {
            "status": "healthy" if rag_pipeline is not None else "unhealthy",
            "description": "Main processing pipeline"
        }
        
        # Check Session Manager
        services["session_manager"] = {
            "status": "healthy" if session_manager is not None else "unhealthy",
            "description": "Session and chat management"
        }
        
        # Determine overall status
        all_healthy = all(
            service["status"] == "healthy" 
            for service in services.values()
        )
        overall_status = "healthy" if all_healthy else "degraded"
        
        return HealthResponse(
            status=overall_status,
            timestamp=datetime.utcnow(),
            version="2.0.0",
            services=services,
            uptime=time.time() - app_start_time
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.utcnow(),
            version="2.0.0",
            services={"error": {"status": "unhealthy", "error": str(e)}},
            uptime=time.time() - app_start_time
        )

@app.post("/session/new", response_model=SessionResponse, tags=["Session Management"])
async def create_session(
    request: SessionCreateRequest,
    pipeline: EnhancedSessionRAGPipeline = Depends(get_pipeline)
):
    """
    Create a new chat session with optional user preferences.
    Each session gets a unique ID and can contain multiple tabs.
    """
    try:
        # Generate unique session and tab IDs
        session_id = f"sess_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
        tab_id = f"tab_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        
        # Prepare session metadata
        metadata = request.metadata or {}
        metadata.update({
            "user_name": request.user_name,
            "domain": request.domain,
            "created_via": "api",
            "api_version": "2.0.0"
        })
        
        # Create session
        created_session_id = pipeline.create_session(
            session_id=session_id,
            metadata=metadata
        )
        
        # Create first tab
        created_tab_id = pipeline.create_tab(
            session_id=created_session_id,
            tab_id=tab_id
        )
        
        logger.info(f"Created session {created_session_id} with tab {created_tab_id}")
        
        return SessionResponse(
            session_id=created_session_id,
            tab_id=created_tab_id,
            created=True,
            message="Session created successfully",
            expires_at=datetime.utcnow() + timedelta(seconds=settings.session_timeout)
        )
        
    except Exception as e:
        logger.error(f"Failed to create session: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create session: {str(e)}"
        )

@app.post("/upload", response_model=DocumentUploadResponse, tags=["Document Processing"])
async def upload_documents(
    files: List[UploadFile] = File(..., description="Documents to upload"),
    session_id: str = Query(..., description="Session identifier"),
    tab_id: str = Query(..., description="Tab identifier"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    pipeline: EnhancedSessionRAGPipeline = Depends(get_pipeline)
    # Temporarily removed: session_info: SessionInfo = Depends(verify_session)
):
    """
    Upload and process documents for a specific session/tab.
    Supports PDF, DOCX, TXT, and XLSX formats.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files provided"
        )
    
    start_time = time.time()
    all_docs = []
    files_status = []
    
    try:
        # Process each uploaded file
        for file in files:
            file_status = {
                "filename": file.filename,
                "size": 0,
                "status": "pending",
                "chunks": 0,
                "error": None
            }
            
            try:
                # Validate file type
                allowed_types = ['.txt', '.pdf', '.docx', '.xlsx', '.xls']
                file_ext = Path(file.filename).suffix.lower()
                if file_ext not in allowed_types:
                    raise ValueError(f"Unsupported file type: {file_ext}")
                
                # Read file content
                content = await file.read()
                file_status["size"] = len(content)
                
                # Create temporary file
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=file_ext,
                    prefix=f"upload_{session_id}_{tab_id}_"
                ) as temp_file:
                    temp_file.write(content)
                    temp_file_path = temp_file.name
                
                # Process document
                docs, file_metadata = document_loader.load_document(temp_file_path)
                if docs:
                    split_docs = document_splitter.split_documents(docs)
                    all_docs.extend(split_docs)
                    
                    file_status.update({
                        "status": "success",
                        "chunks": len(split_docs)
                    })
                else:
                    file_status.update({
                        "status": "warning",
                        "error": "No content could be extracted"
                    })
                
                # Clean up temp file
                os.unlink(temp_file_path)
                
            except Exception as e:
                file_status.update({
                    "status": "error",
                    "error": str(e)
                })
                logger.error(f"Error processing {file.filename}: {e}")
            
            files_status.append(file_status)
        
        # Add documents to pipeline if any were successfully processed
        hybrid_retriever_built = False
        if all_docs:
            result = pipeline.add_documents(
                session_id=session_id,
                tab_id=tab_id,
                documents=all_docs
            )
            hybrid_retriever_built = result.get('hybrid_retriever') == 'built'
        
        processing_time = time.time() - start_time
        
        # Schedule background cleanup if needed
        background_tasks.add_task(cleanup_temp_files, session_id, tab_id)
        
        return DocumentUploadResponse(
            success=len(all_docs) > 0,
            session_id=session_id,
            tab_id=tab_id,
            files_processed=len([f for f in files_status if f["status"] == "success"]),
            chunks_created=len(all_docs),
            processing_time=round(processing_time, 3),
            files_status=files_status,
            hybrid_retriever_built=hybrid_retriever_built
        )
        
    except Exception as e:
        logger.error(f"Upload processing failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document processing failed: {str(e)}"
        )



@app.post("/query", response_model=QueryResponse, tags=["Knowledge Base"])
async def query_knowledge_base(
    session_id: str = Query(..., description="Session identifier"),
    tab_id: str = Query(..., description="Tab identifier"),
    request: QueryRequest = ...,
    pipeline: EnhancedSessionRAGPipeline = Depends(get_pipeline)
    # Temporarily removed: session_info: SessionInfo = Depends(verify_session)
):
    """
    Query the knowledge base using the enhanced RAG pipeline.
    Supports flexible prompts, hybrid retrieval, and personalization.
    """
    try:
        start_time = time.time()
        
        # Execute query
        result = await pipeline.query(
            session_id=session_id,
            tab_id=tab_id,
            query=request.query,
            domain=request.domain or "default", # Temporarily disable session verification
            user_name=request.user_name or "Anonymous", # Temporarily disable session verification
            top_k=request.top_k,
            rerank_top_k=request.rerank_top_k,
            prompt_overrides=request.prompt_overrides
        )
        
        # Prepare response
        response_data = {
            "success": result.get('success', True),
            "answer": result.get('answer', 'No response generated'),
            "confidence": result.get('confidence', 0),
            "sources_count": len(result.get('sources', [])),
            "processing_time": result.get('processing_time', time.time() - start_time),
            "session_info": {
                "session_id": session_id,
                "tab_id": tab_id,
                "user_name": request.user_name or "Anonymous"
            }
        }
        
        # Add debug information if requested
        if request.enable_debug:
            response_data.update({
                "raw_answer": result.get('raw_answer'),
                "prompt_info": result.get('prompt_info'),
                "retrieval_info": result.get('retrieval_info'),
                "sources": [
                    {
                        "content": doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content,
                        "metadata": doc.metadata,
                        "similarity_score": doc.metadata.get('score'),
                        "rerank_score": doc.metadata.get('rerank_score')
                    }
                    for doc in result.get('sources', [])
                ]
            })
        
        return QueryResponse(**response_data)
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        
        # Return error response with fallback answer
        fallback_answer = "I apologize, but I encountered an error while processing your question. Please try rephrasing your query or contact support if the issue persists."
        
        return QueryResponse(
            success=False,
            answer=fallback_answer,
            confidence=0,
            sources_count=0,
            processing_time=time.time() - start_time,
            session_info={
                "session_id": session_id,
                "tab_id": tab_id,
                "user_name": request.user_name or "Anonymous",
                "error": str(e)
            }
        )

@app.get("/session/{session_id}/stats", response_model=SessionStatsResponse, tags=["Session Management"])
async def get_session_stats(
    session_id: str,
    pipeline: EnhancedSessionRAGPipeline = Depends(get_pipeline)
):
    """
    Get comprehensive statistics for a session.
    Includes message counts, document stats, and feature usage.
    """
    try:
        stats = pipeline.get_session_stats(session_id)
        
        if not stats:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {session_id} not found"
            )
        
        return SessionStatsResponse(
            session_id=session_id,
            created_at=stats.get('created_at', 0),
            last_accessed=stats.get('last_accessed', 0),
            tabs_count=stats.get('tabs_count', 0),
            total_messages=sum(tab.get('message_count', 0) for tab in stats.get('tabs', [])),
            documents_count=sum(1 for tab in stats.get('tabs', []) if tab.get('has_documents')),
            features=stats.get('features', {})
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get session stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve session statistics: {str(e)}"
        )

@app.get("/session/{session_id}/tab/{tab_id}/messages", tags=["Session Management"])
async def get_tab_messages(
    session_id: str,
    tab_id: str,
    limit: int = Query(50, ge=1, le=200, description="Maximum number of messages to retrieve"),
    pipeline: EnhancedSessionRAGPipeline = Depends(get_pipeline)
):
    """
    Get chat history for a specific session tab.
    Returns messages in chronological order.
    """
    try:
        messages = pipeline.session_manager.get_chat_history(
            session_id, tab_id, limit=limit
        )
        
        # Convert to list of dictionaries
        message_list = []
        for msg in messages:
            message_list.append({
                "id": msg.message_id,
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp,
                "metadata": msg.metadata
            })
        
        return message_list
        
    except Exception as e:
        logger.error(f"Failed to get chat history for {session_id}:{tab_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve chat history: {str(e)}"
        )

@app.delete("/session/{session_id}", tags=["Session Management"])
async def delete_session(
    session_id: str,
    pipeline: EnhancedSessionRAGPipeline = Depends(get_pipeline)
):
    """
    Delete a session and all associated data.
    This includes chat history, documents, and cached data.
    """
    try:
        success = pipeline.cleanup_session(session_id)
        
        if success:
            return {"message": f"Session {session_id} deleted successfully"}
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {session_id} not found"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete session: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete session: {str(e)}"
        )

@app.get("/domains", tags=["Configuration"])
async def get_available_domains(
    pipeline: EnhancedSessionRAGPipeline = Depends(get_pipeline)
):
    """
    Get list of available prompt domains and their configurations.
    """
    try:
        domains = pipeline.get_available_domains()
        domain_info = {}
        
        for domain in domains:
            domain_info[domain] = pipeline.get_domain_info(domain)
        
        return {
            "domains": domains,
            "domain_configurations": domain_info
        }
        
    except Exception as e:
        logger.error(f"Failed to get domains: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve domain information: {str(e)}"
        )

# ============================================================================
# BACKGROUND TASKS
# ============================================================================

async def cleanup_temp_files(session_id: str, tab_id: str):
    """Background task to clean up temporary files."""
    try:
        # Clean up any temporary files associated with this session
        temp_pattern = f"upload_{session_id}_{tab_id}_*"
        temp_dir = tempfile.gettempdir()
        
        for temp_file in Path(temp_dir).glob(temp_pattern):
            try:
                temp_file.unlink()
                logger.debug(f"Cleaned up temp file: {temp_file}")
            except Exception as e:
                logger.warning(f"Failed to clean up temp file {temp_file}: {e}")
                
    except Exception as e:
        logger.error(f"Cleanup task failed: {e}")

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler."""
    logger.warning(f"HTTP {exc.status_code}: {exc.detail} - {request.url}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": True,
            "status_code": exc.status_code,
            "message": exc.detail,
            "timestamp": datetime.utcnow().isoformat()
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Global exception handler for unhandled errors."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": True,
            "status_code": 500,
            "message": "Internal server error",
            "timestamp": datetime.utcnow().isoformat()
        }
    )

# ============================================================================
# DEBUG ENDPOINTS
# ============================================================================

@app.get("/debug/session/{session_id}", response_model=Dict[str, Any])
async def debug_session_info(
    session_id: str,
    pipeline: EnhancedSessionRAGPipeline = Depends(get_pipeline)
):
    """Debug endpoint to get session information."""
    try:
        session_info = pipeline.session_manager.get_session_info(session_id)
        return {
            "status": "success",
            "session_id": session_id,
            "info": session_info,
            "tabs": pipeline.session_manager.list_tabs(session_id),
            "stats": pipeline.get_session_stats(session_id)
        }
    except Exception as e:
        logger.error(f"Error getting session debug info: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": True,
                "message": f"Failed to get session debug info: {str(e)}",
                "session_id": session_id
            }
        )

@app.get("/debug/session/{session_id}/tab/{tab_id}", response_model=Dict[str, Any])
async def debug_tab_info(
    session_id: str, 
    tab_id: str, 
    pipeline: EnhancedSessionRAGPipeline = Depends(get_pipeline)
):
    """Debug endpoint to get tab information."""
    try:
        if not pipeline.session_manager.session_exists(session_id):
            raise HTTPException(status_code=404, detail="Session not found")
            
        if not pipeline.session_manager.tab_exists(session_id, tab_id):
            raise HTTPException(status_code=404, detail="Tab not found")
        
        # Get tab info
        tab_info = pipeline.session_manager.get_tab_info(session_id, tab_id)
        
        # Get documents in this tab
        documents = pipeline.session_manager.get_documents(session_id, tab_id)
        
        # Get chat history
        chat_history = pipeline.session_manager.get_chat_history(session_id, tab_id, limit=10)
        
        return {
            "status": "success",
            "session_id": session_id,
            "tab_id": tab_id,
            "info": tab_info,
            "document_count": len(documents),
            "documents": [{"id": doc.metadata.get("doc_id"), "name": doc.metadata.get("name")} for doc in documents],
            "message_count": len(chat_history),
            "recent_messages": chat_history
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting tab debug info: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": True,
                "message": f"Failed to get tab debug info: {str(e)}",
                "session_id": session_id,
                "tab_id": tab_id
            }
        )

# ============================================================================
# WEBSOCKET ENDPOINTS
# ============================================================================

@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    """WebSocket endpoint for streaming chat responses."""
    try:
        await manager.connect(websocket, client_id)
        
        while True:
            try:
                # Receive message from client
                data = await websocket.receive_json()
                
                # Extract query parameters
                session_id = data.get("session_id")
                tab_id = data.get("tab_id")
                query = data.get("query")
                user_name = data.get("user_name", "Anonymous")
                
                if not all([session_id, tab_id, query]):
                    await manager.send_message(
                        client_id,
                        json.dumps({
                            "type": "error",
                            "content": "Missing required parameters"
                        })
                    )
                    continue
                
                # Get conversation history
                messages = []
                if session_manager:
                    chat_history = session_manager.get_chat_history(session_id, tab_id)
                    for msg in chat_history:
                        messages.append({
                            "role": msg.role,
                            "content": msg.content
                        })
                
                # Add current query
                messages.append({
                    "role": "user",
                    "content": query
                })
                
                # Stream response
                async for chunk in stream_openai_response(
                    client_id=client_id,
                    messages=messages
                ):
                    # Each chunk is already sent to the client by the streaming function
                    continue
                
            except WebSocketDisconnect:
                manager.disconnect(client_id)
                break
                
            except Exception as e:
                logger.error(f"Error processing WebSocket message: {e}")
                await manager.send_message(
                    client_id,
                    json.dumps({
                        "type": "error",
                        "content": str(e)
                    })
                )
                
    except Exception as e:
        logger.error(f"WebSocket connection error: {e}")
        try:
            await websocket.close()
        except:
            pass

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    # Production-ready configuration
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,  # Single worker for session consistency
        log_level="info",
        access_log=True
    )

 