"""Configuration settings for the Document Chatbot."""
import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Settings(BaseSettings):
    """Application settings."""
    
    # Application
    app_name: str = "Document Chatbot"
    debug: bool = os.getenv("DEBUG", "False").lower() == "true"
    
    # OpenAI
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    
    # LangSmith Configuration
    langsmith_api_key: str = os.getenv("LANGSMITH_API_KEY", "")
    langsmith_project: str = os.getenv("LANGSMITH_PROJECT", "document-chatbot")
    langsmith_endpoint: str = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    enable_tracing: bool = os.getenv("ENABLE_TRACING", "false").lower() == "true"
    tracing_sample_rate: float = float(os.getenv("TRACING_SAMPLE_RATE", "0.1"))
    
    # Document Processing
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    # Vector Store (Milvus)
    milvus_host: str = os.getenv("MILVUS_HOST", "localhost")
    milvus_port: str = os.getenv("MILVUS_PORT", "19530")
    milvus_user: str = os.getenv("MILVUS_USER", "")
    milvus_password: str = os.getenv("MILVUS_PASSWORD", "")
    milvus_db: str = os.getenv("MILVUS_DB", "default")
    
    # Embeddings
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    
    # OCR
    tesseract_path: str = os.getenv("TESSERACT_PATH", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    
    # Reranking
    enable_reranking: bool = os.getenv("ENABLE_RERANKING", "true").lower() == "true"
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    
    # BM25 & Retrieval Configuration
    enable_stemming: bool = os.getenv("ENABLE_STEMMING", "true").lower() == "true"
    bm25_k1: float = float(os.getenv("BM25_K1", "1.2"))
    bm25_b: float = float(os.getenv("BM25_B", "0.75"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "5"))
    rerank_top_k: int = int(os.getenv("RERANK_TOP_K", "3"))
    
    # Framework Configurability  
    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
    max_files_per_upload: int = int(os.getenv("MAX_FILES_PER_UPLOAD", "10"))
    enable_auto_correction: bool = os.getenv("ENABLE_AUTO_CORRECTION", "false").lower() == "true"
    
    # Redis Configuration
    redis_host: str = os.getenv("REDIS_HOST", "localhost")
    redis_port: int = int(os.getenv("REDIS_PORT", "6380"))
    redis_db: int = int(os.getenv("REDIS_DB", "0"))
    redis_password: str = os.getenv("REDIS_PASSWORD", "")
    
    # Session Management
    session_timeout: int = int(os.getenv("SESSION_TIMEOUT", "3600"))  # 1 hour
    enable_session_management: bool = os.getenv("ENABLE_SESSION_MANAGEMENT", "false").lower() == "true"
    
    # Model configuration
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

# Create settings instance
settings = Settings()

# Validate critical settings
if not settings.openai_api_key:
    import warnings
    warnings.warn("OPENAI_API_KEY not found in environment variables. Please set it in your .env file.")
