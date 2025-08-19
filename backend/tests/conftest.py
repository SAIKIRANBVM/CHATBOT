import pytest
from fastapi.testclient import TestClient
from api import app
from document_chatbot.core.connection_manager import connection_manager, initialize_connections
from document_chatbot.core.enhanced_session_rag_pipeline import EnhancedSessionRAGPipeline

@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Set up test environment with mock services."""
    # Initialize connections
    initialize_connections()
    
    # Initialize RAG pipeline
    pipeline = EnhancedSessionRAGPipeline()
    pipeline.initialize()
    
    yield
    
    # Cleanup
    connection_manager.stop_monitoring()

@pytest.fixture
def test_client():
    """Create a test client."""
    return TestClient(app)

@pytest.fixture
def rag_pipeline():
    """Get RAG pipeline instance."""
    pipeline = EnhancedSessionRAGPipeline()
    pipeline.initialize()
    return pipeline