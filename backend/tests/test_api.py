"""
Comprehensive test suite for Document Chatbot API
Tests all endpoints, session management, document processing, and error conditions
"""

import pytest
import asyncio
import tempfile
import io
from typing import Dict, Any
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch

# Import the FastAPI app
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.api import app

# Test client
client = TestClient(app)

# ============================================================================
# FIXTURES AND SETUP
# ============================================================================

@pytest.fixture
def sample_session_data():
    """Sample session creation data."""
    return {
        "user_name": "Test User",
        "domain": "default",
        "metadata": {
            "test_mode": True,
            "environment": "testing"
        }
    }

@pytest.fixture
def sample_text_file():
    """Create a sample text file for testing."""
    content = "This is a test document. It contains sample text for testing the document processing functionality."
    return ("test_document.txt", io.BytesIO(content.encode()), "text/plain")

@pytest.fixture
def sample_pdf_content():
    """Sample PDF content for testing."""
    # This would be actual PDF bytes in a real implementation
    return b"Sample PDF content for testing"

@pytest.fixture
async def test_session():
    """Create a test session for use in tests."""
    response = client.post("/session/new", json={
        "user_name": "Test User",
        "domain": "default"
    })
    assert response.status_code == 200
    return response.json()

# ============================================================================
# HEALTH CHECK TESTS
# ============================================================================

class TestHealthCheck:
    """Test health check endpoint."""
    
    def test_health_check_success(self):
        """Test successful health check."""
        response = client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "timestamp" in data
        assert "version" in data
        assert "services" in data
        assert "uptime" in data
        
        # Check service statuses
        services = data["services"]
        assert "redis" in services
        assert "milvus" in services
        assert "rag_pipeline" in services
        assert "session_manager" in services
    
    def test_health_check_response_format(self):
        """Test health check response format."""
        response = client.get("/health")
        data = response.json()
        
        # Validate required fields
        required_fields = ["status", "timestamp", "version", "services", "uptime"]
        for field in required_fields:
            assert field in data
        
        # Validate service structure
        for service_name, service_info in data["services"].items():
            assert "status" in service_info
            assert service_info["status"] in ["healthy", "unhealthy"]

# ============================================================================
# SESSION MANAGEMENT TESTS
# ============================================================================

class TestSessionManagement:
    """Test session creation and management."""
    
    def test_create_session_success(self, sample_session_data):
        """Test successful session creation."""
        response = client.post("/session/new", json=sample_session_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["created"] is True
        assert "session_id" in data
        assert "tab_id" in data
        assert data["session_id"].startswith("sess_")
        assert data["tab_id"].startswith("tab_")
        assert "expires_at" in data
    
    def test_create_session_minimal_data(self):
        """Test session creation with minimal data."""
        response = client.post("/session/new", json={})
        assert response.status_code == 200
        
        data = response.json()
        assert data["created"] is True
        assert "session_id" in data
        assert "tab_id" in data
    
    def test_create_session_invalid_domain(self):
        """Test session creation with invalid domain."""
        response = client.post("/session/new", json={
            "domain": "invalid_domain"
        })
        assert response.status_code == 422  # Validation error
    
    def test_get_session_stats_success(self, test_session):
        """Test getting session statistics."""
        session_id = test_session["session_id"]
        
        response = client.get(f"/session/{session_id}/stats")
        assert response.status_code == 200
        
        data = response.json()
        assert data["session_id"] == session_id
        assert "created_at" in data
        assert "last_accessed" in data
        assert "tabs_count" in data
        assert "total_messages" in data
        assert "features" in data
    
    def test_get_session_stats_not_found(self):
        """Test getting stats for non-existent session."""
        response = client.get("/session/nonexistent_session/stats")
        assert response.status_code == 404
    
    def test_delete_session_success(self, test_session):
        """Test successful session deletion."""
        session_id = test_session["session_id"]
        
        response = client.delete(f"/session/{session_id}")
        assert response.status_code == 200
        
        data = response.json()
        assert "message" in data
        assert session_id in data["message"]
    
    def test_delete_session_not_found(self):
        """Test deleting non-existent session."""
        response = client.delete("/session/nonexistent_session")
        assert response.status_code == 404

# ============================================================================
# DOCUMENT PROCESSING TESTS
# ============================================================================

class TestDocumentProcessing:
    """Test document upload and processing."""
    
    def test_upload_text_file_success(self, test_session, sample_text_file):
        """Test successful text file upload."""
        session_id = test_session["session_id"]
        tab_id = test_session["tab_id"]
        
        filename, file_content, content_type = sample_text_file
        
        response = client.post(
            "/upload",
            params={"session_id": session_id, "tab_id": tab_id},
            files={"files": (filename, file_content, content_type)}
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["success"] is True
        assert data["session_id"] == session_id
        assert data["tab_id"] == tab_id
        assert data["files_processed"] >= 1
        assert data["chunks_created"] >= 1
        assert "processing_time" in data
        assert "files_status" in data
        
        # Check file status
        file_status = data["files_status"][0]
        assert file_status["filename"] == filename
        assert file_status["status"] == "success"
        assert file_status["chunks"] >= 1
    
    def test_upload_multiple_files(self, test_session):
        """Test uploading multiple files."""
        session_id = test_session["session_id"]
        tab_id = test_session["tab_id"]
        
        files = [
            ("file1.txt", io.BytesIO(b"Content of file 1"), "text/plain"),
            ("file2.txt", io.BytesIO(b"Content of file 2"), "text/plain")
        ]
        
        response = client.post(
            "/upload",
            params={"session_id": session_id, "tab_id": tab_id},
            files=[("files", file_data) for file_data in files]
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["success"] is True
        assert len(data["files_status"]) == 2
        assert data["files_processed"] == 2
    
    def test_upload_no_files(self, test_session):
        """Test upload with no files."""
        session_id = test_session["session_id"]
        tab_id = test_session["tab_id"]
        
        response = client.post(
            "/upload",
            params={"session_id": session_id, "tab_id": tab_id},
            files=[]
        )
        
        assert response.status_code == 400
    
    def test_upload_unsupported_file_type(self, test_session):
        """Test upload with unsupported file type."""
        session_id = test_session["session_id"]
        tab_id = test_session["tab_id"]
        
        response = client.post(
            "/upload",
            params={"session_id": session_id, "tab_id": tab_id},
            files={"files": ("test.xyz", io.BytesIO(b"content"), "application/octet-stream")}
        )
        
        assert response.status_code == 200  # Should succeed but with error status
        data = response.json()
        
        file_status = data["files_status"][0]
        assert file_status["status"] == "error"
        assert "Unsupported file type" in file_status["error"]
    
    def test_upload_invalid_session(self):
        """Test upload with invalid session."""
        response = client.post(
            "/upload",
            params={"session_id": "invalid", "tab_id": "invalid"},
            files={"files": ("test.txt", io.BytesIO(b"content"), "text/plain")}
        )
        
        assert response.status_code == 404

# ============================================================================
# QUERY PROCESSING TESTS
# ============================================================================

class TestQueryProcessing:
    """Test knowledge base querying."""
    
    @pytest.fixture
    def session_with_documents(self, test_session, sample_text_file):
        """Create a session with uploaded documents."""
        session_id = test_session["session_id"]
        tab_id = test_session["tab_id"]
        
        filename, file_content, content_type = sample_text_file
        
        # Upload document
        upload_response = client.post(
            "/upload",
            params={"session_id": session_id, "tab_id": tab_id},
            files={"files": (filename, file_content, content_type)}
        )
        assert upload_response.status_code == 200
        
        return test_session
    
    def test_query_success(self, session_with_documents):
        """Test successful query processing."""
        session_id = session_with_documents["session_id"]
        tab_id = session_with_documents["tab_id"]
        
        query_data = {
            "session_id": session_id,
            "tab_id": tab_id,
            "query": "What is this document about?",
            "top_k": 3,
            "enable_debug": True
        }
        
        response = client.post("/query", json=query_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] is True
        assert "answer" in data
        assert "confidence" in data
        assert "processing_time" in data
        assert "session_info" in data
        
        # Debug info should be included
        assert "sources" in data
        assert "prompt_info" in data
        assert "retrieval_info" in data
    
    def test_query_without_debug(self, session_with_documents):
        """Test query without debug information."""
        session_id = session_with_documents["session_id"]
        tab_id = session_with_documents["tab_id"]
        
        query_data = {
            "session_id": session_id,
            "tab_id": tab_id,
            "query": "What is this document about?",
            "enable_debug": False
        }
        
        response = client.post("/query", json=query_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] is True
        assert "sources" not in data or data["sources"] is None
    
    def test_query_with_domain_override(self, session_with_documents):
        """Test query with domain override."""
        session_id = session_with_documents["session_id"]
        tab_id = session_with_documents["tab_id"]
        
        query_data = {
            "session_id": session_id,
            "tab_id": tab_id,
            "query": "What is this document about?",
            "domain": "education",
            "user_name": "Student"
        }
        
        response = client.post("/query", json=query_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] is True
    
    def test_query_invalid_session(self):
        """Test query with invalid session."""
        query_data = {
            "session_id": "invalid",
            "tab_id": "invalid",
            "query": "Test query"
        }
        
        response = client.post("/query", json=query_data)
        assert response.status_code == 404
    
    def test_query_validation_errors(self, test_session):
        """Test query validation errors."""
        session_id = test_session["session_id"]
        tab_id = test_session["tab_id"]
        
        # Empty query
        response = client.post("/query", json={
            "session_id": session_id,
            "tab_id": tab_id,
            "query": ""
        })
        assert response.status_code == 422
        
        # Invalid top_k
        response = client.post("/query", json={
            "session_id": session_id,
            "tab_id": tab_id,
            "query": "test",
            "top_k": 0
        })
        assert response.status_code == 422

# ============================================================================
# CONFIGURATION TESTS
# ============================================================================

class TestConfiguration:
    """Test configuration endpoints."""
    
    def test_get_available_domains(self):
        """Test getting available prompt domains."""
        response = client.get("/domains")
        assert response.status_code == 200
        
        data = response.json()
        assert "domains" in data
        assert "domain_configurations" in data
        
        # Should have at least default domain
        assert "default" in data["domains"]
        assert "default" in data["domain_configurations"]
        
        # Validate domain configuration structure
        default_config = data["domain_configurations"]["default"]
        assert "tone" in default_config
        assert "include_witty" in default_config
        assert "temperature" in default_config

# ============================================================================
# ERROR HANDLING TESTS
# ============================================================================

class TestErrorHandling:
    """Test error handling and edge cases."""
    
    def test_invalid_endpoint(self):
        """Test accessing invalid endpoint."""
        response = client.get("/invalid_endpoint")
        assert response.status_code == 404
    
    def test_malformed_json(self):
        """Test sending malformed JSON."""
        response = client.post(
            "/session/new",
            data="invalid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422

# ============================================================================
# PERFORMANCE TESTS
# ============================================================================

class TestPerformance:
    """Test performance and concurrent usage."""
    
    def test_concurrent_session_creation(self):
        """Test creating multiple sessions concurrently."""
        import concurrent.futures
        import threading
        
        def create_session():
            response = client.post("/session/new", json={
                "user_name": f"User_{threading.current_thread().ident}"
            })
            return response.status_code == 200
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(create_session) for _ in range(10)]
            results = [future.result() for future in concurrent.futures.as_completed(futures)]
        
        # All sessions should be created successfully
        assert all(results)
    
    def test_large_document_upload(self, test_session):
        """Test uploading a large document."""
        session_id = test_session["session_id"]
        tab_id = test_session["tab_id"]
        
        # Create a large text content
        large_content = "This is a test sentence. " * 1000  # ~25KB
        
        response = client.post(
            "/upload",
            params={"session_id": session_id, "tab_id": tab_id},
            files={"files": ("large_doc.txt", io.BytesIO(large_content.encode()), "text/plain")}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["chunks_created"] > 1  # Should be split into multiple chunks

# ============================================================================
# INTEGRATION TESTS
# ============================================================================

class TestIntegration:
    """End-to-end integration tests."""
    
    def test_complete_workflow(self):
        """Test complete workflow: session -> upload -> query -> cleanup."""
        # 1. Create session
        session_response = client.post("/session/new", json={
            "user_name": "Integration Test User",
            "domain": "default"
        })
        assert session_response.status_code == 200
        session_data = session_response.json()
        
        session_id = session_data["session_id"]
        tab_id = session_data["tab_id"]
        
        # 2. Upload document
        content = "This is an integration test document with sample content for testing."
        upload_response = client.post(
            "/upload",
            params={"session_id": session_id, "tab_id": tab_id},
            files={"files": ("test_doc.txt", io.BytesIO(content.encode()), "text/plain")}
        )
        assert upload_response.status_code == 200
        assert upload_response.json()["success"] is True
        
        # 3. Query the knowledge base
        query_response = client.post("/query", json={
            "session_id": session_id,
            "tab_id": tab_id,
            "query": "What is in the uploaded document?",
            "enable_debug": True
        })
        assert query_response.status_code == 200
        query_data = query_response.json()
        assert query_data["success"] is True
        assert len(query_data["sources"]) > 0
        
        # 4. Get session stats
        stats_response = client.get(f"/session/{session_id}/stats")
        assert stats_response.status_code == 200
        stats_data = stats_response.json()
        assert stats_data["documents_count"] >= 1
        
        # 5. Clean up session
        delete_response = client.delete(f"/session/{session_id}")
        assert delete_response.status_code == 200

# ============================================================================
# MAIN TEST RUNNER
# ============================================================================

if __name__ == "__main__":
    # Run the tests
    pytest.main([__file__, "-v", "--tb=short"]) 