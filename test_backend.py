#!/usr/bin/env python3
"""Test script to verify backend functionality."""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint."""
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Health Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Health test failed: {e}")
        return False

def test_session_creation():
    """Test session creation."""
    try:
        # Send minimal required data for session creation
        session_data = {
            "user_name": "Test User",
            "domain": "default"
        }
        response = requests.post(f"{BASE_URL}/session/new", json=session_data)
        print(f"Session creation: {response.status_code}")
        data = response.json()
        print(f"Session data: {data}")
        return data.get("session_id"), data.get("tab_id")
    except Exception as e:
        print(f"Session creation failed: {e}")
        return None, None

def test_document_upload(session_id, tab_id):
    """Test document upload with simple text file."""
    try:
        # Create a simple test text file
        test_content = "AIP stands for Absence Intervention Plan. It is a document used to track student attendance and provide support for students with chronic absenteeism."
        
        files = {
            'files': ('test_document.txt', test_content, 'text/plain')
        }
        
        url = f"{BASE_URL}/upload?session_id={session_id}&tab_id={tab_id}"
        response = requests.post(url, files=files)
        
        print(f"Upload status: {response.status_code}")
        print(f"Upload response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Document upload failed: {e}")
        return False

def test_query(session_id, tab_id):
    """Test query functionality."""
    try:
        query_data = {
            "query": "What is AIP?",
            "top_k": 5
        }
        
        url = f"{BASE_URL}/query?session_id={session_id}&tab_id={tab_id}"
        response = requests.post(url, json=query_data)
        
        print(f"Query status: {response.status_code}")
        result = response.json()
        print(f"Query response: {result}")
        
        # Check if we got a meaningful answer
        answer = result.get('answer', '')
        if 'AIP' in answer or 'Absence Intervention' in answer:
            print("✅ Query answered correctly!")
            return True
        else:
            print("❌ Query did not return expected answer")
            return False
            
    except Exception as e:
        print(f"Query test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Testing Backend Functionality...")
    print("=" * 50)
    
    # Test 1: Health check
    print("\n1. Testing Health Endpoint...")
    if not test_health():
        print("❌ Health check failed!")
        return
    
    # Test 2: Session creation
    print("\n2. Testing Session Creation...")
    session_id, tab_id = test_session_creation()
    if not session_id or not tab_id:
        print("❌ Session creation failed!")
        return
    
    # Test 3: Document upload
    print("\n3. Testing Document Upload...")
    if not test_document_upload(session_id, tab_id):
        print("❌ Document upload failed!")
        return
    
    # Wait a moment for processing
    print("⏳ Waiting for document processing...")
    time.sleep(3)
    
    # Test 4: Query
    print("\n4. Testing Query...")
    if test_query(session_id, tab_id):
        print("\n🎉 ALL TESTS PASSED! Backend is working correctly!")
    else:
        print("\n❌ Query test failed - documents may not be retrievable")

if __name__ == "__main__":
    main()
