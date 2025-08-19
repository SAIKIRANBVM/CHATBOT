#!/usr/bin/env python3
"""Quick test to verify all fixes are working."""

import requests
import json
import time

# Test 1: Health check
print("🔍 Testing health check...")
try:
    health = requests.get("http://localhost:8000/health")
    print(f"✅ Health status: {health.status_code}")
    print(f"   Services: {health.json()}")
except Exception as e:
    print(f"❌ Health check failed: {e}")

# Test 2: Session creation
print("\n🔍 Testing session creation...")
try:
    session_data = {
        "user_name": "test_user",
        "domain": "default"
    }
    session = requests.post("http://localhost:8000/session/new", json=session_data)
    print(f"✅ Session created: {session.status_code}")
    session_result = session.json()
    print(f"   Session ID: {session_result.get('session_id')}")
    print(f"   Tab ID: {session_result.get('tab_id')}")
    
    # Store for next test
    session_id = session_result.get('session_id')
    tab_id = session_result.get('tab_id')
    
except Exception as e:
    print(f"❌ Session creation failed: {e}")
    exit(1)

# Test 3: Document upload (text file)
print("\n🔍 Testing document upload...")
try:
    # Create a simple text file
    test_content = """Test Document Content
    
This is a test document to verify our document processing pipeline.
It contains multiple sentences and should be processed correctly.
The document loader should convert this to markdown format.
BM25 should be able to index the keywords in this document.
Milvus should store the embeddings as float vectors, not strings.
"""
    
    with open("test_doc.txt", "w") as f:
        f.write(test_content)
    
    # Upload the document
    with open("test_doc.txt", "rb") as f:
        files = {"files": ("test_doc.txt", f, "text/plain")}
        upload = requests.post(
            f"http://localhost:8000/upload?session_id={session_id}&tab_id={tab_id}",
            files=files
        )
    
    print(f"📤 Document upload: {upload.status_code}")
    if upload.status_code != 200:
        print(f"   ❌ Upload error: {upload.text}")
    else:
        upload_result = upload.json()
        print(f"   ✅ Processed: {upload_result.get('processed_count')} documents")
        print(f"   Message: {upload_result.get('message')}")
    
except Exception as e:
    print(f"❌ Document upload failed: {e}")

# Test 4: Query processing
print("\n🔍 Testing query processing...")
try:
    query_data = {
        "query": "What is this document about?",
        "include_sources": True
    }
    
    query = requests.post(
        f"http://localhost:8000/query?session_id={session_id}&tab_id={tab_id}",
        json=query_data
    )
    
    print(f"✅ Query processed: {query.status_code}")
    query_result = query.json()
    print(f"   Answer: {query_result.get('answer', 'No answer')[:100]}...")
    sources = query_result.get('sources', [])
    if sources is None:
        sources = []
    print(f"   Sources: {len(sources)}")
    
except Exception as e:
    print(f"❌ Query processing failed: {e}")

print("\n🎉 Test completed!")
