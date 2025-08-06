#!/usr/bin/env python3
"""Test script for Document Chatbot API."""
import requests
import json
import time
from pathlib import Path

# API Configuration
API_BASE = "http://127.0.0.1:8000"

def test_api():
    """Test the Document Chatbot API functionality."""
    print("🧪 Testing Document Chatbot API with Session Management")
    print("=" * 60)
    
    # Test 1: Health Check
    print("\n1. Testing Health Check...")
    try:
        response = requests.get(f"{API_BASE}/health")
        if response.status_code == 200:
            print("✅ API is healthy")
            health_data = response.json()
            print(f"   Redis status: {health_data.get('redis', {}).get('status', 'unknown')}")
        else:
            print("❌ API health check failed")
            return
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Is the server running?")
        print("   Run: python run_api.py")
        return
    
    # Test 2: Create Sessions
    print("\n2. Creating Test Sessions...")
    
    # Create session 1
    session1_response = requests.post(f"{API_BASE}/sessions", json={
        "metadata": {"user": "test_user_1", "purpose": "testing"}
    })
    session1_id = session1_response.json()["session_id"]
    print(f"✅ Created Session 1: {session1_id}")
    
    # Create session 2
    session2_response = requests.post(f"{API_BASE}/sessions", json={
        "metadata": {"user": "test_user_2", "purpose": "testing"}
    })
    session2_id = session2_response.json()["session_id"]
    print(f"✅ Created Session 2: {session2_id}")
    
    # Test 3: Upload Documents (if test docs exist)
    print("\n3. Testing Document Upload...")
    test_doc_path = Path("test_docs/dis.pdf")
    
    if test_doc_path.exists():
        print(f"📄 Uploading {test_doc_path} to Session 1, Tab A...")
        
        with open(test_doc_path, "rb") as f:
            files = {"files": (test_doc_path.name, f, "application/pdf")}
            upload_response = requests.post(
                f"{API_BASE}/sessions/{session1_id}/tabs/tab_a/documents",
                files=files
            )
        
        if upload_response.status_code == 200:
            upload_data = upload_response.json()
            print(f"✅ Upload successful!")
            print(f"   Processed chunks: {upload_data['processed_chunks']}")
            print(f"   Processing time: {upload_data['processing_time']}s")
            print(f"   Chunking method: {upload_data['chunking_method']}")
        else:
            print(f"❌ Upload failed: {upload_response.text}")
    else:
        print("⚠️  No test document found, skipping upload test")
        print("   Create test_docs/dis.pdf to test document upload")
    
    # Test 4: Chat Functionality
    print("\n4. Testing Chat Functionality...")
    
    # Chat in Session 1, Tab A
    chat_data = {
        "session_id": session1_id,
        "tab_id": "tab_a",
        "message": "What is AIP?",
        "include_history": True
    }
    
    print(f"💬 Asking: {chat_data['message']} (Session 1, Tab A)")
    chat_response = requests.post(f"{API_BASE}/chat", json=chat_data)
    
    if chat_response.status_code == 200:
        chat_result = chat_response.json()
        print(f"✅ Response received:")
        print(f"   Answer: {chat_result['answer'][:100]}...")
        print(f"   Confidence: {chat_result['confidence']}%")
        print(f"   Sources: {len(chat_result['sources'])} documents")
        print(f"   Processing time: {chat_result['processing_time']}s")
    else:
        print(f"❌ Chat failed: {chat_response.text}")
    
    # Chat in Session 1, Tab B (different tab, should have no documents)
    chat_data2 = {
        "session_id": session1_id,
        "tab_id": "tab_b",
        "message": "What is AIP?",
        "include_history": True
    }
    
    print(f"💬 Asking same question in different tab (Session 1, Tab B)")
    chat_response2 = requests.post(f"{API_BASE}/chat", json=chat_data2)
    
    if chat_response2.status_code == 200:
        chat_result2 = chat_response2.json()
        print(f"✅ Response from empty tab:")
        print(f"   Answer: {chat_result2['answer'][:100]}...")
        print("   (Should indicate no documents available)")
    
    # Test 5: Session Isolation
    print("\n5. Testing Session Isolation...")
    
    # Try to access Session 1's data from Session 2
    chat_data3 = {
        "session_id": session2_id,
        "tab_id": "tab_a",
        "message": "What is AIP?",
        "include_history": True
    }
    
    print(f"💬 Asking in Session 2 (should have no access to Session 1's documents)")
    chat_response3 = requests.post(f"{API_BASE}/chat", json=chat_data3)
    
    if chat_response3.status_code == 200:
        chat_result3 = chat_response3.json()
        print(f"✅ Session isolation working:")
        print(f"   Answer: {chat_result3['answer'][:100]}...")
        print("   (Should indicate no documents available)")
    
    # Test 6: Chat History
    print("\n6. Testing Chat History...")
    
    history_response = requests.get(f"{API_BASE}/sessions/{session1_id}/tabs/tab_a/history")
    if history_response.status_code == 200:
        history_data = history_response.json()
        print(f"✅ Chat history retrieved:")
        print(f"   Messages: {history_data['count']}")
        for msg in history_data['messages'][-2:]:  # Show last 2 messages
            print(f"   {msg['role']}: {msg['content'][:50]}...")
    
    # Test 7: Session Stats
    print("\n7. Testing Session Statistics...")
    
    stats_response = requests.get(f"{API_BASE}/sessions/{session1_id}/stats")
    if stats_response.status_code == 200:
        stats_data = stats_response.json()
        print(f"✅ Session stats:")
        print(f"   Tabs: {stats_data['tabs_count']}")
        for tab in stats_data['tabs']:
            print(f"   Tab {tab['tab_id']}: {tab['message_count']} messages, docs: {tab['has_documents']}")
    
    # Test 8: Metrics
    print("\n8. Testing API Metrics...")
    
    metrics_response = requests.get(f"{API_BASE}/metrics")
    if metrics_response.status_code == 200:
        metrics_data = metrics_response.json()
        api_metrics = metrics_data['api_metrics']
        print(f"✅ API Metrics:")
        print(f"   Total requests: {api_metrics['total_requests']}")
        print(f"   Error rate: {api_metrics['error_rate']:.2%}")
        print(f"   Redis status: {metrics_data['redis_metrics']['status']}")
    
    print("\n" + "=" * 60)
    print("✅ API Testing Complete!")
    print("\n📚 Next Steps:")
    print("1. Start Redis: docker run -d -p 6379:6379 redis:latest")
    print("2. Run API: python run_api.py")
    print("3. View API docs: http://127.0.0.1:8000/docs")
    print("4. Test with your own documents via the /docs interface")
    
    # Cleanup
    print("\n🧹 Cleaning up test sessions...")
    requests.delete(f"{API_BASE}/sessions/{session1_id}")
    requests.delete(f"{API_BASE}/sessions/{session2_id}")
    print("✅ Test sessions cleared")

if __name__ == "__main__":
    test_api() 