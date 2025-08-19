#!/usr/bin/env python3
"""
Test the upload fix - check if documents can be uploaded successfully even with Milvus issues.
"""

import requests
import json
import time
import os

def test_upload_fix():
    """Test if the upload works even with Milvus channel issues."""
    
    base_url = "http://localhost:8000"
    
    print("🔄 Testing upload fix...")
    
    # 1. Check if backend is running
    try:
        health_response = requests.get(f"{base_url}/health", timeout=5)
        print(f"✅ Backend health: {health_response.status_code}")
    except Exception as e:
        print(f"❌ Backend not accessible: {e}")
        return False
    
    # 2. Create a new session
    try:
        session_response = requests.post(
            f"{base_url}/session/new",
            json={"user_name": "test_user", "domain": "default"},
            timeout=10
        )
        session_data = session_response.json()
        session_id = session_data["session_id"]
        tab_id = session_data["tab_id"]
        print(f"✅ Created session: {session_id}")
    except Exception as e:
        print(f"❌ Session creation failed: {e}")
        return False
    
    # 3. Create a simple test file
    test_content = """
# Test Document

This is a test document to verify that uploads work even when Milvus has channel issues.

## Section 1
Some content about testing.

## Section 2  
More content to test chunking.

## Section 3
Final section with test data.
"""
    
    test_file_path = "test_upload_file.txt"
    with open(test_file_path, "w", encoding="utf-8") as f:
        f.write(test_content)
    
    # 4. Test upload
    try:
        with open(test_file_path, "rb") as f:
            files = {"files": (test_file_path, f, "text/plain")}
            upload_response = requests.post(
                f"{base_url}/upload",
                params={"session_id": session_id, "tab_id": tab_id},
                files=files,
                timeout=60  # 60 second timeout
            )
        
        upload_data = upload_response.json()
        print(f"📊 Upload response: {upload_response.status_code}")
        print(f"📊 Upload success: {upload_data.get('success', False)}")
        print(f"📊 Files processed: {upload_data.get('files_processed', 0)}")
        print(f"📊 Chunks created: {upload_data.get('chunks_created', 0)}")
        print(f"📊 Processing time: {upload_data.get('processing_time', 0)}s")
        print(f"📊 Hybrid retriever: {upload_data.get('hybrid_retriever_built', False)}")
        
        # Clean up test file
        os.unlink(test_file_path)
        
        if upload_data.get('success', False):
            print("✅ Upload successful! Fix is working.")
            return True
        else:
            print("❌ Upload failed.")
            return False
            
    except requests.exceptions.Timeout:
        print("❌ Upload timed out (this was the original problem)")
        return False
    except Exception as e:
        print(f"❌ Upload error: {e}")
        return False

if __name__ == "__main__":
    success = test_upload_fix()
    if success:
        print("\n🎉 Upload fix is working! Documents can be processed even with Milvus issues.")
    else:
        print("\n💔 Upload fix needs more work.")

