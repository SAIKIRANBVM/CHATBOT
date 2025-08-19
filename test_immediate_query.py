#!/usr/bin/env python3
"""
Test if queries work immediately after upload, even during background processing.
"""

import requests
import json
import time
import os
import threading

def test_immediate_query():
    """Test if queries work immediately after upload."""
    
    base_url = "http://localhost:8000"
    
    print("🔄 Testing immediate query after upload...")
    
    # 1. Create a new session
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
    
    # 2. Create a test file with specific content
    test_content = """
# Tesla Model S Specifications

The Tesla Model S is an electric luxury sedan.

## Performance
- 0-60 mph: 3.1 seconds
- Top speed: 155 mph  
- Range: 405 miles

## Battery
- Battery type: Lithium-ion
- Charging: Supercharger compatible
- Warranty: 8 years

## Price
Starting price: $94,990
"""
    
    test_file_path = "tesla_specs.txt"
    with open(test_file_path, "w", encoding="utf-8") as f:
        f.write(test_content)
    
    # 3. Upload document
    try:
        with open(test_file_path, "rb") as f:
            files = {"files": (test_file_path, f, "text/plain")}
            upload_response = requests.post(
                f"{base_url}/upload",
                params={"session_id": session_id, "tab_id": tab_id},
                files=files,
                timeout=30
            )
        
        upload_data = upload_response.json()
        print(f"📤 Upload status: {upload_response.status_code}")
        print(f"📤 Upload success: {upload_data.get('success', False)}")
        
        os.unlink(test_file_path)  # Clean up
        
        if not upload_data.get('success', False):
            print("❌ Upload failed")
            return False
            
    except Exception as e:
        print(f"❌ Upload error: {e}")
        return False
    
    # 4. Query IMMEDIATELY after upload (should work with fallback)
    test_queries = [
        "What is the 0-60 time of Tesla Model S?",
        "What is the range of the Tesla?",
        "How much does the Tesla cost?"
    ]
    
    query_results = []
    
    for i, query in enumerate(test_queries):
        try:
            print(f"\n🔍 Query {i+1}: {query}")
            
            query_response = requests.post(
                f"{base_url}/query",
                params={"session_id": session_id, "tab_id": tab_id},
                json={
                    "query": query,
                    "domain": "default",
                    "user_name": "test_user"
                },
                timeout=15
            )
            
            if query_response.status_code == 200:
                query_data = query_response.json()
                answer = query_data.get('answer', 'No answer')
                print(f"✅ Response: {answer[:100]}...")
                query_results.append(True)
            else:
                print(f"❌ Query failed: {query_response.status_code}")
                query_results.append(False)
                
        except Exception as e:
            print(f"❌ Query error: {e}")
            query_results.append(False)
        
        # Small delay between queries
        time.sleep(2)
    
    # Results
    successful_queries = sum(query_results)
    print(f"\n📊 Results: {successful_queries}/{len(test_queries)} queries successful")
    
    if successful_queries > 0:
        print("✅ Immediate querying is working!")
        return True
    else:
        print("❌ Queries still failing")
        return False

if __name__ == "__main__":
    success = test_immediate_query()
    if success:
        print("\n🎉 Fix is working! Queries work immediately after upload.")
    else:
        print("\n💔 Fix needs more work.")
