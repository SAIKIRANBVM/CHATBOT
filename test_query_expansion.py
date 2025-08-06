#!/usr/bin/env python3
"""Test query expansion for specific references."""

import requests
import json
import time

def test_query_expansion():
    """Test the query expansion functionality."""
    backend_url = "http://localhost:8000"
    
    # Create session first
    print("🔧 Creating test session...")
    session_response = requests.post(f"{backend_url}/session/new", json={})
    if session_response.status_code != 200:
        print(f"❌ Failed to create session: {session_response.status_code}")
        return
    
    session_data = session_response.json()
    session_id = session_data['session_id']
    tab_id = session_data['tab_id']
    print(f"✅ Session created: {session_id[:12]}...")
    
    # Upload test document
    print("📄 Uploading test document...")
    test_content = """
    AIP (Absence Intervention Plan) is a comprehensive approach to reducing student absenteeism.
    
    The plan includes four tiers:
    1. Tier 1: Whole-school prevention for 80% of students with less than 10% absence rate
    2. Tier 2: Individualized support for 50% of students with 5-10% absence rate  
    3. Tier 3: Early intervention for 10-20% of students with 10-20% absence rate
    4. Tier 4: Intensive support for 20% of students with over 20% absence rate
    
    Each tier uses specific strategies tailored to the level of absenteeism to improve attendance.
    """
    
    files = {'files': ('test_aip_detailed.txt', test_content, 'text/plain')}
    upload_response = requests.post(
        f"{backend_url}/upload?session_id={session_id}&tab_id={tab_id}",
        files=files,
        timeout=30
    )
    
    if upload_response.status_code != 200:
        print(f"❌ Failed to upload: {upload_response.status_code}")
        return
    
    print("✅ Document uploaded successfully")
    time.sleep(2)  # Wait for processing
    
    # Test queries with debug enabled
    test_queries = [
        "What is AIP?",
        "Explain the different tiers",  
        "Tell me about tier 2",
        "Explain the second tier",
        "What is the second one?",
        "tier 2",
        "second tier"
    ]
    
    print("\n🔍 Testing queries with expansion...")
    for query in test_queries:
        print(f"\n📝 Query: '{query}'")
        
        response = requests.post(
            f"{backend_url}/query?session_id={session_id}&tab_id={tab_id}",
            json={
                "query": query,
                "top_k": 5,
                "rerank_top_k": 3,
                "enable_debug": True
            },
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Sources: {data['sources_count']}, Confidence: {data['confidence']}%")
            if data['sources_count'] > 0:
                print(f"   📄 Answer: {data['answer'][:100]}...")
            else:
                print(f"   ❌ No sources found")
        else:
            print(f"   ❌ Error: {response.status_code}")
        
        time.sleep(1)

if __name__ == "__main__":
    test_query_expansion() 