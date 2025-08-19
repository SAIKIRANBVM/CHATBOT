#!/usr/bin/env python3
"""
Test script to verify Milvus storage fix is working
"""
import requests
import json
import time

def test_milvus_storage():
    base_url = "http://localhost:8000"
    
    print("🧪 Testing Milvus Storage Fix...")
    print("=" * 50)
    
    # 1. Create session
    print("1. Creating session...")
    session_resp = requests.post(f"{base_url}/session/new", json={
        "user_name": "Test User",
        "domain": "default"
    })
    
    if session_resp.status_code == 200:
        session_data = session_resp.json()
        session_id = session_data['session_id']
        tab_id = session_data['tab_id']
        print(f"✅ Session created: {session_id}")
    else:
        print(f"❌ Session creation failed: {session_resp.status_code}")
        return
    
    # 2. Upload a document with meaningful content
    print("\n2. Uploading document...")
    test_content = """
    The Attendance Improvement Plan (AIP) is an online system that helps New Mexico schools create attendance improvement plans.
    
    Tier 1: Universal prevention strategies for all students
    Tier 2: Targeted interventions for at-risk students  
    Tier 3: Intensive support for chronically absent students
    Tier 4: Wraparound services for severe absenteeism
    
    The system tracks attendance trends and monitors progress through reporting periods.
    """
    
    files = {
        'files': ('test_aip.txt', test_content.encode(), 'text/plain')
    }
    
    upload_resp = requests.post(
        f"{base_url}/upload?session_id={session_id}&tab_id={tab_id}",
        files=files
    )
    
    if upload_resp.status_code == 200:
        upload_data = upload_resp.json()
        print(f"✅ Document uploaded: {upload_data['chunks_created']} chunks")
        print(f"   Hybrid retriever built: {upload_data.get('hybrid_retriever_built', False)}")
    else:
        print(f"❌ Upload failed: {upload_resp.status_code}")
        return
    
    # Wait for processing
    print("\n⏳ Waiting for document processing...")
    time.sleep(3)
    
    # 3. Test queries
    test_queries = [
        ("what is aip?", "simple"),
        ("explain the tiers", "moderate"), 
        ("develop a comprehensive attendance strategy using all tiers", "complex")
    ]
    
    print("\n3. Testing queries...")
    for i, (query, expected_complexity) in enumerate(test_queries, 1):
        print(f"\n   Query {i}: '{query}'")
        print(f"   Expected complexity: {expected_complexity}")
        
        query_resp = requests.post(
            f"{base_url}/query?session_id={session_id}&tab_id={tab_id}",
            json={"query": query}
        )
        
        if query_resp.status_code == 200:
            query_data = query_resp.json()
            success = query_data.get('success', False)
            sources_count = query_data.get('sources_count', 0)
            confidence = query_data.get('confidence', 0)
            
            print(f"   ✅ Query processed: success={success}, sources={sources_count}, confidence={confidence}")
            
            if success and sources_count > 0:
                answer = query_data.get('answer', '')
                print(f"   📝 Answer preview: {answer[:100]}...")
            else:
                print(f"   ⚠️ No sources found - may indicate Milvus storage issue")
        else:
            print(f"   ❌ Query failed: {query_resp.status_code}")
    
    print(f"\n🎯 Test completed for session: {session_id}")

if __name__ == "__main__":
    test_milvus_storage()
