#!/usr/bin/env python3
"""Quick test to demonstrate working confidence scores."""

import requests
import json

def test_working_system():
    url = 'http://localhost:8000'
    
    # Create session
    print("🔧 Creating session...")
    r = requests.post(f'{url}/session/new', json={})
    sid = r.json()['session_id']
    tid = r.json()['tab_id']
    print(f"✅ Session: {sid[:15]}...")
    
    # Upload document
    print("📄 Uploading document...")
    content = """
    AIP (Absence Intervention Plan) is a comprehensive approach to reducing student absenteeism.
    
    The plan includes four tiers:
    1. Tier 1: Whole-school prevention for 80% of students
    2. Tier 2: Individualized support for 50% of students 
    3. Tier 3: Early intervention for 10-20% of students
    4. Tier 4: Intensive support for 20% of students with severe attendance issues
    
    Each tier uses specific strategies tailored to the level of absenteeism.
    """
    files = {'files': ('test.txt', content, 'text/plain')}
    requests.post(f'{url}/upload', params={'session_id': sid, 'tab_id': tid}, files=files)
    print("✅ Document uploaded")
    
    # Test query
    print("🔍 Testing query...")
    q = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                     json={'query': 'What is Tier 2?'})
    data = q.json()
    
    print(f"✅ Query Success: {data['success']}")
    print(f"📊 Confidence: {data['confidence']}%") 
    print(f"📄 Sources: {data['sources_count']}")
    print(f"💬 Answer: {data['answer'][:100]}...")
    
    # Test follow-up
    print("\n🔄 Testing follow-up...")
    q2 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'explain it in more detail'})
    data2 = q2.json()
    
    print(f"✅ Follow-up Success: {data2['success']}")
    print(f"📊 Confidence: {data2['confidence']}%") 
    print(f"📄 Sources: {data2['sources_count']}")

if __name__ == "__main__":
    test_working_system() 