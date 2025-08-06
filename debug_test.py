#!/usr/bin/env python3
"""Debug test to trace the issue."""

import requests
import json

def debug_test():
    url = 'http://localhost:8000'
    
    # Create session
    print("🔧 Creating session...")
    r = requests.post(f'{url}/session/new', json={})
    print(f"Session response: {r.status_code} - {r.json()}")
    sid = r.json()['session_id']
    tid = r.json()['tab_id']
    
    # Upload document
    print("\n📄 Uploading document...")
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
    upload_response = requests.post(f'{url}/upload', params={'session_id': sid, 'tab_id': tid}, files=files)
    print(f"Upload response: {upload_response.status_code}")
    print(f"Upload details: {upload_response.json()}")
    
    # Test query with debug
    print("\n🔍 Testing query with debug...")
    q = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                     json={'query': 'What is Tier 2?', 'enable_debug': True})
    print(f"Query response status: {q.status_code}")
    data = q.json()
    print(f"Query response keys: {list(data.keys())}")
    print(f"Success: {data.get('success')}")
    print(f"Answer: {data.get('answer')[:100]}...")
    
    if data.get('raw_answer'):
        print(f"Raw answer: {data['raw_answer']}")
    if data.get('prompt_info'):
        print(f"Prompt info: {data['prompt_info']}")
    if data.get('retrieval_info'):
        print(f"Retrieval info: {data['retrieval_info']}")
    if data.get('sources'):
        print(f"Sources: {len(data['sources'])} found")
        for i, source in enumerate(data['sources'][:2]):
            print(f"  Source {i+1}: {source.get('content', '')[:100]}...")
    
    # Test follow-up
    print("\n🔄 Testing follow-up...")
    q2 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'explain it in more detail', 'enable_debug': True})
    data2 = q2.json()
    print(f"Follow-up status: {q2.status_code}")
    print(f"Follow-up success: {data2.get('success')}")
    print(f"Follow-up answer: {data2.get('answer')[:100]}...")

if __name__ == "__main__":
    debug_test() 