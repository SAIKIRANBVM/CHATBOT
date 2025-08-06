#!/usr/bin/env python3
"""Test formatting and duplicate detection."""

import requests
import json
import time

def wait_for_server(url: str, max_retries: int = 30, delay: float = 1.0):
    """Wait for server to be ready."""
    for i in range(max_retries):
        try:
            response = requests.get(f"{url}/health")
            if response.status_code == 200:
                print("✅ Server is ready")
                return True
        except:
            pass
        print(f"Waiting for server... ({i+1}/{max_retries})")
        time.sleep(delay)
    raise Exception("Server failed to start")

def test_formatting_and_duplicates():
    url = 'http://localhost:8000'
    
    # Wait for server
    wait_for_server(url)
    
    # Create session
    print("\n🔧 Creating session...")
    r = requests.post(f'{url}/session/new', json={})
    sid = r.json()['session_id']
    tid = r.json()['tab_id']
    print(f"✅ Session: {sid[:15]}...")
    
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
    
    Steps to implement AIP:
    1. Identify students at risk
    2. Analyze attendance patterns
    3. Select appropriate tier
    4. Develop intervention plan
    5. Monitor progress
    """
    files = {'files': ('test.txt', content, 'text/plain')}
    requests.post(f'{url}/upload', params={'session_id': sid, 'tab_id': tid}, files=files)
    print("✅ Document uploaded")
    
    # Test initial query with formatting
    print("\n🔍 Testing initial query (should be formatted)...")
    q1 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'What are the steps to implement AIP?', 'enable_debug': True})
    data1 = q1.json()
    print(f"Initial answer:\n{data1.get('answer')}")
    
    # Small delay to ensure history is saved
    time.sleep(1)
    
    # Test follow-up
    print("\n🔄 Testing follow-up...")
    q2 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'Can you explain more about step 2?', 'enable_debug': True})
    data2 = q2.json()
    print(f"Follow-up answer:\n{data2.get('answer')}")
    
    # Test general follow-up
    print("\n🔍 Testing general follow-up...")
    q3 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'Would you like more details on any part?', 'enable_debug': True})
    data3 = q3.json()
    print(f"General follow-up answer:\n{data3.get('answer')}")

if __name__ == "__main__":
    test_formatting_and_duplicates() 