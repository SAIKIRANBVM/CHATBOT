#!/usr/bin/env python3
"""Test follow-up handling."""

import requests
import json
import time

def test_followups():
    url = 'http://localhost:8000'
    
    # Create session
    print("🔧 Creating session...")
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
    """
    files = {'files': ('test.txt', content, 'text/plain')}
    requests.post(f'{url}/upload', params={'session_id': sid, 'tab_id': tid}, files=files)
    print("✅ Document uploaded")
    
    # Test initial query
    print("\n🔍 Testing initial query...")
    q1 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'What are the different tiers?', 'enable_debug': True})
    data1 = q1.json()
    print(f"Initial answer: {data1.get('answer')[:200]}...")
    
    # Small delay to ensure history is saved
    time.sleep(1)
    
    # Test follow-up about specific tier
    print("\n🔄 Testing specific tier follow-up...")
    q2 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'Tell me more about tier 2', 'enable_debug': True})
    data2 = q2.json()
    print(f"Follow-up answer: {data2.get('answer')[:200]}...")
    
    # Test general follow-up
    print("\n🔄 Testing general follow-up...")
    q3 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'Can you explain that in more detail?', 'enable_debug': True})
    data3 = q3.json()
    print(f"General follow-up answer: {data3.get('answer')[:200]}...")

if __name__ == "__main__":
    test_followups() 