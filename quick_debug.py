#!/usr/bin/env python3
"""Quick debug test."""

import requests
import json

def test_query():
    url = 'http://localhost:8000'
    
    # Create session
    r = requests.post(f'{url}/session/new', json={})
    if r.status_code != 200:
        print(f"Session creation failed: {r.status_code} - {r.text}")
        return
    
    data = r.json()
    sid = data['session_id']
    tid = data['tab_id']
    print(f"Session created: {sid[:15]}...")
    
    # Test simple query
    print("\nTesting simple query...")
    q = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                     json={'query': 'test'})
    print(f"Status: {q.status_code}")
    print(f"Response: {q.text}")

if __name__ == "__main__":
    test_query()