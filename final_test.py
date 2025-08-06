#!/usr/bin/env python3
"""Final comprehensive test."""

import requests
import json
import time

def comprehensive_test():
    url = 'http://localhost:8000'
    
    print("🚀 FINAL COMPREHENSIVE TEST")
    print("=" * 50)
    
    # Create session
    print("\n1. Creating session...")
    r = requests.post(f'{url}/session/new', json={})
    sid = r.json()['session_id']
    tid = r.json()['tab_id']
    print(f"✅ Session: {sid[:15]}...")
    
    # Upload document
    print("\n2. Uploading comprehensive document...")
    content = """
    AIP (Absence Intervention Plan) is a comprehensive approach to reducing student absenteeism.
    
    The plan includes four tiers based on severity:
    
    Tier 1: Whole-school prevention
    - Target: 80% of students with less than 5% absence rate
    - Focus: Universal strategies for everyone
    - Methods: School-wide policies, positive school climate
    
    Tier 2: Individualized support  
    - Target: 15% of students with 5-10% absence rate
    - Focus: Targeted early support for at-risk students
    - Methods: Individual check-ins, family engagement
    
    Tier 3: Early intervention
    - Target: 4% of students with 10-20% absence rate  
    - Focus: Focused measures to prevent escalation
    - Methods: Attendance contracts, school-based services
    
    Tier 4: Intensive support
    - Target: 1% of students with over 20% absence rate
    - Focus: Deep personalized interventions
    - Methods: Wraparound services, community partnerships
    
    Implementation steps:
    1. Identify students at risk through data analysis
    2. Analyze attendance patterns and root causes
    3. Select appropriate tier based on absence rate
    4. Develop personalized intervention plan
    5. Monitor progress and adjust strategies
    """
    
    files = {'files': ('comprehensive_test.txt', content, 'text/plain')}
    upload_resp = requests.post(f'{url}/upload', params={'session_id': sid, 'tab_id': tid}, files=files)
    print(f"✅ Upload status: {upload_resp.status_code}")
    
    # Wait for processing
    time.sleep(2)
    
    # Test 1: Structured content formatting
    print("\n3. Testing structured formatting...")
    q1 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'What are the different tiers in AIP?'})
    data1 = q1.json()
    print(f"Response 1:")
    print(f"{data1.get('answer')}")
    print(f"Sources: {data1.get('sources_count', 0)}")
    
    # Small delay
    time.sleep(1)
    
    # Test 2: Follow-up question (reference resolution)
    print(f"\n4. Testing follow-up question...")
    q2 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'Can you explain the second one in more detail?'})
    data2 = q2.json()
    print(f"Response 2:")
    print(f"{data2.get('answer')}")
    
    # Test 3: Duplicate detection
    print(f"\n5. Testing duplicate detection...")
    q3 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'What are the tiers in the AIP plan?'})
    data3 = q3.json()
    print(f"Response 3:")
    print(f"{data3.get('answer')}")
    
    # Test 4: Simple conversational response
    print(f"\n6. Testing conversational understanding...")
    q4 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'Would you like more details on any part?'})
    data4 = q4.json()
    print(f"Response 4:")
    print(f"{data4.get('answer')}")
    
    # Test 5: Simple "no" response
    print(f"\n7. Testing 'no' response...")
    q5 = requests.post(f'{url}/query', params={'session_id': sid, 'tab_id': tid}, 
                      json={'query': 'no'})
    data5 = q5.json()
    print(f"Response 5:")
    print(f"{data5.get('answer')}")
    
    print(f"\n" + "=" * 50)
    print("✅ COMPREHENSIVE TEST COMPLETED")

if __name__ == "__main__":
    comprehensive_test()