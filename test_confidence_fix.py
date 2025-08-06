#!/usr/bin/env python3
"""Test confidence calculation fix."""

import requests
import json

def test_confidence():
    """Test if confidence calculation is working properly."""
    backend_url = "http://localhost:8000"
    
    # Create session
    print("🔧 Creating test session...")
    session_response = requests.post(f"{backend_url}/session/new", json={})
    if session_response.status_code != 200:
        print(f"❌ Failed to create session: {session_response.status_code}")
        return
    
    session_data = session_response.json()
    session_id = session_data['session_id']
    tab_id = session_data['tab_id']
    
    # Upload test document
    print("📄 Uploading test document...")
    test_content = """
    AIP (Absence Intervention Plan) is a comprehensive approach to reducing student absenteeism.
    
    The plan includes four tiers:
    1. Tier 1: Whole-school prevention for 80% of students
    2. Tier 2: Individualized support for 50% of students  
    3. Tier 3: Early intervention for 10-20% of students
    4. Tier 4: Intensive support for 20% of students
    
    Each tier uses specific strategies tailored to the level of absenteeism.
    """
    
    files = {'files': ('test_confidence.txt', test_content, 'text/plain')}
    upload_response = requests.post(
        f"{backend_url}/upload?session_id={session_id}&tab_id={tab_id}",
        files=files,
        timeout=30
    )
    
    if upload_response.status_code != 200:
        print(f"❌ Upload failed: {upload_response.status_code}")
        return
    
    print("✅ Document uploaded")
    
    # Test queries
    test_queries = [
        "What is AIP?",
        "Explain the tiers",
        "differences between tiers",
        "explain different tiers"  # Should detect as duplicate
    ]
    
    print("\n🔍 Testing queries for confidence and formatting...")
    for i, query in enumerate(test_queries):
        print(f"\n📝 Query {i+1}: '{query}'")
        
        response = requests.post(
            f"{backend_url}/query?session_id={session_id}&tab_id={tab_id}",
            json={
                "query": query,
                "enable_debug": True
            },
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Sources: {data['sources_count']}")
            print(f"   📊 Confidence: {data['confidence']}%")
            print(f"   🔄 Duplicate: {data.get('duplicate_detected', False)}")
            print(f"   📄 Answer preview: {data['answer'][:150]}...")
            
            # Check if tiers are properly formatted
            if 'tier' in data['answer'].lower():
                tier_lines = [line for line in data['answer'].split('\n') if 'tier' in line.lower()]
                if tier_lines:
                    print(f"   🎯 Tier formatting: {len(tier_lines)} tier lines found")
        else:
            print(f"   ❌ Error: {response.status_code}")

if __name__ == "__main__":
    test_confidence() 