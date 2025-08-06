"""
Demo script for Document Chatbot Backend API
Demonstrates all API functionality with real examples
"""

import asyncio
import time
import json
import tempfile
from pathlib import Path
from typing import Dict, Any

import httpx

# API Configuration
API_BASE_URL = "http://localhost:8000"
API_TIMEOUT = 30.0

class ChatbotAPIDemo:
    """Demo class for testing the Chatbot API."""
    
    def __init__(self, base_url: str = API_BASE_URL):
        self.base_url = base_url
        self.session_id = None
        self.tab_id = None
        
    async def run_demo(self):
        """Run comprehensive API demonstration."""
        print("🚀 Starting Document Chatbot API Demo")
        print("=" * 50)
        
        async with httpx.AsyncClient(timeout=API_TIMEOUT) as client:
            try:
                # 1. Health Check
                await self._demo_health_check(client)
                
                # 2. Get Available Domains
                await self._demo_get_domains(client)
                
                # 3. Create Session
                await self._demo_create_session(client)
                
                # 4. Upload Documents
                await self._demo_upload_documents(client)
                
                # 5. Query Knowledge Base
                await self._demo_query_knowledge_base(client)
                
                # 6. Get Session Statistics
                await self._demo_get_session_stats(client)
                
                # 7. Test Different Domains
                await self._demo_different_domains(client)
                
                # 8. Test Error Handling
                await self._demo_error_handling(client)
                
                # 9. Cleanup
                await self._demo_cleanup_session(client)
                
                print("\n🎉 Demo completed successfully!")
                
            except Exception as e:
                print(f"\n❌ Demo failed: {e}")
                import traceback
                traceback.print_exc()
    
    async def _demo_health_check(self, client: httpx.AsyncClient):
        """Demonstrate health check endpoint."""
        print("\n1. 🏥 Health Check")
        print("-" * 20)
        
        response = await client.get(f"{self.base_url}/health")
        data = response.json()
        
        print(f"Status: {response.status_code}")
        print(f"Overall Health: {data['status']}")
        print(f"API Version: {data['version']}")
        print(f"Uptime: {data['uptime']:.1f}s")
        
        # Show service status
        for service, info in data['services'].items():
            status_emoji = "✅" if info['status'] == 'healthy' else "❌"
            print(f"  {status_emoji} {service}: {info['status']}")
    
    async def _demo_get_domains(self, client: httpx.AsyncClient):
        """Demonstrate getting available domains."""
        print("\n2. 🎯 Available Domains")
        print("-" * 25)
        
        response = await client.get(f"{self.base_url}/domains")
        data = response.json()
        
        print(f"Available domains: {', '.join(data['domains'])}")
        
        for domain, config in data['domain_configurations'].items():
            print(f"\n  📁 {domain}:")
            print(f"    - Tone: {config['tone']}")
            print(f"    - Include witty: {config['include_witty']}")
            print(f"    - Temperature: {config['temperature']}")
            print(f"    - Few-shot examples: {config['has_few_shot_examples']}")
    
    async def _demo_create_session(self, client: httpx.AsyncClient):
        """Demonstrate session creation."""
        print("\n3. 👤 Create Session")
        print("-" * 20)
        
        session_data = {
            "user_name": "Demo User",
            "domain": "default",
            "metadata": {
                "demo_mode": True,
                "created_by": "demo_script"
            }
        }
        
        response = await client.post(f"{self.base_url}/session/new", json=session_data)
        data = response.json()
        
        self.session_id = data["session_id"]
        self.tab_id = data["tab_id"]
        
        print(f"✅ Session created successfully!")
        print(f"Session ID: {self.session_id}")
        print(f"Tab ID: {self.tab_id}")
        print(f"Expires at: {data['expires_at']}")
    
    async def _demo_upload_documents(self, client: httpx.AsyncClient):
        """Demonstrate document upload."""
        print("\n4. 📄 Upload Documents")
        print("-" * 23)
        
        # Create sample documents
        documents = [
            {
                "name": "machine_learning.txt",
                "content": """
                Machine Learning Introduction
                
                Machine learning is a subset of artificial intelligence (AI) that provides systems 
                the ability to automatically learn and improve from experience without being 
                explicitly programmed. Machine learning focuses on the development of computer 
                programs that can access data and use it to learn for themselves.
                
                Types of Machine Learning:
                1. Supervised Learning: Learning with labeled examples
                2. Unsupervised Learning: Finding patterns in data without labels
                3. Reinforcement Learning: Learning through interaction and feedback
                
                Applications include:
                - Image recognition
                - Natural language processing
                - Recommendation systems
                - Autonomous vehicles
                - Medical diagnosis
                """
            },
            {
                "name": "ai_ethics.txt", 
                "content": """
                AI Ethics and Responsible AI
                
                As artificial intelligence becomes more prevalent in society, the importance of 
                ethical AI development cannot be overstated. AI ethics encompasses the moral 
                principles and techniques needed to develop AI systems responsibly.
                
                Key Principles:
                1. Fairness: AI systems should treat all individuals and groups equitably
                2. Accountability: Clear responsibility for AI decisions and outcomes
                3. Transparency: AI systems should be interpretable and explainable
                4. Privacy: Protecting personal data and individual privacy rights
                5. Safety: Ensuring AI systems are reliable and do no harm
                
                Challenges include:
                - Bias in training data and algorithms
                - Privacy concerns with data collection
                - Job displacement due to automation
                - Lack of transparency in decision-making
                - Potential misuse of AI technology
                """
            }
        ]
        
        # Create temporary files and upload
        temp_files = []
        for doc in documents:
            temp_file = tempfile.NamedTemporaryFile(
                mode='w', 
                suffix='.txt', 
                prefix=f"demo_{doc['name']}_",
                delete=False
            )
            temp_file.write(doc['content'])
            temp_file.close()
            temp_files.append((doc['name'], temp_file.name))
        
        try:
            # Upload files
            files = []
            for name, temp_path in temp_files:
                with open(temp_path, 'rb') as f:
                    files.append(("files", (name, f.read(), "text/plain")))
            
            response = await client.post(
                f"{self.base_url}/upload",
                params={"session_id": self.session_id, "tab_id": self.tab_id},
                files=files
            )
            
            data = response.json()
            
            print(f"✅ Upload completed!")
            print(f"Files processed: {data['files_processed']}")
            print(f"Chunks created: {data['chunks_created']}")
            print(f"Processing time: {data['processing_time']:.2f}s")
            print(f"Hybrid retriever built: {data['hybrid_retriever_built']}")
            
            for file_status in data['files_status']:
                status_emoji = {"success": "✅", "warning": "⚠️", "error": "❌"}[file_status['status']]
                print(f"  {status_emoji} {file_status['filename']}: {file_status['chunks']} chunks")
                
        finally:
            # Clean up temp files
            for _, temp_path in temp_files:
                Path(temp_path).unlink(missing_ok=True)
    
    async def _demo_query_knowledge_base(self, client: httpx.AsyncClient):
        """Demonstrate querying the knowledge base."""
        print("\n5. 🔍 Query Knowledge Base")
        print("-" * 27)
        
        # Test different types of queries
        queries = [
            {
                "query": "What is machine learning?",
                "description": "Basic information query",
                "domain": "education"
            },
            {
                "query": "What are the types of machine learning?",
                "description": "Detailed technical query", 
                "domain": "technical"
            },
            {
                "query": "What are the main ethical concerns with AI?",
                "description": "Ethics and policy query",
                "domain": "default"
            }
        ]
        
        for i, query_test in enumerate(queries, 1):
            print(f"\n  Query {i}: {query_test['description']}")
            print(f"  Question: \"{query_test['query']}\"")
            print(f"  Domain: {query_test['domain']}")
            
            query_data = {
                "session_id": self.session_id,
                "tab_id": self.tab_id,
                "query": query_test['query'],
                "domain": query_test['domain'],
                "user_name": "Demo User",
                "top_k": 3,
                "rerank_top_k": 2,
                "enable_debug": True
            }
            
            response = await client.post(f"{self.base_url}/query", json=query_data)
            data = response.json()
            
            if data['success']:
                print(f"  ✅ Query successful!")
                print(f"  Answer: {data['answer'][:200]}...")
                print(f"  Confidence: {data['confidence']}%")
                print(f"  Sources used: {data['sources_count']}")
                print(f"  Processing time: {data['processing_time']:.2f}s")
                
                if 'prompt_info' in data:
                    print(f"  Prompt domain: {data['prompt_info']['domain']}")
                    print(f"  Prompt tone: {data['prompt_info']['tone']}")
                
                if 'retrieval_info' in data:
                    print(f"  Retrieval method: {data['retrieval_info']['method']}")
            else:
                print(f"  ❌ Query failed: {data.get('error', 'Unknown error')}")
            
            # Small delay between queries
            await asyncio.sleep(1)
    
    async def _demo_get_session_stats(self, client: httpx.AsyncClient):
        """Demonstrate getting session statistics."""
        print("\n6. 📊 Session Statistics")
        print("-" * 25)
        
        response = await client.get(f"{self.base_url}/session/{self.session_id}/stats")
        data = response.json()
        
        print(f"Session ID: {data['session_id']}")
        print(f"Created: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(data['created_at']))}")
        print(f"Last accessed: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(data['last_accessed']))}")
        print(f"Tabs: {data['tabs_count']}")
        print(f"Total messages: {data['total_messages']}")
        print(f"Documents: {data['documents_count']}")
        
        print("Features enabled:")
        for feature, enabled in data['features'].items():
            emoji = "✅" if enabled else "❌"
            print(f"  {emoji} {feature}")
    
    async def _demo_different_domains(self, client: httpx.AsyncClient):
        """Demonstrate different prompt domains."""
        print("\n7. 🎭 Different Prompt Domains")
        print("-" * 32)
        
        query = "Explain machine learning in simple terms"
        domains = ["default", "education"]
        
        for domain in domains:
            print(f"\n  Testing domain: {domain}")
            
            query_data = {
                "session_id": self.session_id,
                "tab_id": self.tab_id,
                "query": query,
                "domain": domain,
                "enable_debug": False
            }
            
            response = await client.post(f"{self.base_url}/query", json=query_data)
            data = response.json()
            
            if data['success']:
                print(f"  Answer: {data['answer'][:150]}...")
                print(f"  Tone detected: {data.get('prompt_info', {}).get('tone', 'unknown')}")
            else:
                print(f"  ❌ Failed: {data.get('error', 'Unknown error')}")
    
    async def _demo_error_handling(self, client: httpx.AsyncClient):
        """Demonstrate error handling."""
        print("\n8. ⚠️ Error Handling")
        print("-" * 20)
        
        # Test invalid session
        print("  Testing invalid session...")
        response = await client.post(f"{self.base_url}/query", json={
            "session_id": "invalid_session",
            "tab_id": "invalid_tab",
            "query": "test query"
        })
        
        print(f"  Status: {response.status_code} (expected 404)")
        
        # Test invalid domain
        print("  Testing invalid domain...")
        response = await client.post(f"{self.base_url}/session/new", json={
            "domain": "nonexistent_domain"
        })
        
        print(f"  Status: {response.status_code} (expected 422)")
        
        # Test empty query
        print("  Testing empty query...")
        response = await client.post(f"{self.base_url}/query", json={
            "session_id": self.session_id,
            "tab_id": self.tab_id,
            "query": ""
        })
        
        print(f"  Status: {response.status_code} (expected 422)")
    
    async def _demo_cleanup_session(self, client: httpx.AsyncClient):
        """Demonstrate session cleanup."""
        print("\n9. 🧹 Cleanup Session")
        print("-" * 21)
        
        response = await client.delete(f"{self.base_url}/session/{self.session_id}")
        data = response.json()
        
        print(f"✅ {data['message']}")
        
        # Verify session is deleted
        response = await client.get(f"{self.base_url}/session/{self.session_id}/stats")
        print(f"Verification status: {response.status_code} (expected 404)")

async def main():
    """Main demo function."""
    print("Document Chatbot Backend API Demo")
    print("Make sure the API server is running on http://localhost:8000")
    print("Start the server with: cd to project root, then uvicorn backend.api:app --reload")
    
    # Check if API is accessible
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{API_BASE_URL}/health")
            if response.status_code != 200:
                print(f"❌ API not accessible. Status: {response.status_code}")
                return
    except Exception as e:
        print(f"❌ Cannot connect to API: {e}")
        print("Please start the API server first:")
        print("  cd backend")
        print("  uvicorn api:app --reload")
        return
    
    # Run the demo
    demo = ChatbotAPIDemo()
    await demo.run_demo()

if __name__ == "__main__":
    asyncio.run(main()) 