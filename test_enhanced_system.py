#!/usr/bin/env python3
"""Comprehensive test for enhanced document chatbot system."""
import sys
import os
import io
import tempfile
import json
from pathlib import Path

# Set up console encoding for Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_connections():
    """Test all service connections."""
    print("🔗 Testing Service Connections")
    print("-" * 40)
    
    # Initialize connection manager first
    from document_chatbot.core.connection_manager import initialize_connections
    initialize_connections()
    
    # Test Redis
    try:
        import redis
        from document_chatbot.config.settings import settings
        
        redis_client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            decode_responses=True
        )
        
        if redis_client.ping():
            print("✅ Redis: Connected and healthy")
        else:
            print("❌ Redis: Connection failed")
    except Exception as e:
        print(f"❌ Redis: Error - {e}")
    
    # Test Milvus
    try:
        from pymilvus import connections, utility
        from document_chatbot.core.connection_manager import connection_manager
        
        # Use the connection manager to ensure proper connection handling
        with connection_manager.get_healthy_connection("milvus"):
            collections = utility.list_collections()
            print("✅ Milvus: Connected and healthy")
    except Exception as e:
        print(f"❌ Milvus: Error - {e}")
    
    # Test OpenAI
    try:
        from openai import OpenAI
        
        client = OpenAI(api_key=settings.openai_api_key)
        # Simple test
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Say 'OK'"}],
            max_tokens=5
        )
        if response.choices[0].message.content:
            print("✅ OpenAI: Connected and healthy")
        else:
            print("❌ OpenAI: No response received")
    except Exception as e:
        print(f"❌ OpenAI: Error - {e}")

def test_enhanced_document_loader():
    """Test enhanced document loading capabilities."""
    print("\n📄 Testing Enhanced Document Loader")
    print("-" * 40)
    
    from document_chatbot.utils.enhanced_document_loader import EnhancedDocumentLoader
    
    loader = EnhancedDocumentLoader()
    
    # Test with different file types
    test_files = []
    
    # Create test CSV
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write("Name,Age,City\nJohn,25,New York\nJane,30,London\nBob,35,Paris")
        test_files.append(f.name)
    
    # Create test JSON
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump({"users": [{"name": "Alice", "role": "admin"}, {"name": "Bob", "role": "user"}]}, f)
        test_files.append(f.name)
    
    # Create test TXT
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("This is a test document.\nIt contains multiple lines.\nUsed for testing document loading.")
        test_files.append(f.name)
    
    # Test loading
    for file_path in test_files:
        try:
            documents, metadata = loader.load_document(file_path)
            file_type = Path(file_path).suffix
            print(f"✅ {file_type}: Loaded {metadata.chunk_count} chunks ({metadata.file_type})")
            
            if documents:
                print(f"   Sample content: {documents[0].page_content[:100]}...")
        except Exception as e:
            print(f"❌ {Path(file_path).suffix}: Error - {e}")
        finally:
            # Cleanup
            try:
                os.unlink(file_path)
            except:
                pass

def test_semantic_chunking():
    """Test semantic chunking functionality."""
    print("\n🧠 Testing Semantic Chunking")
    print("-" * 40)
    
    try:
        from document_chatbot.utils.semantic_chunker import SemanticChunker
        from langchain.schema import Document
        
        chunker = SemanticChunker(enabled=True)
        
        # Test document
        test_text = """
        Introduction to AI Systems
        Artificial Intelligence has revolutionized many industries. It enables machines to learn and make decisions.
        
        Machine Learning Basics
        Machine learning is a subset of AI. It involves training algorithms on data to make predictions.
        
        Deep Learning Overview
        Deep learning uses neural networks with multiple layers. It's particularly effective for image and text processing.
        """
        
        documents = chunker.split_text(test_text)
        
        if documents:
            print(f"✅ Semantic Chunking: Created {len(documents)} chunks")
            for i, doc in enumerate(documents[:2]):  # Show first 2
                print(f"   Chunk {i+1}: {doc.page_content[:80]}...")
        else:
            print("❌ Semantic Chunking: No chunks created")
            
    except Exception as e:
        print(f"❌ Semantic Chunking: Error - {e}")

def test_response_enhancement():
    """Test conversational response enhancement."""
    print("\n💬 Testing Response Enhancement")
    print("-" * 40)
    
    try:
        from document_chatbot.core.response_enhancer import ResponseEnhancer
        
        enhancer = ResponseEnhancer(user_name="TestUser")
        
        # Test cases
        test_cases = [
            ("What is AIP?", "AIP is the Attendance Improvement Plan for New Mexico schools.", False),
            ("System is showing error", "Check the configuration file and restart the service.", True),
            ("How do I log in?", "Enter your credentials on the login page and click submit.", False)
        ]
        
        for query, raw_response, is_serious in test_cases:
            enhanced = enhancer.enhance_response(query, raw_response, confidence=85)
            
            print(f"Query: {query}")
            print(f"Enhanced: {enhanced[:120]}...")
            print(f"Serious context: {is_serious}")
            print()
            
    except Exception as e:
        print(f"❌ Response Enhancement: Error - {e}")

def test_session_management():
    """Test Redis session management."""
    print("\n🗄️ Testing Session Management")
    print("-" * 40)
    
    try:
        from document_chatbot.core.session_manager import RedisSessionManager
        
        session_manager = RedisSessionManager()
        
        # Test session creation
        session_id = "test_session_123"
        tab_id = "test_tab_A"
        
        success = session_manager.create_session(session_id, {"test": True})
        print(f"✅ Session Creation: {'Success' if success else 'Failed'}")
        
        # Test message storage
        msg_id = session_manager.add_chat_message(
            session_id, tab_id, "user", "What is machine learning?"
        )
        print(f"✅ Message Storage: Message ID {msg_id}")
        
        # Test message retrieval
        history = session_manager.get_chat_history(session_id, tab_id, limit=10)
        print(f"✅ Message Retrieval: {len(history)} messages")
        
        # Test health check
        health = session_manager.health_check()
        print(f"✅ Redis Health: {health['status']}")
        
        # Cleanup
        session_manager.clear_session(session_id)
        print("✅ Cleanup: Session cleared")
        
    except Exception as e:
        print(f"❌ Session Management: Error - {e}")

def test_connection_manager():
    """Test connection manager functionality."""
    print("\n🔌 Testing Connection Manager")
    print("-" * 40)
    
    try:
        from document_chatbot.core.connection_manager import connection_manager, initialize_connections
        
        # Initialize connections
        initialize_connections()
        
        # Check health
        health_summary = connection_manager.get_health_summary()
        
        print(f"✅ Total Services: {health_summary['total_services']}")
        print(f"✅ Healthy Services: {health_summary['healthy_services']}")
        print(f"✅ Overall Status: {health_summary['overall_status']}")
        
        for service_name, service_health in health_summary['services'].items():
            status_icon = "✅" if service_health['status'] == 'healthy' else "❌"
            print(f"{status_icon} {service_name}: {service_health['status']} ({service_health['response_time_ms']:.1f}ms)")
        
    except Exception as e:
        print(f"❌ Connection Manager: Error - {e}")

def test_comprehensive_workflow():
    """Test end-to-end workflow."""
    print("\n🚀 Testing Complete Workflow")
    print("-" * 40)
    
    try:
        from document_chatbot.core.session_rag_pipeline import SessionRAGPipeline
        from document_chatbot.utils.enhanced_document_loader import EnhancedDocumentLoader
        
        # Initialize pipeline
        pipeline = SessionRAGPipeline(
            enable_reranking=True,
            enable_semantic_chunking=True
        )
        
        session_id = "workflow_test_session"
        tab_id = "workflow_test_tab"
        
        # Create session
        success = pipeline.create_session(session_id)
        print(f"✅ Session Created: {'Success' if success else 'Failed'}")
        
        # Create test document
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("""
            Artificial Intelligence Overview
            
            AI is transforming industries worldwide. Machine learning algorithms can process vast amounts of data 
            to identify patterns and make predictions. Deep learning, a subset of ML, uses neural networks 
            to achieve human-like performance in tasks such as image recognition and natural language processing.
            
            Applications include healthcare diagnosis, autonomous vehicles, financial fraud detection, and 
            personalized recommendations. The future of AI promises even more innovative solutions.
            """)
            test_file = f.name
        
        try:
            # Load and process document
            loader = EnhancedDocumentLoader()
            documents, metadata = loader.load_document(test_file)
            
            if documents:
                # Add to pipeline
                result = pipeline.add_documents(session_id, tab_id, documents)
                print(f"✅ Documents Added: {result['processed_chunks']} chunks")
                
                # Test query
                response = pipeline.query(
                    session_id, tab_id, 
                    "What is artificial intelligence?",
                    top_k=3, rerank_top_k=2
                )
                
                print(f"✅ Query Response: {len(response['answer'])} characters")
                print(f"   Sources: {response['sources_used']}")
                print(f"   Confidence: {response['confidence']}%")
                print(f"   Processing time: {response['processing_time']:.2f}s")
                print(f"   Sample answer: {response['answer'][:150]}...")
                
        finally:
            # Cleanup
            pipeline.clear_tab(session_id, tab_id)
            os.unlink(test_file)
            print("✅ Cleanup completed")
            
    except Exception as e:
        print(f"❌ Comprehensive Workflow: Error - {e}")

def main():
    """Run all tests."""
    print("🧪 Enhanced Document Chatbot System Test")
    print("=" * 50)
    
    # Run all tests
    test_connections()
    test_enhanced_document_loader()
    test_semantic_chunking()
    test_response_enhancement()
    test_session_management()
    test_connection_manager()
    test_comprehensive_workflow()
    
    print("\n" + "=" * 50)
    print("✅ Testing Complete!")
    print("\n📋 Next Steps:")
    print("1. Start API server: python run_api.py")
    print("2. Test API endpoints: python test_api.py")
    print("3. Access API docs: http://127.0.0.1:8000/docs")
    print("4. Monitor health: http://127.0.0.1:8000/health")

if __name__ == "__main__":
    main() 