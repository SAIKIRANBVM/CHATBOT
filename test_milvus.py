"""Test script to verify Milvus connection and create a test collection."""
import os
import sys
from pathlib import Path

# Add the src directory to the Python path
sys.path.append(str(Path(__file__).parent))

from pymilvus import utility
from src.document_chatbot.core.vector_store import milvus_connection
from src.document_chatbot.config.settings import settings

def test_milvus_connection():
    """Test connection to Milvus and create a test collection."""
    print("Testing Milvus connection...")
    
    try:
        # Connect to Milvus
        milvus_connection.connect()
        print(f"✅ Successfully connected to Milvus at {settings.milvus_host}:{settings.milvus_port}")
        
        # Create a test collection
        collection_name = "test_collection"
        print(f"\nCreating test collection '{collection_name}'...")
        
        # Drop the collection if it exists
        if utility.has_collection(collection_name):
            utility.drop_collection(collection_name)
            print(f"Dropped existing collection: {collection_name}")
        
        # Create a new collection
        collection = milvus_connection.create_collection(
            collection_name=collection_name,
            dim=1536  # Default dimension for text-embedding-3-small
        )
        print(f"✅ Created collection: {collection_name}")
        
        # List all collections
        collections = utility.list_collections()
        print("\nAvailable collections:", collections)
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("\nTroubleshooting steps:")
        print("1. Make sure Milvus is running in Docker")
        print("2. Check that the host and port in .env match your Docker configuration")
        print("3. Verify your Docker container is healthy (run 'docker ps')")
        print("4. Check Docker logs for any errors (run 'docker logs <container_name>')")
        return False
    finally:
        # Always disconnect
        milvus_connection.disconnect()

if __name__ == "__main__":
    test_milvus_connection()
