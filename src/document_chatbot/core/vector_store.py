"""Milvus vector store implementation."""
from typing import List, Optional, Dict, Any
from pymilvus import connections, utility, Collection, FieldSchema, DataType, CollectionSchema
import logging
from ..config.settings import settings

logger = logging.getLogger(__name__)

class MilvusConnection:
    """Handles connection to Milvus vector database."""
    
    def __init__(self):
        """Initialize the Milvus connection."""
        self.connected = False
        self.collections = {}
    
    def connect(self):
        """Establish connection to Milvus."""
        if self.connected:
            return
            
        try:
            connections.connect(
                "default",
                host=settings.milvus_host,
                port=settings.milvus_port,
                user=settings.milvus_user or None,
                password=settings.milvus_password or None,
                db_name=settings.milvus_db
            )
            self.connected = True
            logger.info("Successfully connected to Milvus")
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise
    
    def disconnect(self):
        """Close the Milvus connection."""
        if self.connected:
            connections.disconnect("default")
            self.connected = False
            logger.info("Disconnected from Milvus")
    
    def create_collection(self, collection_name: str, dim: int = 1536) -> Collection:
        """Create a new collection with the given name and vector dimension.
        
        Args:
            collection_name: Name of the collection to create
            dim: Dimension of the vector embeddings
            
        Returns:
            The created collection
        """
        if not self.connected:
            self.connect()
            
        if utility.has_collection(collection_name):
            logger.warning(f"Collection {collection_name} already exists")
            return Collection(collection_name)
        
        # Define the collection schema
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
            FieldSchema(name="metadata", dtype=DataType.JSON),
            FieldSchema(name="document_id", dtype=DataType.VARCHAR, max_length=255),
        ]
        
        schema = CollectionSchema(
            fields=fields,
            description="Document chunks with embeddings",
            enable_dynamic_field=True
        )
        
        # Create collection
        collection = Collection(name=collection_name, schema=schema)
        
        # Create index for vector search
        index_params = {
            "index_type": "IVF_FLAT",
            "metric_type": "L2",
            "params": {"nlist": 1024}
        }
        
        collection.create_index(
            field_name="embedding",
            index_params=index_params
        )
        
        logger.info(f"Created collection {collection_name} with vector dimension {dim}")
        return collection
    
    def get_collection(self, collection_name: str) -> Optional[Collection]:
        """Get a collection by name.
        
        Args:
            collection_name: Name of the collection to retrieve
            
        Returns:
            The collection if it exists, None otherwise
        """
        if not self.connected:
            self.connect()
            
        if utility.has_collection(collection_name):
            return Collection(collection_name)
        return None
    
    def drop_collection(self, collection_name: str):
        """Drop a collection.
        
        Args:
            collection_name: Name of the collection to drop
        """
        if not self.connected:
            self.connect()
            
        if utility.has_collection(collection_name):
            utility.drop_collection(collection_name)
            logger.info(f"Dropped collection {collection_name}")
    
    def __del__(self):
        """Ensure connection is closed when the object is destroyed."""
        self.disconnect()

# Create a singleton instance
milvus_connection = MilvusConnection()