"""
Smart Milvus Manager - Session-based collections with intelligent lifecycle management
"""
import logging
import hashlib
import time
from typing import List, Optional, Dict, Any
from langchain.schema import Document
from sentence_transformers import SentenceTransformer
from pymilvus import (
    connections, 
    Collection, 
    CollectionSchema, 
    FieldSchema, 
    DataType,
    utility
)

logger = logging.getLogger(__name__)

class SmartMilvusManager:
    """
    Smart session-based collection management:
    - Creates lightweight collections per session
    - Auto-drops old unused collections
    - Fast loading with proper schema
    - No migration headaches
    """
    
    def __init__(self, 
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 host: str = "localhost",
                 port: str = "19530",
                 max_collections: int = 10):
        
        self.host = host
        self.port = port
        self.max_collections = max_collections
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self._is_connected = False
        self.active_collections = {}  # Track active collections
        
        # Initialize connection
        self._connect()
        self._cleanup_old_collections()
    
    def _connect(self):
        """Connect to Milvus"""
        try:
            if not self._is_connected:
                connections.connect("default", host=self.host, port=self.port, timeout=10.0)
                self._is_connected = True
                logger.info(f"✅ Connected to Milvus at {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"❌ Failed to connect to Milvus: {e}")
            raise
    
    def _cleanup_old_collections(self):
        """Remove old session collections to keep system clean"""
        try:
            collections = utility.list_collections()
            session_collections = [c for c in collections if c.startswith("session_")]
            
            if len(session_collections) > self.max_collections:
                # Drop oldest collections
                collections_to_drop = session_collections[:-self.max_collections]
                logger.info(f"🧹 Cleaning up {len(collections_to_drop)} old collections")
                
                for collection_name in collections_to_drop:
                    try:
                        utility.drop_collection(collection_name)
                        logger.info(f"🗑️ Dropped old collection: {collection_name}")
                    except Exception as e:
                        logger.warning(f"⚠️ Failed to drop {collection_name}: {e}")
            
            # Also drop the problematic shared_documents if it exists
            if utility.has_collection("shared_documents"):
                logger.info("🗑️ Removing problematic shared_documents collection")
                utility.drop_collection("shared_documents")
                
        except Exception as e:
            logger.warning(f"⚠️ Cleanup warning: {e}")
    
    def _create_session_schema(self) -> CollectionSchema:
        """Create lightweight schema for session collections"""
        fields = [
            FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="chunk_id", dtype=DataType.INT64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384)
        ]
        
        schema = CollectionSchema(
            fields=fields,
            description="Lightweight session-based document collection"
        )
        return schema
    
    def _get_collection_name(self, session_id: str, tab_id: str) -> str:
        """Generate clean collection name"""
        clean_session = session_id.replace("-", "_").replace(":", "_")
        clean_tab = tab_id.replace("-", "_").replace(":", "_")
        return f"session_{clean_session}_{clean_tab}"
    
    def create_session_collection(self, session_id: str, tab_id: str) -> Optional[Collection]:
        """Create and prepare a session collection quickly"""
        collection_name = self._get_collection_name(session_id, tab_id)
        
        try:
            # Drop if exists (fresh start)
            if utility.has_collection(collection_name):
                utility.drop_collection(collection_name)
                logger.info(f"🗑️ Dropped existing collection: {collection_name}")
            
            # Create new collection
            schema = self._create_session_schema()
            collection = Collection(collection_name, schema)
            
            # Create simple IVF_FLAT index (faster than HNSW for small datasets)
            index_params = {
                "index_type": "IVF_FLAT",
                "metric_type": "L2",
                "params": {"nlist": 128}
            }
            
            collection.create_index(field_name="embedding", index_params=index_params)
            logger.info(f"✅ Created collection with IVF_FLAT index: {collection_name}")
            
            # Cache the collection
            self.active_collections[collection_name] = collection
            return collection
            
        except Exception as e:
            logger.error(f"❌ Failed to create collection {collection_name}: {e}")
            return None
    
    def store_documents(self, 
                       documents: List[Document], 
                       session_id: str,
                       tab_id: str) -> bool:
        """Store documents in session collection"""
        if not documents:
            return True
        
        collection_name = self._get_collection_name(session_id, tab_id)
        
        try:
            # Create collection if not exists
            if collection_name not in self.active_collections:
                collection = self.create_session_collection(session_id, tab_id)
                if not collection:
                    return False
            else:
                collection = self.active_collections[collection_name]
            
            # Generate embeddings
            texts = [doc.page_content for doc in documents]
            embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
            
            # Prepare data for insertion
            doc_texts = []
            doc_ids = []
            chunk_ids = []
            embedding_vectors = []
            
            for i, doc in enumerate(documents):
                doc_texts.append(doc.page_content)
                doc_ids.append(doc.metadata.get('id', f'doc_{i}'))
                chunk_ids.append(i)
                embedding_vectors.append(embeddings[i].tolist())
            
            # Insert data
            data = [doc_texts, doc_ids, chunk_ids, embedding_vectors]
            collection.insert(data)
            collection.flush()
            
            logger.info(f"✅ Stored {len(documents)} documents in {collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to store documents: {e}")
            return False
    
    def search_documents(self, 
                        query_text: str,
                        session_id: str,
                        tab_id: str,
                        top_k: int = 10) -> List[Document]:
        """Search documents in session collection"""
        collection_name = self._get_collection_name(session_id, tab_id)
        
        try:
            # Get collection
            if collection_name not in self.active_collections:
                if utility.has_collection(collection_name):
                    collection = Collection(collection_name)
                    self.active_collections[collection_name] = collection
                else:
                    logger.warning(f"⚠️ Collection {collection_name} not found")
                    return []
            else:
                collection = self.active_collections[collection_name]
            
            # Load collection with short timeout
            try:
                collection.load(timeout=30.0)
            except Exception as load_e:
                logger.warning(f"⚠️ Load failed: {load_e}")
                return []
            
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query_text])
            
            # Search parameters
            search_params = {
                "metric_type": "L2",
                "params": {"nprobe": 10}
            }
            
            # Perform search
            results = collection.search(
                data=query_embedding,
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                output_fields=["text", "doc_id", "chunk_id"],
                timeout=15.0
            )
            
            # Convert results to Documents
            documents = []
            if results and len(results) > 0:
                for hit in results[0]:
                    doc = Document(
                        page_content=hit.entity.get("text", ""),
                        metadata={
                            "id": hit.entity.get("doc_id", ""),
                            "chunk_id": hit.entity.get("chunk_id", 0),
                            "score": hit.score
                        }
                    )
                    documents.append(doc)
            
            logger.info(f"✅ Found {len(documents)} documents in {collection_name}")
            return documents
            
        except Exception as e:
            logger.error(f"❌ Search failed: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        try:
            collections = utility.list_collections()
            session_collections = [c for c in collections if c.startswith("session_")]
            
            return {
                "total_collections": len(collections),
                "session_collections": len(session_collections),
                "active_collections": len(self.active_collections),
                "max_collections": self.max_collections
            }
        except Exception as e:
            return {"error": str(e)}
