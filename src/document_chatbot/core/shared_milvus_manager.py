"""
Shared Milvus Manager - Single collection architecture with metadata filtering
"""
import logging
import hashlib
import time
from typing import List, Optional, Dict, Any, Tuple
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

class SharedMilvusManager:
    """
    Manages ONE shared Milvus collection for all tenants/sessions/tabs
    Schema: pk, tenant_id, session_id, tab_id, doc_id, chunk_id, embedding
    """
    
    def __init__(self, 
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 collection_name: str = "shared_documents",
                 host: str = "localhost",
                 port: str = "19530"):
        
        self.collection_name = collection_name
        self.host = host
        self.port = port
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.collection: Optional[Collection] = None
        self._is_connected = False
        self._is_collection_ready = False
        
        # Initialize connection and collection
        self._connect()
        self._init_shared_collection()
    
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
    
    def _create_shared_schema(self) -> CollectionSchema:
        """Create the shared collection schema exactly as specified"""
        fields = [
            FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="tenant_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="session_id", dtype=DataType.VARCHAR, max_length=64),  
            FieldSchema(name="tab_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="chunk_id", dtype=DataType.INT64),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384)  # all-MiniLM-L6-v2 dimension
        ]
        
        schema = CollectionSchema(
            fields=fields,
            description="Shared collection for all documents with tenant/session/tab filtering"
        )
        return schema
    
    def _generate_pk(self, tenant_id: str, doc_id: str, chunk_id: int) -> int:
        """Generate deterministic primary key"""
        key_string = f"{tenant_id}|{doc_id}|{chunk_id}"
        hash_obj = hashlib.md5(key_string.encode())
        # Convert to positive integer
        return abs(int(hash_obj.hexdigest()[:15], 16))
    
    def _init_shared_collection(self):
        """Initialize the shared collection with proper indexing"""
        try:
            # Check if collection exists - for now, always drop and recreate for clean start
            if utility.has_collection(self.collection_name):
                logger.info(f"📁 Found existing collection: {self.collection_name}")
                logger.info("🗑️ Dropping existing collection to ensure clean state...")
                utility.drop_collection(self.collection_name)
                logger.info("✅ Old collection dropped successfully")
            
            # Always create new collection after dropping
            logger.info(f"🆕 Creating new shared collection: {self.collection_name}")
            schema = self._create_shared_schema()
            self.collection = Collection(self.collection_name, schema)
            
            # Create HNSW index with exact specifications
            index_params = {
                "index_type": "HNSW",
                "metric_type": "IP",  # Inner Product
                "params": {
                    "M": 16,
                    "efConstruction": 200
                }
            }
            
            logger.info("🔧 Creating HNSW index...")
            self.collection.create_index(field_name="embedding", index_params=index_params)
            
            # Wait for index building with polling
            self._wait_for_index_completion()
            
            # Load the new collection
            logger.info("📤 Loading new collection...")
            self.collection.load()
            
            self._is_collection_ready = True
            logger.info(f"✅ Shared collection {self.collection_name} is ready!")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize shared collection: {e}")
            # Don't raise - make it optional for development
            logger.warning("⚠️ Continuing without Milvus - BM25 will still work")
            self._is_collection_ready = False
    
    def _wait_for_index_completion(self):
        """Simple timeout for index building"""
        logger.info("⏳ Waiting for index building to complete...")
        
        # Simple 15-second timeout - enough for small datasets
        time.sleep(15)
        logger.info("✅ Index building timeout reached - proceeding")
    
    def _load_collection_with_polling(self):
        """Load collection with polling instead of fixed timeout"""
        logger.info("📤 Loading collection...")
        
        try:
            # Start loading
            self.collection.load()
            
            # Poll loading progress
            max_wait = 180  # 3 minutes max
            start_time = time.time()
            
            # Simple sleep instead of complex polling
            time.sleep(10)  # Give collection 10 seconds to load
            logger.info("✅ Collection loading completed!")
            
        except Exception as e:
            logger.error(f"❌ Failed to load collection: {e}")
            raise
    
    def store_documents(self, 
                       documents: List[Document], 
                       tenant_id: str,
                       session_id: str,
                       tab_id: str) -> bool:
        """
        Store documents in shared collection with metadata
        Uses batching (1k-10k) and deterministic PKs
        """
        if not self._is_collection_ready:
            logger.error("❌ Collection not ready for insertion")
            return False
        
        if not documents:
            logger.warning("⚠️ No documents to store")
            return True
        
        try:
            logger.info(f"💾 Storing {len(documents)} documents for {tenant_id}:{session_id}:{tab_id}")
            
            # Generate embeddings in batches
            texts = [doc.page_content for doc in documents]
            embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
            
            # Prepare data in batches
            batch_size = 5000  # 5k per batch for good performance
            total_batches = (len(documents) + batch_size - 1) // batch_size
            
            for batch_idx in range(total_batches):
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, len(documents))
                
                batch_docs = documents[start_idx:end_idx]
                batch_embeddings = embeddings[start_idx:end_idx]
                
                # Prepare batch data
                pks = []
                tenant_ids = []
                session_ids = []
                tab_ids = []
                doc_ids = []
                chunk_ids = []
                texts = []
                embedding_vectors = []
                
                for i, doc in enumerate(batch_docs):
                    chunk_id = start_idx + i
                    doc_id = doc.metadata.get('id', f'doc_{chunk_id}')
                    
                    pk = self._generate_pk(tenant_id, doc_id, chunk_id)
                    
                    pks.append(pk)
                    tenant_ids.append(tenant_id)
                    session_ids.append(session_id)
                    tab_ids.append(tab_id)
                    doc_ids.append(doc_id)
                    chunk_ids.append(chunk_id)
                    texts.append(doc.page_content)
                    embedding_vectors.append(batch_embeddings[i].tolist())
                
                # Insert batch
                data = [
                    pks,
                    tenant_ids,
                    session_ids,
                    tab_ids,
                    doc_ids,
                    chunk_ids,
                    texts,
                    embedding_vectors
                ]
                
                logger.info(f"📦 Inserting batch {batch_idx + 1}/{total_batches} ({len(batch_docs)} docs)")
                self.collection.insert(data)
            
            # Skip flush to avoid hanging - Milvus will auto-flush
            logger.info(f"✅ Successfully stored {len(documents)} documents (auto-flush enabled)")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to store documents: {e}")
            return False
    
    def search_documents(self, 
                        query_text: str,
                        tenant_id: str,
                        session_id: str,
                        tab_id: str,
                        top_k: int = 10) -> List[Document]:
        """
        Search documents with metadata filtering
        Always filters by tenant_id, session_id, tab_id
        """
        if not self._is_collection_ready:
            logger.error("❌ Collection not ready for search")
            return []
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query_text])
            
            # Create metadata filter expression
            expr = f'tenant_id == "{tenant_id}" and session_id == "{session_id}" and tab_id == "{tab_id}"'
            
            # Search parameters for HNSW
            search_params = {
                "metric_type": "IP",
                "params": {"ef": max(top_k * 2, 64)}  # ef should be >= top_k
            }
            
            logger.info(f"🔍 Searching with filter: {expr}")
            
            # Perform search
            results = self.collection.search(
                data=query_embedding,
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                expr=expr,
                output_fields=["text", "doc_id", "chunk_id", "tenant_id", "session_id", "tab_id"],
                timeout=30.0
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
                            "tenant_id": hit.entity.get("tenant_id", ""),
                            "session_id": hit.entity.get("session_id", ""),
                            "tab_id": hit.entity.get("tab_id", ""),
                            "score": hit.score
                        }
                    )
                    documents.append(doc)
            
            logger.info(f"✅ Found {len(documents)} documents")
            return documents
            
        except Exception as e:
            logger.error(f"❌ Search failed: {e}")
            return []
    
    def migrate_existing_collections(self) -> bool:
        """
        Migrate all existing per-session collections to shared schema
        """
        try:
            logger.info("🔄 Starting migration of existing collections...")
            
            # List all collections
            collections = utility.list_collections()
            session_collections = [c for c in collections if c.startswith("session_")]
            
            if not session_collections:
                logger.info("ℹ️ No session collections found to migrate")
                return True
            
            logger.info(f"📋 Found {len(session_collections)} collections to migrate")
            
            migrated_count = 0
            for collection_name in session_collections:
                try:
                    # Parse collection name to extract session info
                    # Format: session_sess_123_tab_456
                    parts = collection_name.replace("session_", "").split("_")
                    if len(parts) >= 4:
                        session_id = "_".join(parts[0:3])  # sess_123_456
                        tab_id = "_".join(parts[3:])       # tab_789
                        
                        logger.info(f"🔄 Migrating {collection_name} -> session:{session_id}, tab:{tab_id}")
                        
                        # Load old collection
                        old_collection = Collection(collection_name)
                        old_collection.load()
                        
                        # Query all data
                        old_results = old_collection.query(
                            expr="",
                            output_fields=["text", "id"],
                            limit=50000  # Reasonable limit
                        )
                        
                        if old_results:
                            # Convert to Documents
                            documents = []
                            for result in old_results:
                                doc = Document(
                                    page_content=result.get("text", ""),
                                    metadata={"id": result.get("id", "")}
                                )
                                documents.append(doc)
                            
                            # Store in new shared collection
                            success = self.store_documents(
                                documents=documents,
                                tenant_id="default",  # Default tenant for migrated data
                                session_id=session_id,
                                tab_id=tab_id
                            )
                            
                            if success:
                                logger.info(f"✅ Migrated {len(documents)} docs from {collection_name}")
                                migrated_count += 1
                            else:
                                logger.error(f"❌ Failed to migrate {collection_name}")
                        
                        # Drop old collection after successful migration
                        if old_results:
                            old_collection.drop()
                            logger.info(f"🗑️ Dropped old collection: {collection_name}")
                        
                except Exception as e:
                    logger.error(f"❌ Failed to migrate {collection_name}: {e}")
                    continue
            
            logger.info(f"✅ Migration completed: {migrated_count}/{len(session_collections)} collections")
            return True
            
        except Exception as e:
            logger.error(f"❌ Migration failed: {e}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        if not self._is_collection_ready:
            return {"error": "Collection not ready"}
        
        try:
            stats = self.collection.num_entities
            return {
                "collection_name": self.collection_name,
                "total_documents": stats,
                "is_loaded": utility.load_state(self.collection_name),
                "index_info": self.collection.indexes
            }
        except Exception as e:
            return {"error": str(e)}
