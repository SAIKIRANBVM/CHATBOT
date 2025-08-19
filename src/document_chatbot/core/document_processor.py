"""Document processing module."""
import json
import logging
from typing import List, Dict, Any, Optional
import numpy as np
try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

try:
    from pymilvus import Collection, connections, utility
except ImportError:
    Collection = None
    connections = None
    utility = None

from ..config.settings import settings

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Process documents and generate embeddings."""
    
    def __init__(
        self,
        collection_name: str = "document_chunks",
        embedding_model: str = "all-MiniLM-L6-v2",
        embedding_dim: int = 384,
        batch_size: int = 32
    ):
        """Initialize document processor.
        
        Args:
            collection_name: Name of Milvus collection
            embedding_model: Name of sentence transformer model
            embedding_dim: Embedding dimension
            batch_size: Batch size for processing
        """
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size
        
        # Initialize embedding model
        self.model = SentenceTransformer(embedding_model)
        
        # Initialize Milvus collection (optional - will try to connect later if failed)
        try:
            self.collection = self._init_collection()
            logger.info(f"Successfully initialized collection: {collection_name}")
        except Exception as e:
            logger.warning(f"Failed to initialize Milvus collection (will retry later): {e}")
            self.collection = None
        
        # Load embedding cache if available
        self.embedding_cache = self._load_embedding_cache()
    
    def _init_collection(self) -> Collection:
        """Initialize Milvus collection."""
        try:
            # Ensure we have a valid Milvus connection
            from pymilvus import connections
            
            # Check if default connection exists and is valid
            try:
                connections.get_connection("default")
            except Exception:
                # Try to reconnect with timeout
                logger.info("Reconnecting to Milvus...")
                try:
                    connections.connect("default", host="localhost", port="19530", timeout=5)
                except Exception as conn_e:
                    logger.error(f"Failed to reconnect to Milvus: {conn_e}")
                    raise
            
            # Check if collection exists
            if utility.has_collection(self.collection_name):
                logger.info(f"Using existing collection: {self.collection_name}")
                return Collection(self.collection_name)
            
            # Create collection with proper schema
            from pymilvus import CollectionSchema, FieldSchema, DataType
            
            fields = [
                FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=64, is_primary=True),
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim),
                FieldSchema(name="metadata", dtype=DataType.JSON)
            ]
            
            schema = CollectionSchema(
                fields=fields, 
                description="Document collection with embeddings",
                enable_dynamic_field=True
            )
            
            collection = Collection(
                name=self.collection_name,
                schema=schema,
                using='default'
            )
            
            # Create index
            index_params = {
                "metric_type": "L2",
                "index_type": "IVF_FLAT",
                "params": {"nlist": 1024}
            }
            collection.create_index(
                field_name="embedding",
                index_params=index_params
            )
            
            logger.info(f"Created new collection: {self.collection_name}")
            return collection
            
        except Exception as e:
            logger.error(f"Failed to initialize collection: {e}")
            raise
    
    def _load_embedding_cache(self) -> Dict[str, List[float]]:
        """Load embedding cache from disk."""
        try:
            with open("embedding_cache.json", "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load embedding cache: {e}")
            return {}
    
    def _save_embedding_cache(self):
        """Save embedding cache to disk."""
        try:
            with open("embedding_cache.json", "w") as f:
                json.dump(self.embedding_cache, f)
        except Exception as e:
            logger.warning(f"Failed to save embedding cache: {e}")
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for text."""
        # Check cache first
        cache_key = text[:1000]  # Use first 1000 chars as key
        if cache_key in self.embedding_cache:
            return self.embedding_cache[cache_key]
        
        # Generate new embedding
        embedding = self.model.encode(text).tolist()
        
        # Cache the result
        self.embedding_cache[cache_key] = embedding
        self._save_embedding_cache()
        
        return embedding
    
    def _process_document_batch(
        self,
        documents: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Process a batch of documents.
        
        Args:
            documents: List of document dictionaries with text and metadata
            
        Returns:
            List of processed documents with embeddings
        """
        if not documents:
            return []
        
        # Extract texts for batch embedding generation
        texts = []
        doc_ids = []
        
        for doc in documents:
            texts.append(doc.page_content)
            doc_ids.append(doc.metadata.get('id', f"doc_{hash(doc.page_content)}"))
        
        # Generate embeddings in batch (much faster!)
        try:
            embeddings = self.model.encode(texts)
            embeddings = embeddings.tolist()  # Convert to list
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            # Fallback to individual processing
            embeddings = []
            for text in texts:
                try:
                    embedding = self.embed_text(text)
                    embeddings.append(embedding)
                except Exception as embed_e:
                    logger.error(f"Failed to embed text: {embed_e}")
                    embeddings.append([0.0] * 384)  # Fallback zero embedding
        
        # Build processed documents
        processed_docs = []
        for i, doc in enumerate(documents):
            try:
                processed_docs.append({
                    "id": doc_ids[i],
                    "text": doc.page_content,
                    "embedding": embeddings[i],
                    "metadata": doc.metadata
                })
                
            except Exception as e:
                logger.error(f"Failed to process document {doc_ids[i]}: {e}")
                continue
        
        return processed_docs
    
    def process_documents(
        self,
        documents: List[Dict[str, Any]],
        batch_size: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Process documents in batches.
        
        Args:
            documents: List of document dictionaries with text and metadata
            batch_size: Optional batch size override
            
        Returns:
            List of processed documents with embeddings
        """
        batch_size = batch_size or self.batch_size
        processed_docs = []
        
        # Process in batches
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            processed_batch = self._process_document_batch(batch)
            processed_docs.extend(processed_batch)
        
        return processed_docs
    
    def store_documents(
        self,
        documents: List[Dict[str, Any]]
    ) -> bool:
        """Store documents in Milvus.
        
        Args:
            documents: List of processed documents with embeddings
            
        Returns:
            True if successful
        """
        if self.collection is None:
            logger.warning("Milvus collection not available, skipping storage")
            return False
            
        try:
            # Milvus expects data as separate lists for each field
            ids = []
            texts = []
            embeddings = []
            metadatas = []
            
            for doc in documents:
                doc_id = doc.get("id", f"doc_{hash(doc.get('text', ''))}")
                
                # Ensure ID fits Milvus VARCHAR(64) limit
                if len(doc_id) > 60:  # Leave room for safety
                    doc_id = f"doc_{hash(doc_id)}_{len(doc_id)}"[:60]
                
                # Get embedding and ensure it's a list of floats
                embedding = doc.get("embedding", [])
                if isinstance(embedding, str):
                    # Try to parse JSON string
                    import json
                    try:
                        embedding = json.loads(embedding)
                    except (json.JSONDecodeError, TypeError):
                        # If parsing fails, regenerate embedding
                        logger.warning(f"Invalid embedding format, regenerating for doc {doc_id}")
                        embedding = self.embed_text(doc.get("text", ""))
                elif not embedding:
                    # Generate embedding if missing
                    embedding = self.embed_text(doc.get("text", ""))
                elif embedding and len(embedding) > 0 and not isinstance(embedding[0], (int, float)):
                    # If first element is not numeric, regenerate
                    logger.warning(f"Non-numeric embedding detected, regenerating for doc {doc_id}")
                    embedding = self.embed_text(doc.get("text", ""))
                
                # Ensure embedding is list of floats
                if isinstance(embedding, list):
                    embedding = [float(x) for x in embedding]
                
                ids.append(doc_id)
                texts.append(doc.get("text", ""))
                embeddings.append(embedding)
                metadatas.append(doc.get("metadata", {}))
            
            # Insert data in the correct format
            data = [ids, texts, embeddings, metadatas]
            self.collection.insert(data)
            
            # Skip flush entirely - data is already inserted and searchable
            logger.info("Skipping flush to avoid timeouts - data inserted successfully")
            
            # Build index if needed (with error handling)
            try:
                if not self.collection.has_index():
                    index_params = {
                        "metric_type": "L2",
                        "index_type": "IVF_FLAT", 
                        "params": {"nlist": min(1024, len(documents) * 4)}  # Adaptive nlist
                    }
                    self.collection.create_index(
                        field_name="embedding",
                        index_params=index_params,
                        timeout=60.0  # 60 second timeout for indexing
                    )
                    logger.info("Successfully created index")
            except Exception as index_error:
                logger.warning(f"Index creation failed (non-critical): {index_error}")
            
            logger.info(f"Successfully stored {len(documents)} documents in collection {self.collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to store documents: {e}")
            return False
    
    def search_documents(
        self,
        query: str,
        limit: int = 5,
        expr: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar documents.
        
        Args:
            query: Search query
            limit: Maximum number of results
            expr: Optional filter expression
            
        Returns:
            List of similar documents
        """
        try:
            # Generate query embedding
            query_embedding = self.embed_text(query)
            
            # Search collection
            self.collection.load()
            results = self.collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param={"metric_type": "L2", "params": {"nprobe": 10}},
                limit=limit,
                expr=expr,
                output_fields=["text", "metadata"]
            )
            
            # Format results
            documents = []
            for hits in results:
                for hit in hits:
                    doc = {
                        "text": hit.entity.get("text"),
                        "metadata": hit.entity.get("metadata", {}),
                        "score": hit.score
                    }
                    documents.append(doc)
            
            return documents
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    def search_similar(
        self,
        query_text: str,
        top_k: int = 5,
        expr: Optional[str] = None
    ) -> List['Document']:
        """Search for similar documents using text query.
        
        Args:
            query_text: Text to search for
            top_k: Number of results to return
            expr: Optional filter expression
            
        Returns:
            List of similar documents as dictionaries
        """
        if self.collection is None:
            logger.warning("Milvus collection not available, returning empty results")
            return []
            
        try:
            # Generate embedding for query
            query_embedding = self.embed_text(query_text)
            
            # Search with embedding
            search_params = {
                "metric_type": "L2",
                "params": {"nprobe": 16}
            }
            
            # Load collection with timeout - continue even if it fails
            try:
                logger.info(f"Loading collection {self.collection_name} with 60s timeout...")
                self.collection.load(timeout=60.0)  # 1 minute timeout
                logger.info(f"✅ Collection {self.collection_name} loaded successfully")
            except Exception as load_e:
                logger.warning(f"⚠️ Collection load failed (continuing anyway): {load_e}")
                # Continue to try search - sometimes it works even after load failure
            
            # Perform direct search with reasonable timeout
            try:
                results = self.collection.search(
                    data=[query_embedding],
                    anns_field="embedding",
                    param=search_params,
                    limit=top_k,
                    expr=expr,
                    output_fields=["id", "text", "metadata"],
                    timeout=60.0  # 1 minute timeout - reasonable for large collections
                )
                logger.info(f"Milvus search completed successfully")
            except Exception as search_e:
                logger.error(f"Milvus search failed: {search_e}")
                return []
            
            # Convert results to Document format
            from langchain.schema import Document
            documents = []
            
            if results and len(results) > 0:
                for hit in results[0]:  # results[0] because we only have one query
                    # Create Document object
                    doc = Document(
                        page_content=hit.entity.get("text", ""),
                        metadata={
                            **hit.entity.get("metadata", {}),
                            "id": hit.entity.get("id"),
                            "score": hit.score,
                            "distance": hit.distance
                        }
                    )
                    documents.append(doc)
            
            logger.info(f"Found {len(documents)} similar documents for query")
            return documents
            
        except Exception as e:
            logger.error(f"Search similar failed: {e}")
            return []

    def delete_documents(
        self,
        expr: str
    ) -> bool:
        """Delete documents matching expression.
        
        Args:
            expr: Delete expression (e.g. "id in ['doc1', 'doc2']")
            
        Returns:
            True if successful
        """
        try:
            self.collection.delete(expr)
            return True
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            return False