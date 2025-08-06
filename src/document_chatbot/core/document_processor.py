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
        
        # Initialize Milvus collection
        self.collection = self._init_collection()
        
        # Load embedding cache if available
        self.embedding_cache = self._load_embedding_cache()
        
        logger.info(f"Successfully initialized collection: {collection_name}")
    
    def _init_collection(self) -> Collection:
        """Initialize Milvus collection."""
        try:
            # Check if collection exists
            if utility.has_collection(self.collection_name):
                logger.info(f"Using existing collection: {self.collection_name}")
                return Collection(self.collection_name)
            
            # Create collection
            fields = [
                {"name": "id", "type": "VARCHAR(64)", "is_primary": True},
                {"name": "text", "type": "VARCHAR(65535)"},
                {"name": "embedding", "type": "FLOAT_VECTOR", "dim": self.embedding_dim},
                {"name": "metadata", "type": "JSON"}
            ]
            
            collection = Collection(
                name=self.collection_name,
                schema=fields,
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
        processed_docs = []
        
        for doc in documents:
            try:
                # Generate embedding
                embedding = self.embed_text(doc["text"])
                
                # Add to processed docs
                processed_docs.append({
                    "id": doc["id"],
                    "text": doc["text"],
                    "embedding": embedding,
                    "metadata": doc["metadata"]
                })
                
            except Exception as e:
                logger.error(f"Failed to process document {doc['id']}: {e}")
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
        try:
            # Insert into collection
            self.collection.insert(documents)
            self.collection.flush()
            
            # Build index if needed
            if not self.collection.has_index():
                index_params = {
                    "metric_type": "L2",
                    "index_type": "IVF_FLAT",
                    "params": {"nlist": 1024}
                }
                self.collection.create_index(
                    field_name="embedding",
                    index_params=index_params
                )
            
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