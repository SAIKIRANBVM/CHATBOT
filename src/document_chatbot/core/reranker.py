"""Document reranking utilities for improved RAG performance."""
from typing import List, Tuple, Optional
import logging
from langchain.schema import Document
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# Set Hugging Face cache directory explicitly
os.environ['HF_HOME'] = str(Path.home() / '.cache' / 'huggingface')

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError as e:
    logger.warning(f"sentence-transformers not available, reranking disabled: {e}")
    CROSS_ENCODER_AVAILABLE = False
    
    class CrossEncoder:
        def __init__(self, *args, **kwargs):
            pass
        def predict(self, *args, **kwargs):
            return []
        def __call__(self, *args, **kwargs):
            return []


class DocumentReranker:
    """Reranks documents using cross-encoder models for better relevance."""
    
    def __init__(
        self, 
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: Optional[int] = None,
        enabled: bool = True
    ):
        """Initialize the reranker.
        
        Args:
            model_name: Name of the cross-encoder model to use
            top_k: Number of top documents to return after reranking
            enabled: Whether reranking is enabled
        """
        self.model_name = model_name
        self.top_k = top_k
        self.enabled = enabled and CROSS_ENCODER_AVAILABLE
        self.model = None
        
        if self.enabled and CROSS_ENCODER_AVAILABLE:
            try:
                logger.info(f"Initializing reranker with model: {model_name}")
                # Set cache directory through environment variable
                cache_dir = Path(os.environ.get('HF_HOME', Path.home() / '.cache' / 'huggingface'))
                cache_dir.mkdir(parents=True, exist_ok=True)
                
                self.model = CrossEncoder(
                    model_name,
                    device='cpu'  # Explicitly set to CPU to avoid CUDA issues
                )
                logger.info(f"Successfully initialized reranker with model: {model_name}")
            except Exception as e:
                logger.error(f"Failed to initialize reranker with model {model_name}: {str(e)}")
                logger.exception("Reranker initialization error:")
                self.enabled = False
                self.model = None
        else:
            logger.info("Reranking disabled")
    
    def rerank(
        self, 
        query: str, 
        documents: List[Document], 
        top_k: Optional[int] = None
    ) -> List[Document]:
        """Rerank documents based on relevance to query.
        
        Args:
            query: The search query
            documents: List of documents to rerank
            top_k: Number of top documents to return
            
        Returns:
            Reranked list of documents
        """
        if not self.enabled or not documents:
            return documents
        
        if len(documents) <= 1:
            return documents
        
        try:
            # Prepare pairs for cross-encoder
            pairs = [(query, doc.page_content) for doc in documents]
            
            # Get relevance scores
            scores = self.model.predict(pairs)
            
            # Combine documents with scores
            doc_scores = list(zip(documents, scores))
            
            # Sort by relevance score (descending)
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Update metadata with rerank scores
            reranked_docs = []
            for doc, score in doc_scores:
                doc_copy = Document(
                    page_content=doc.page_content,
                    metadata={
                        **doc.metadata,
                        'rerank_score': float(score),
                        'original_score': doc.metadata.get('score', 0.0)
                    }
                )
                reranked_docs.append(doc_copy)
            
            # Return top_k documents
            final_k = top_k or self.top_k or len(reranked_docs)
            result = reranked_docs[:final_k]
            
            logger.info(f"Reranked {len(documents)} documents, returning top {len(result)}")
            return result
            
        except Exception as e:
            logger.error(f"Error during reranking: {e}")
            return documents
    
    def get_relevance_scores(self, query: str, documents: List[Document]) -> List[float]:
        """Get relevance scores for documents without reranking.
        
        Args:
            query: The search query
            documents: List of documents to score
            
        Returns:
            List of relevance scores
        """
        if not self.enabled or not documents:
            return [0.0] * len(documents)
        
        try:
            pairs = [(query, doc.page_content) for doc in documents]
            scores = self.model.predict(pairs)
            return [float(score) for score in scores]
        except Exception as e:
            logger.error(f"Error getting relevance scores: {e}")
            return [0.0] * len(documents)


class HybridReranker:
    """Combines multiple reranking strategies."""
    
    def __init__(
        self,
        cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        diversity_weight: float = 0.1,
        enabled: bool = True
    ):
        """Initialize hybrid reranker.
        
        Args:
            cross_encoder_model: Cross-encoder model for relevance scoring
            diversity_weight: Weight for diversity in final ranking
            enabled: Whether reranking is enabled
        """
        self.reranker = DocumentReranker(cross_encoder_model, enabled=enabled)
        self.diversity_weight = diversity_weight
        self.enabled = enabled
    
    def rerank(
        self, 
        query: str, 
        documents: List[Document], 
        top_k: Optional[int] = None
    ) -> List[Document]:
        """Hybrid reranking combining relevance and diversity.
        
        Args:
            query: The search query
            documents: List of documents to rerank
            top_k: Number of top documents to return
            
        Returns:
            Reranked list of documents
        """
        if not self.enabled or not documents:
            return documents
        
        # First, rerank by relevance
        relevance_ranked = self.reranker.rerank(query, documents, top_k=None)
        
        if len(relevance_ranked) <= 3:
            return relevance_ranked[:top_k] if top_k else relevance_ranked
        
        # Then apply diversity-aware selection
        diverse_docs = self._diversify_selection(relevance_ranked, top_k or len(relevance_ranked))
        
        return diverse_docs
    
    def _diversify_selection(self, documents: List[Document], top_k: int) -> List[Document]:
        """Select diverse documents from ranked list."""
        if len(documents) <= top_k:
            return documents
        
        selected = [documents[0]]  # Always include the most relevant
        
        for candidate in documents[1:]:
            if len(selected) >= top_k:
                break
            
            # Check diversity with already selected documents
            is_diverse = self._is_diverse(candidate, selected)
            
            if is_diverse or len(selected) < top_k // 2:
                selected.append(candidate)
        
        # Fill remaining slots with highest scored documents
        while len(selected) < top_k and len(selected) < len(documents):
            for doc in documents:
                if doc not in selected and len(selected) < top_k:
                    selected.append(doc)
                    break
            else:
                break
        
        return selected
    
    def _is_diverse(self, candidate: Document, selected: List[Document]) -> bool:
        """Check if candidate document is sufficiently diverse."""
        candidate_text = candidate.page_content.lower()
        
        for selected_doc in selected:
            selected_text = selected_doc.page_content.lower()
            
            # Simple diversity check based on text similarity
            common_words = set(candidate_text.split()) & set(selected_text.split())
            total_words = set(candidate_text.split()) | set(selected_text.split())
            
            if total_words:
                similarity = len(common_words) / len(total_words)
                if similarity > 0.7:  # Too similar
                    return False
        
        return True 