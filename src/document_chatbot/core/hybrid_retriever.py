"""Hybrid RAG retriever combining dense and sparse retrieval methods."""
import logging
import math
from typing import List, Dict, Any, Optional, Union, Tuple
from dataclasses import dataclass
from collections import defaultdict, Counter
import re

from langchain.schema import Document

logger = logging.getLogger(__name__)

# Import libraries with fallbacks
try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    logger.warning("rank_bm25 not available - BM25 retrieval disabled")
    BM25_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    SKLEARN_AVAILABLE = True
except ImportError:
    logger.warning("scikit-learn not available - TF-IDF retrieval disabled")
    SKLEARN_AVAILABLE = False


@dataclass
class RetrievalResult:
    """Result from hybrid retrieval."""
    documents: List[Document]
    scores: List[float]
    method_contributions: Dict[str, int]
    total_candidates: int
    retrieval_time: float
    query_analysis: Dict[str, Any]


@dataclass
class SparseResult:
    """Result from sparse retrieval method."""
    document_indices: List[int]
    scores: List[float]
    method: str


class TextPreprocessor:
    """Text preprocessing for sparse retrieval."""
    
    def __init__(self, remove_stopwords: bool = True, min_word_length: int = 2):
        """Initialize preprocessor.
        
        Args:
            remove_stopwords: Whether to remove common stopwords
            min_word_length: Minimum word length to keep
        """
        self.remove_stopwords = remove_stopwords
        self.min_word_length = min_word_length
        
        # Basic stopwords list
        self.stopwords = {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'will', 'with', 'the', 'this', 'but', 'they', 'have',
            'had', 'what', 'said', 'each', 'which', 'their', 'time', 'would',
            'there', 'been', 'who', 'oil', 'could', 'now', 'find', 'way',
            'may', 'says', 'every', 'where', 'much', 'our', 'out', 'up', 'use'
        }
    
    def preprocess_text(self, text: str) -> List[str]:
        """Preprocess text for sparse retrieval.
        
        Args:
            text: Input text to preprocess
            
        Returns:
            List of processed tokens
        """
        if not text:
            return []
        
        # Convert to lowercase and tokenize
        tokens = re.findall(r'\b\w+\b', text.lower())
        
        # Filter tokens
        filtered_tokens = []
        for token in tokens:
            # Skip short words
            if len(token) < self.min_word_length:
                continue
            
            # Skip stopwords if enabled
            if self.remove_stopwords and token in self.stopwords:
                continue
            
            filtered_tokens.append(token)
        
        return filtered_tokens
    
    def preprocess_documents(self, documents: List[Document]) -> List[List[str]]:
        """Preprocess multiple documents.
        
        Args:
            documents: List of documents to preprocess
            
        Returns:
            List of tokenized documents
        """
        return [self.preprocess_text(doc.page_content) for doc in documents]


class BM25Retriever:
    """BM25-based sparse retriever."""
    
    def __init__(self, documents: List[Document], preprocessor: TextPreprocessor):
        """Initialize BM25 retriever.
        
        Args:
            documents: List of documents to index
            preprocessor: Text preprocessor instance
        """
        if not BM25_AVAILABLE:
            raise ImportError("rank_bm25 not available for BM25 retrieval")
        
        self.documents = documents
        self.preprocessor = preprocessor
        
        # Preprocess documents
        logger.info("Preprocessing documents for BM25...")
        self.tokenized_docs = preprocessor.preprocess_documents(documents)
        
        # Initialize BM25
        logger.info("Building BM25 index...")
        self.bm25 = BM25Okapi(self.tokenized_docs)
        
        logger.info(f"BM25 index built with {len(documents)} documents")
    
    def search(self, query: str, top_k: int = 10) -> SparseResult:
        """Search using BM25.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            
        Returns:
            SparseResult with indices and scores
        """
        # Preprocess query
        query_tokens = self.preprocessor.preprocess_text(query)
        
        if not query_tokens:
            return SparseResult([], [], "bm25")
        
        # Get BM25 scores for all documents
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k documents
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        top_scores = [scores[i] for i in top_indices]
        
        # Filter out zero scores
        filtered_results = [(idx, score) for idx, score in zip(top_indices, top_scores) if score > 0]
        
        if not filtered_results:
            return SparseResult([], [], "bm25")
        
        indices, scores = zip(*filtered_results)
        
        return SparseResult(list(indices), list(scores), "bm25")


class TFIDFRetriever:
    """TF-IDF based sparse retriever."""
    
    def __init__(self, documents: List[Document], max_features: int = 10000):
        """Initialize TF-IDF retriever.
        
        Args:
            documents: List of documents to index
            max_features: Maximum number of TF-IDF features
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn not available for TF-IDF retrieval")
        
        self.documents = documents
        
        # Extract text content
        texts = [doc.page_content for doc in documents]
        
        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),  # Unigrams and bigrams
            min_df=1,
            max_df=0.8
        )
        
        # Fit and transform documents
        logger.info("Building TF-IDF index...")
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        
        logger.info(f"TF-IDF index built with {len(documents)} documents, {self.tfidf_matrix.shape[1]} features")
    
    def search(self, query: str, top_k: int = 10) -> SparseResult:
        """Search using TF-IDF similarity.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            
        Returns:
            SparseResult with indices and scores
        """
        # Transform query
        query_vector = self.vectorizer.transform([query])
        
        # Calculate similarity scores
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Get top-k documents
        top_indices = np.argsort(similarities)[::-1][:top_k]
        top_scores = similarities[top_indices]
        
        # Filter out zero scores
        filtered_results = [(int(idx), float(score)) for idx, score in zip(top_indices, top_scores) if score > 0]
        
        if not filtered_results:
            return SparseResult([], [], "tfidf")
        
        indices, scores = zip(*filtered_results)
        
        return SparseResult(list(indices), list(scores), "tfidf")


class HybridRetriever:
    """Hybrid retriever combining dense and sparse methods."""
    
    def __init__(
        self,
        documents: List[Document],
        dense_retriever_func: callable,
        sparse_methods: List[str] = None,
        alpha: float = 0.5,
        enable_query_analysis: bool = True
    ):
        """Initialize hybrid retriever.
        
        Args:
            documents: List of documents to index
            dense_retriever_func: Function for dense retrieval (vector search)
            sparse_methods: List of sparse methods to use ['bm25', 'tfidf']
            alpha: Weight for dense vs sparse (0.0 = only sparse, 1.0 = only dense)
            enable_query_analysis: Whether to analyze queries for method selection
        """
        self.documents = documents
        self.dense_retriever_func = dense_retriever_func
        self.alpha = alpha
        self.enable_query_analysis = enable_query_analysis
        
        # Default sparse methods
        if sparse_methods is None:
            sparse_methods = []
            if BM25_AVAILABLE:
                sparse_methods.append('bm25')
            if SKLEARN_AVAILABLE:
                sparse_methods.append('tfidf')
        
        self.sparse_methods = sparse_methods
        
        # Initialize sparse retrievers
        self.sparse_retrievers = {}
        self._initialize_sparse_retrievers()
        
        logger.info(f"Initialized HybridRetriever with {len(documents)} documents, "
                   f"dense weight: {alpha:.2f}, sparse methods: {sparse_methods}")
    
    def _initialize_sparse_retrievers(self):
        """Initialize sparse retrieval methods."""
        preprocessor = TextPreprocessor()
        
        for method in self.sparse_methods:
            try:
                if method == 'bm25' and BM25_AVAILABLE:
                    self.sparse_retrievers['bm25'] = BM25Retriever(self.documents, preprocessor)
                elif method == 'tfidf' and SKLEARN_AVAILABLE:
                    self.sparse_retrievers['tfidf'] = TFIDFRetriever(self.documents)
                else:
                    logger.warning(f"Sparse method '{method}' not available")
            except Exception as e:
                logger.error(f"Failed to initialize sparse retriever '{method}': {e}")
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        dense_k: Optional[int] = None,
        sparse_k: Optional[int] = None,
        rerank: bool = True
    ) -> RetrievalResult:
        """Perform hybrid retrieval.
        
        Args:
            query: Search query
            top_k: Final number of documents to return
            dense_k: Number of documents from dense retrieval (default: top_k * 2)
            sparse_k: Number of documents from sparse retrieval (default: top_k * 2)
            rerank: Whether to rerank combined results
            
        Returns:
            RetrievalResult with combined documents and metadata
        """
        import time
        start_time = time.time()
        
        # Set defaults
        dense_k = dense_k or top_k * 2
        sparse_k = sparse_k or top_k * 2
        
        # Analyze query if enabled
        query_analysis = self._analyze_query(query) if self.enable_query_analysis else {}
        
        # Adjust retrieval strategy based on query analysis
        effective_alpha = self._adjust_alpha_for_query(query, query_analysis)
        
        # Perform dense retrieval
        dense_results = self._perform_dense_retrieval(query, dense_k)
        
        # Perform sparse retrieval
        sparse_results = self._perform_sparse_retrieval(query, sparse_k)
        
        # Combine and deduplicate results
        combined_results = self._combine_results(
            dense_results, sparse_results, effective_alpha, top_k, rerank
        )
        
        # Create result object
        method_contributions = self._calculate_contributions(combined_results, dense_results, sparse_results)
        
        retrieval_time = time.time() - start_time
        
        result = RetrievalResult(
            documents=[self.documents[idx] for idx, _ in combined_results],
            scores=[score for _, score in combined_results],
            method_contributions=method_contributions,
            total_candidates=len(dense_results) + sum(len(sr.document_indices) for sr in sparse_results.values()),
            retrieval_time=retrieval_time,
            query_analysis=query_analysis
        )
        
        logger.debug(f"Hybrid retrieval completed in {retrieval_time:.3f}s: "
                    f"{len(result.documents)} docs, contributions: {method_contributions}")
        
        return result
    
    def _analyze_query(self, query: str) -> Dict[str, Any]:
        """Analyze query characteristics to inform retrieval strategy.
        
        Args:
            query: Search query
            
        Returns:
            Dictionary with query analysis
        """
        analysis = {
            'length': len(query.split()),
            'has_quotes': '"' in query,
            'has_boolean': any(op in query.upper() for op in ['AND', 'OR', 'NOT']),
            'has_numbers': bool(re.search(r'\d+', query)),
            'is_specific': False,
            'is_conceptual': False
        }
        
        # Detect specific vs conceptual queries
        specific_indicators = ['how to', 'what is', 'define', 'explain', 'show me']
        conceptual_indicators = ['concept', 'theory', 'principle', 'overview', 'summary']
        
        query_lower = query.lower()
        analysis['is_specific'] = any(indicator in query_lower for indicator in specific_indicators)
        analysis['is_conceptual'] = any(indicator in query_lower for indicator in conceptual_indicators)
        
        return analysis
    
    def _adjust_alpha_for_query(self, query: str, analysis: Dict[str, Any]) -> float:
        """Adjust dense/sparse weight based on query characteristics.
        
        Args:
            query: Search query
            analysis: Query analysis results
            
        Returns:
            Adjusted alpha value
        """
        alpha = self.alpha
        
        # Prefer sparse for specific, factual queries
        if analysis.get('is_specific') or analysis.get('has_quotes'):
            alpha = max(0.2, alpha - 0.3)
        
        # Prefer dense for conceptual queries
        elif analysis.get('is_conceptual') or analysis.get('length', 0) > 10:
            alpha = min(0.8, alpha + 0.3)
        
        # Prefer sparse for boolean queries
        elif analysis.get('has_boolean'):
            alpha = max(0.1, alpha - 0.4)
        
        return alpha
    
    def _perform_dense_retrieval(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Perform dense (vector) retrieval.
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            List of (document_index, score) tuples
        """
        try:
            # Call the dense retriever function
            dense_docs = self.dense_retriever_func(query, k)
            
            # Convert to index-score pairs
            results = []
            for doc in dense_docs:
                # Find document index
                for i, stored_doc in enumerate(self.documents):
                    if doc.page_content == stored_doc.page_content:
                        score = doc.metadata.get('score', 1.0)
                        results.append((i, float(score)))
                        break
            
            return results
            
        except Exception as e:
            logger.error(f"Dense retrieval failed: {e}")
            return []
    
    def _perform_sparse_retrieval(self, query: str, k: int) -> Dict[str, SparseResult]:
        """Perform sparse retrieval using all available methods.
        
        Args:
            query: Search query
            k: Number of documents to retrieve per method
            
        Returns:
            Dictionary mapping method names to SparseResult objects
        """
        results = {}
        
        for method_name, retriever in self.sparse_retrievers.items():
            try:
                result = retriever.search(query, k)
                results[method_name] = result
                logger.debug(f"{method_name} retrieval: {len(result.document_indices)} results")
            except Exception as e:
                logger.error(f"Sparse retrieval '{method_name}' failed: {e}")
        
        return results
    
    def _combine_results(
        self,
        dense_results: List[Tuple[int, float]],
        sparse_results: Dict[str, SparseResult],
        alpha: float,
        top_k: int,
        rerank: bool
    ) -> List[Tuple[int, float]]:
        """Combine dense and sparse results.
        
        Args:
            dense_results: Dense retrieval results
            sparse_results: Sparse retrieval results
            alpha: Weight for dense vs sparse
            top_k: Number of final results
            rerank: Whether to rerank combined results
            
        Returns:
            List of (document_index, combined_score) tuples
        """
        # Normalize scores
        dense_normalized = self._normalize_scores(dense_results)
        
        # Combine scores from all methods
        combined_scores = defaultdict(float)
        doc_methods = defaultdict(set)
        
        # Add dense scores
        for doc_idx, score in dense_normalized:
            combined_scores[doc_idx] += alpha * score
            doc_methods[doc_idx].add('dense')
        
        # Add sparse scores
        sparse_weight = (1.0 - alpha) / max(len(sparse_results), 1)
        
        for method_name, sparse_result in sparse_results.items():
            if not sparse_result.document_indices:
                continue
            
            normalized_sparse = self._normalize_scores(
                list(zip(sparse_result.document_indices, sparse_result.scores))
            )
            
            for doc_idx, score in normalized_sparse:
                combined_scores[doc_idx] += sparse_weight * score
                doc_methods[doc_idx].add(method_name)
        
        # Apply method diversity bonus
        for doc_idx in combined_scores:
            method_count = len(doc_methods[doc_idx])
            if method_count > 1:
                # Small bonus for documents found by multiple methods
                combined_scores[doc_idx] *= (1.0 + 0.1 * (method_count - 1))
        
        # Sort by combined score
        sorted_results = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Apply reranking if enabled
        if rerank and len(sorted_results) > top_k:
            sorted_results = self._rerank_results(sorted_results, top_k)
        
        return sorted_results[:top_k]
    
    def _normalize_scores(self, results: List[Tuple[int, float]]) -> List[Tuple[int, float]]:
        """Normalize scores to [0, 1] range.
        
        Args:
            results: List of (index, score) tuples
            
        Returns:
            List of (index, normalized_score) tuples
        """
        if not results:
            return []
        
        scores = [score for _, score in results]
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            # All scores are the same
            return [(idx, 1.0) for idx, _ in results]
        
        # Min-max normalization
        normalized = []
        for idx, score in results:
            norm_score = (score - min_score) / (max_score - min_score)
            normalized.append((idx, norm_score))
        
        return normalized
    
    def _rerank_results(self, results: List[Tuple[int, float]], top_k: int) -> List[Tuple[int, float]]:
        """Apply simple reranking to top results.
        
        Args:
            results: List of (index, score) tuples
            top_k: Number of top results to rerank
            
        Returns:
            Reranked list of (index, score) tuples
        """
        # Simple diversity-based reranking
        # Prefer documents from different sources/sheets
        
        if len(results) <= top_k:
            return results
        
        reranked = []
        seen_sources = set()
        
        # First pass: select diverse sources
        for doc_idx, score in results:
            if len(reranked) >= top_k:
                break
            
            doc = self.documents[doc_idx]
            source = doc.metadata.get('source', 'unknown')
            
            if source not in seen_sources or len(reranked) < top_k // 2:
                reranked.append((doc_idx, score))
                seen_sources.add(source)
        
        # Second pass: fill remaining slots with highest scores
        remaining_slots = top_k - len(reranked)
        if remaining_slots > 0:
            remaining_candidates = [r for r in results if r not in reranked]
            reranked.extend(remaining_candidates[:remaining_slots])
        
        return reranked
    
    def _calculate_contributions(
        self,
        combined_results: List[Tuple[int, float]],
        dense_results: List[Tuple[int, float]],
        sparse_results: Dict[str, SparseResult]
    ) -> Dict[str, int]:
        """Calculate contribution of each retrieval method to final results.
        
        Args:
            combined_results: Final combined results
            dense_results: Dense retrieval results
            sparse_results: Sparse retrieval results
            
        Returns:
            Dictionary mapping method names to document counts
        """
        contributions = defaultdict(int)
        
        combined_indices = {idx for idx, _ in combined_results}
        dense_indices = {idx for idx, _ in dense_results}
        
        for doc_idx in combined_indices:
            if doc_idx in dense_indices:
                contributions['dense'] += 1
            
            for method_name, sparse_result in sparse_results.items():
                if doc_idx in sparse_result.document_indices:
                    contributions[method_name] += 1
        
        return dict(contributions)
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """Get statistics about the hybrid retriever.
        
        Returns:
            Dictionary with retriever statistics
        """
        stats = {
            'total_documents': len(self.documents),
            'dense_weight': self.alpha,
            'sparse_methods': list(self.sparse_retrievers.keys()),
            'query_analysis_enabled': self.enable_query_analysis
        }
        
        # Add sparse retriever stats
        for method_name, retriever in self.sparse_retrievers.items():
            if hasattr(retriever, 'bm25'):
                stats[f'{method_name}_vocab_size'] = len(retriever.bm25.idf)
            elif hasattr(retriever, 'vectorizer'):
                stats[f'{method_name}_features'] = len(retriever.vectorizer.vocabulary_)
        
        return stats 