"""RAG (Retrieval-Augmented Generation) pipeline implementation."""
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import logging

from langchain.schema import Document

from .document_processor import DocumentProcessor
from .openai_llm import OpenAIChat
from .context_manager import ContextManager
from .response_formatter import ResponseFormatter
from .prompt_templates import get_template
from .reranker import HybridReranker, DocumentReranker
from .tracing import tracing
from ..config import settings

logger = logging.getLogger(__name__)

class RAGPipeline:
    """End-to-end RAG pipeline with retrieval, reranking, and generation components."""
    
    def __init__(
        self,
        collection_name: str = "documents",
        llm_model: str = "gpt-4.1-mini",
        temperature: float = 0.7,
        use_cache: bool = True,
        batch_size: int = 100,
        max_history: int = 5,
        max_context_length: int = 4000,
        prompt_template: str = "base",
        enable_reranking: bool = True,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        **kwargs
    ):
        """Initialize the RAG pipeline.
        
        Args:
            collection_name: Name of the Milvus collection to use
            llm_model: Name of the LLM model to use
            temperature: Sampling temperature for generation (0-2)
            use_cache: Whether to use embedding caching
            batch_size: Batch size for document processing
            max_history: Maximum number of conversation turns to keep in history
            max_context_length: Maximum number of tokens for context window
            prompt_template: Which prompt template to use ('base' or 'detailed')
            enable_reranking: Whether to enable document reranking
            reranker_model: Cross-encoder model for reranking
            **kwargs: Additional keyword arguments
        """
        self.document_processor = DocumentProcessor(
            collection_name=collection_name,
            use_cache=use_cache,
            batch_size=batch_size,
            **kwargs
        )
        
        self.llm = OpenAIChat(
            model_name=llm_model,
            temperature=temperature,
            callback_manager=tracing.callback_manager if tracing.enabled else None
        )
        
        self.context_manager = ContextManager(
            max_history=max_history,
            max_context_length=max_context_length
        )
        
        self.response_formatter = ResponseFormatter()
        self.prompt_template = get_template(prompt_template)
        
        # Initialize reranker
        self.enable_reranking = enable_reranking
        if enable_reranking:
            self.reranker = HybridReranker(
                cross_encoder_model=reranker_model,
                enabled=True
            )
            logger.info(f"Initialized RAG pipeline with reranking ({reranker_model})")
        else:
            self.reranker = None
            logger.info("Initialized RAG pipeline without reranking")
        
        # Default system prompt
        self.default_system_prompt = """You are a helpful AI assistant that answers questions based on the provided context. 
If the context doesn't contain enough information to answer the question, say that you don't know. 
Be concise and accurate in your responses."""
        
        logger.info(f"Initialized RAG pipeline with {llm_model}")
    
    @tracing.trace(name="add_documents", component="rag")
    def add_documents(self, documents: List[Document], **kwargs) -> int:
        """Add documents to the vector store."""
        return self.document_processor.add_documents(documents, **kwargs)
    
    @tracing.trace(name="query", component="rag")
    def query(self, query: str, top_k: int = 5, rerank_top_k: int = 3, **kwargs) -> Dict[str, Any]:
        """Query the RAG pipeline with a question.
        
        Args:
            query: The question to ask
            top_k: Number of relevant documents to retrieve initially
            rerank_top_k: Number of documents to return after reranking
            **kwargs: Additional keyword arguments
            
        Returns:
            Dictionary containing response and metadata
        """
        # Add user question to history
        self.context_manager.add_to_history("user", query)
        
        # Retrieve relevant documents
        logger.debug(f"Retrieving {top_k} documents for query: {query[:50]}...")
        retrieved_docs = self.document_processor.search_similar(
            query=query,
            k=top_k,
            **kwargs
        )
        
        # Apply reranking if enabled
        if self.enable_reranking and self.reranker and len(retrieved_docs) > 1:
            logger.debug(f"Reranking documents...")
            retrieved_docs = self.reranker.rerank(
                query=query,
                documents=retrieved_docs,
                top_k=rerank_top_k
            )
            logger.debug(f"After reranking: {len(retrieved_docs)} documents")
        
        # Update context with retrieved documents
        self.context_manager.update_context(retrieved_docs)
        
        # Generate response with context documents
        system_prompt = kwargs.get('system_prompt', self.default_system_prompt)
        
        response = self.llm.generate(
            query=query,
            context_docs=retrieved_docs,
            system_prompt=system_prompt
        )
        
        # Calculate confidence from similarity scores
        similarity_scores = [doc.metadata.get('score', 0) for doc in retrieved_docs]
        if self.enable_reranking:
            # Also consider rerank scores
            rerank_scores = [doc.metadata.get('rerank_score', 0) for doc in retrieved_docs]
            # Combine scores (weighted average)
            combined_scores = [
                0.6 * sim + 0.4 * rerank 
                for sim, rerank in zip(similarity_scores, rerank_scores)
            ]
            confidence = self.response_formatter.calculate_confidence(combined_scores)
        else:
            confidence = self.response_formatter.calculate_confidence(similarity_scores)
        
        # Format the final response - clean ChatGPT-like by default
        formatted_response = self.response_formatter.format_with_sources(
            response_text=response,
            sources=retrieved_docs,
            confidence=confidence,
            include_sources=False,  # Clean response without sources
            include_confidence=False  # Clean response without confidence
        )
        
        # Add assistant response to history
        self.context_manager.add_to_history("assistant", formatted_response)
        
        return {
            "answer": formatted_response,
            "sources": retrieved_docs,
            "confidence": confidence,
            "context": self.context_manager.context_window,
            "reranked": self.enable_reranking and len(retrieved_docs) > 1
        }
    
    def _format_prompt(self, query: str, context: str, history: str) -> str:
        """Format the prompt using the selected template."""
        return self.prompt_template.system.format(
            context=context,
            history=history,
            query=query
        ) + "\n\n" + self.prompt_template.user.format(query=query)
    
    def clear_history(self) -> None:
        """Clear the conversation history and context."""
        self.context_manager.clear()
        logger.info("Cleared conversation history and context")
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get information about the pipeline configuration."""
        return {
            "llm_model": self.llm.model_name,
            "temperature": self.llm.temperature,
            "collection_name": self.document_processor.collection_name,
            "reranking_enabled": self.enable_reranking,
            "reranker_model": self.reranker.reranker.model_name if self.reranker else None,
            "tracing_enabled": tracing.enabled,
            "vector_dim": self.document_processor.vector_dim,
            "prompt_template": self.prompt_template.__class__.__name__
        }
    
    def __call__(self, query: str, **kwargs) -> Dict[str, Any]:
        """Alias for query method to make the pipeline callable."""
        return self.query(query, **kwargs)
