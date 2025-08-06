"""Session-aware RAG pipeline with Redis integration."""
from typing import List, Dict, Any, Optional
import logging
import time

from langchain.schema import Document

from .rag_pipeline import RAGPipeline
from .session_manager import RedisSessionManager, ChatMessage
from .document_processor import DocumentProcessor
from .openai_llm import OpenAIChat
from .reranker import HybridReranker
from ..utils.semantic_chunker import SemanticChunker
from ..config.settings import settings

logger = logging.getLogger(__name__)


class SessionRAGPipeline:
    """RAG pipeline with session and tab isolation using Redis."""
    
    def __init__(
        self,
        llm_model: str = "gpt-4.1-mini",
        temperature: float = 0.7,
        enable_reranking: bool = True,  
        enable_semantic_chunking: bool = True,
        **kwargs
    ):
        """Initialize session-aware RAG pipeline.
        
        Args:
            llm_model: LLM model to use
            temperature: Sampling temperature
            enable_reranking: Whether to enable reranking
            enable_semantic_chunking: Whether to use semantic chunking
            **kwargs: Additional arguments
        """
        self.session_manager = RedisSessionManager()
        
        # Initialize LLM
        self.llm = OpenAIChat(
            model_name=llm_model,
            temperature=temperature
        )
        
        # Initialize reranker if enabled
        # Always enable reranking by default
        self.reranker = HybridReranker(enabled=True)
        
        # Initialize semantic chunker if enabled
        if enable_semantic_chunking:
            self.semantic_chunker = SemanticChunker(enabled=True)
        else:
            self.semantic_chunker = None
        
        # Initialize document processor for embeddings
        self.document_processor = DocumentProcessor(
            collection_name="temp_embeddings",  # Temporary collection for embeddings
            use_cache=True
        )
        
        logger.info(f"Initialized SessionRAGPipeline with {llm_model}")
    
    def create_session(
        self, 
        session_id: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Create a new session.
        
        Args:
            session_id: Unique session identifier
            metadata: Optional session metadata
            
        Returns:
            True if session created successfully
        """
        return self.session_manager.create_session(session_id, metadata)
    
    def add_documents(
        self, 
        session_id: str, 
        tab_id: str, 
        documents: List[Document]
    ) -> Dict[str, Any]:
        """Add documents to a specific session/tab.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            documents: List of documents to add
            
        Returns:
            Dictionary with processing results
        """
        try:
            start_time = time.time()
            
            # Process documents with semantic chunking if enabled
            if self.semantic_chunker:
                logger.info(f"Processing {len(documents)} documents with semantic chunking")
                processed_docs = self.semantic_chunker.split_documents(documents)
            else:
                logger.info(f"Processing {len(documents)} documents with basic chunking")
                processed_docs = documents
            
            # Generate embeddings for the documents
            embeddings = self.document_processor.embed_documents(processed_docs)
            
            # Add embedding data to document metadata
            for doc, embedding in zip(processed_docs, embeddings):
                doc.metadata['embedding'] = embedding
                doc.metadata['session_id'] = session_id
                doc.metadata['tab_id'] = tab_id
                doc.metadata['processed_at'] = time.time()
            
            # Store documents in Redis
            success = self.session_manager.store_documents(session_id, tab_id, processed_docs)
            
            processing_time = time.time() - start_time
            
            result = {
                'success': success,
                'original_documents': len(documents),
                'processed_chunks': len(processed_docs),
                'processing_time': round(processing_time, 2),
                'chunking_method': 'semantic' if self.semantic_chunker else 'basic'
            }
            
            if success:
                logger.info(f"Successfully processed {len(documents)} documents into {len(processed_docs)} chunks for {session_id}:{tab_id}")
            else:
                logger.error(f"Failed to store documents for {session_id}:{tab_id}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error adding documents to {session_id}:{tab_id}: {e}")
            return {
                'success': False,
                'error': str(e),
                'original_documents': len(documents),
                'processed_chunks': 0
            }
    
    def query(
        self, 
        session_id: str, 
        tab_id: str, 
        question: str,
        top_k: int = 5,
        rerank_top_k: int = 3,
        include_chat_history: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """Query documents for a specific session/tab.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            question: User question
            top_k: Number of documents to retrieve initially
            rerank_top_k: Number of documents after reranking
            include_chat_history: Whether to include chat history in context
            **kwargs: Additional arguments
            
        Returns:
            Dictionary with response and metadata
        """
        try:
            start_time = time.time()
            
            # Get documents for this session/tab
            documents = self.session_manager.get_documents(session_id, tab_id)
            
            if not documents:
                return {
                    'answer': "I don't have any documents to search in this tab. Please upload some documents first.",
                    'sources': [],
                    'confidence': 0,
                    'session_id': session_id,
                    'tab_id': tab_id,
                    'processing_time': 0
                }
            
            # Extract embeddings from documents
            doc_embeddings = []
            docs_without_embeddings = []
            
            for doc in documents:
                if 'embedding' in doc.metadata:
                    doc_embeddings.append(doc.metadata['embedding'])
                else:
                    docs_without_embeddings.append(doc)
            
            # Generate embeddings for documents that don't have them
            if docs_without_embeddings:
                new_embeddings = self.document_processor.embed_documents(docs_without_embeddings)
                for doc, embedding in zip(docs_without_embeddings, new_embeddings):
                    doc.metadata['embedding'] = embedding
                    doc_embeddings.append(embedding)
            
            # Search similar documents
            retrieved_docs = self._search_similar_docs(
                question, 
                documents, 
                doc_embeddings, 
                top_k
            )
            
            # Apply reranking if enabled
            if self.reranker and len(retrieved_docs) > 1:
                retrieved_docs = self.reranker.rerank(
                    query=question,
                    documents=retrieved_docs,
                    top_k=rerank_top_k
                )
            
            # Get chat history for context if requested
            chat_context = ""
            if include_chat_history:
                chat_history = self.session_manager.get_chat_history(
                    session_id, tab_id, limit=5
                )
                if chat_history:
                    chat_context = self._format_chat_history(chat_history)
            
            # Generate response
            response = self._generate_response(
                question, 
                retrieved_docs, 
                chat_context
            )
            
            # Add user question to chat history
            self.session_manager.add_chat_message(
                session_id, tab_id, "user", question
            )
            
            # Add assistant response to chat history
            self.session_manager.add_chat_message(
                session_id, tab_id, "assistant", response
            )
            
            processing_time = time.time() - start_time
            
            return {
                'answer': response,
                'sources': retrieved_docs,
                'confidence': self._calculate_confidence(retrieved_docs),
                'session_id': session_id,
                'tab_id': tab_id,
                'documents_searched': len(documents),
                'sources_used': len(retrieved_docs),
                'reranked': bool(self.reranker and len(retrieved_docs) > 1),
                'processing_time': round(processing_time, 2)
            }
            
        except Exception as e:
            logger.error(f"Error querying {session_id}:{tab_id}: {e}")
            return {
                'answer': f"I encountered an error while processing your question: {str(e)}",
                'sources': [],
                'confidence': 0,
                'session_id': session_id,
                'tab_id': tab_id,
                'error': str(e)
            }
    
    def get_chat_history(
        self, 
        session_id: str, 
        tab_id: str, 
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Get chat history for a session/tab.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            limit: Maximum number of messages
            
        Returns:
            List of chat messages
        """
        try:
            messages = self.session_manager.get_chat_history(session_id, tab_id, limit)
            return [
                {
                    'message_id': msg.message_id,
                    'role': msg.role,
                    'content': msg.content,
                    'timestamp': msg.timestamp,
                    'metadata': msg.metadata
                }
                for msg in messages
            ]
        except Exception as e:
            logger.error(f"Error getting chat history {session_id}:{tab_id}: {e}")
            return []
    
    def edit_message(
        self, 
        session_id: str, 
        tab_id: str, 
        message_id: str, 
        new_content: str
    ) -> bool:
        """Edit a chat message.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            message_id: Message identifier
            new_content: New message content
            
        Returns:
            True if edited successfully
        """
        return self.session_manager.edit_chat_message(
            session_id, tab_id, message_id, new_content
        )
    
    def clear_tab(self, session_id: str, tab_id: str) -> bool:
        """Clear all data for a session/tab.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            
        Returns:
            True if cleared successfully
        """
        return self.session_manager.clear_session_tab(session_id, tab_id)
    
    def get_session_stats(self, session_id: str) -> Dict[str, Any]:
        """Get session statistics.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Dictionary with session stats
        """
        return self.session_manager.get_session_stats(session_id)
    
    def health_check(self) -> Dict[str, Any]:
        """Check system health.
        
        Returns:
            Dictionary with health status
        """
        redis_health = self.session_manager.health_check()
        
        # Test LLM connection
        llm_healthy = True
        try:
            test_response = self.llm.generate(
                query="test",
                context_docs=[],
                system_prompt="Respond with 'OK'"
            )
            llm_healthy = 'ok' in test_response.lower()
        except Exception as e:
            llm_healthy = False
            logger.warning(f"LLM health check failed: {e}")
        
        return {
            'redis': redis_health,
            'llm': {'status': 'healthy' if llm_healthy else 'unhealthy'},
            'reranking': {'enabled': bool(self.reranker)},
            'semantic_chunking': {'enabled': bool(self.semantic_chunker)}
        }
    
    def _search_similar_docs(
        self, 
        query: str, 
        documents: List[Document], 
        embeddings: List[List[float]], 
        top_k: int
    ) -> List[Document]:
        """Search for similar documents using embeddings."""
        try:
            if not embeddings:
                return documents[:top_k]
            
            # Generate query embedding
            query_embedding = self.document_processor.embedding_model.encode([query])[0]
            
            # Calculate similarities
            similarities = []
            for i, doc_embedding in enumerate(embeddings):
                similarity = self._cosine_similarity(query_embedding, doc_embedding)
                similarities.append((similarity, i))
            
            # Sort by similarity and return top_k
            similarities.sort(reverse=True)
            
            result_docs = []
            for similarity, idx in similarities[:top_k]:
                doc = documents[idx]
                doc.metadata['score'] = similarity
                result_docs.append(doc)
            
            return result_docs
            
        except Exception as e:
            logger.error(f"Error in similarity search: {e}")
            return documents[:top_k]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        try:
            import numpy as np
            v1 = np.array(vec1)
            v2 = np.array(vec2)
            return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        except Exception:
            return 0.0
    
    def _format_chat_history(self, messages: List[ChatMessage]) -> str:
        """Format chat history for context."""
        if not messages:
            return ""
        
        formatted = "Recent conversation:\n"
        for msg in messages[-5:]:  # Last 5 messages
            formatted += f"{msg.role.capitalize()}: {msg.content}\n"
        
        return formatted
    
    def _generate_response(
        self, 
        question: str, 
        context_docs: List[Document], 
        chat_context: str
    ) -> str:
        """Generate response using LLM."""
        try:
            system_prompt = """You are a helpful assistant that answers questions based on the provided documents and conversation context.
            
If the documents don't contain enough information to answer the question, say so clearly.
Be concise and accurate in your responses."""
            
            if chat_context:
                system_prompt += f"\n\nConversation context:\n{chat_context}"
            
            response = self.llm.generate(
                query=question,
                context_docs=context_docs,
                system_prompt=system_prompt
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"I encountered an error while generating a response: {str(e)}"
    
    def _calculate_confidence(self, documents: List[Document]) -> int:
        """Calculate confidence score based on document scores."""
        if not documents:
            return 0
        
        scores = [doc.metadata.get('score', 0) for doc in documents]
        if not scores:
            return 50
        
        max_score = max(scores)
        return min(100, int(max_score * 100)) 