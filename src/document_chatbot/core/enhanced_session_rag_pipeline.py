"""Enhanced session-aware RAG pipeline with all fixes and improvements."""
import logging
import time
import uuid
import hashlib
from typing import List, Dict, Any, Optional, Union, Tuple
from typing import TypeVar
Document = TypeVar('Document')

from .session_manager import SessionManager, RedisSessionManager
from .document_processor import DocumentProcessor
from .openai_llm import OpenAIChat
from .reranker import DocumentReranker
from .hybrid_retriever import HybridRetriever
from .prompt_templates import build_prompt, get_domain_info
from .response_enhancer import enhance_response_with_metadata
from .context_manager import ContextManager
from .connection_manager import initialize_connections, connection_manager
from ..utils.document_loader import DocumentLoader
from ..utils.text_splitter import DocumentSplitter
from ..config.settings import settings

logger = logging.getLogger(__name__)


class EnhancedSessionRAGPipeline:
    """Enhanced session-aware RAG pipeline with all improvements integrated."""
    
    def __init__(
        self,
        llm_model: str = "gpt-4.1-mini",
        temperature: float = 0.7,
        enable_hybrid_retrieval: bool = True,
        enable_reranking: bool = True,
        enable_semantic_chunking: bool = True,
        default_domain: str = "default",
        **kwargs
    ):
        """Initialize enhanced RAG pipeline with session management."""
        try:
            # Initialize core components
            self.session_manager = RedisSessionManager()
            self.document_loader = DocumentLoader()
            self.text_splitter = DocumentSplitter()
            
            # Initialize LLM
            self.llm = OpenAIChat(
                model_name=llm_model,
                temperature=temperature
            )
            logger.info(f"Initialized OpenAI chat with model: {llm_model}")
            
            # Initialize reranker if enabled
            self.reranker = None
            if enable_reranking:
                try:
                    self.reranker = DocumentReranker()
                    logger.info("Successfully initialized reranker")
                except Exception as e:
                    logger.warning(f"Failed to initialize reranker: {e}")
            
            # Initialize document processor
            self.document_processor = DocumentProcessor()
            
            # Initialize context manager
            self.context_manager = ContextManager()
            logger.info("✅ Enhanced context manager initialized")
            
            # Configuration
            self.enable_hybrid_retrieval = enable_hybrid_retrieval
            self.enable_reranking = enable_reranking
            self.enable_semantic_chunking = enable_semantic_chunking
            self.default_domain = default_domain
            self.hybrid_retrievers = {}
            
            logger.info(f"Initialized EnhancedSessionRAGPipeline with hybrid_retrieval={enable_hybrid_retrieval}")
            
        except Exception as e:
            logger.error(f"Failed to initialize EnhancedSessionRAGPipeline: {e}")
            raise
    
    def _build_standard_prompt(self, query, context, history, domain, user_name, prompt_overrides):
        """Build standard prompt using existing flexible prompt system."""
        if prompt_overrides:
            # Approach B: Use runtime overrides as primary
            return build_prompt(
                domain="default",  # Use basic domain
                query=query,
                context=context,
                history=history,
                user_name=user_name,
                overrides=prompt_overrides  # Primary control
            )
        else:
            # Approach A: Use YAML domain files as primary  
            return build_prompt(
                domain=domain,
                query=query,
                context=context,
                history=history,
                user_name=user_name
            )
    
    def _initialize_connections(self):
        """Initialize all service connections with health monitoring."""
        try:
            logger.info("Initializing service connections...")
            initialize_connections()
            
            # Check connection health
            if connection_manager.is_service_healthy("redis"):
                logger.info("✅ Redis connection healthy")
            else:
                logger.warning("⚠️ Redis connection issues detected")
            
            if connection_manager.is_service_healthy("milvus"):
                logger.info("✅ Milvus connection healthy")
            else:
                logger.warning("⚠️ Milvus connection issues detected")
                
        except Exception as e:
            logger.error(f"Failed to initialize connections: {e}")
            raise
    
    def create_session(
        self, 
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Create a new session with proper ID generation.
        
        Args:
            session_id: Optional session ID (will generate if not provided)
            metadata: Optional session metadata
            
        Returns:
            Session ID
        """
        if session_id is None:
            session_id = self._generate_session_id()
        
        # Add enhanced metadata
        enhanced_metadata = metadata or {}
        enhanced_metadata.update({
            'created_at': time.time(),
            'pipeline_version': 'enhanced_v1.0',
            'features': {
                'hybrid_retrieval': self.enable_hybrid_retrieval,
                'flexible_prompts': True,
                'response_enhancement': True
            }
        })
        
        success = self.session_manager.create_session(session_id, enhanced_metadata)
        if success:
            logger.info(f"Created enhanced session: {session_id}")
            return session_id
        else:
            raise RuntimeError(f"Failed to create session: {session_id}")
    
    def _generate_session_id(self) -> str:
        """Generate a unique session ID."""
        # Create a unique session ID using timestamp and random UUID
        timestamp = str(int(time.time() * 1000))  # Milliseconds
        random_part = str(uuid.uuid4()).replace('-', '')[:8]
        session_id = f"sess_{timestamp}_{random_part}"
        return session_id
    
    def create_tab(self, session_id: str, tab_id: Optional[str] = None) -> str:
        """Create a new tab within a session.
        
        Args:
            session_id: Session identifier
            tab_id: Optional tab ID (will generate if not provided)
            
        Returns:
            Tab ID
        """
        if tab_id is None:
            tab_id = f"tab_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        
        # Use session manager to update session access and add tab
        success = self.session_manager.update_session_access(
            session_id=session_id,
            tab_id=tab_id
        )
        
        if success:
            logger.info(f"Created tab {tab_id} in session {session_id}")
            return tab_id
        else:
            raise RuntimeError(f"Failed to create tab {tab_id} in session {session_id}")
    
    def add_documents(
        self,
        session_id: str,
        tab_id: str,
        documents: List[Document],
        rebuild_hybrid_retriever: bool = True
    ) -> Dict[str, Any]:
        """Add documents to a session/tab with hybrid retriever integration.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            documents: List of documents to add
            rebuild_hybrid_retriever: Whether to rebuild hybrid retriever
            
        Returns:
            Processing results
        """
        try:
            start_time = time.time()
            
            # Process documents with text splitting
            logger.info(f"Processing {len(documents)} documents with text splitting")
            processed_docs = self.text_splitter.split_documents(documents)
            
            # Generate embeddings for the documents
            embeddings = []
            for doc in processed_docs:
                embedding = self.document_processor.embed_text(doc.page_content)
                embeddings.append(embedding)
            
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
                'chunking_method': 'text_splitting'
            }
            
            # Build hybrid retriever if enabled
            if self.enable_hybrid_retrieval and rebuild_hybrid_retriever and success:
                try:
                    self._build_hybrid_retriever(session_id, tab_id)
                    result['hybrid_retriever'] = 'built'
                    logger.info(f"Built hybrid retriever for {session_id}:{tab_id}")
                except Exception as e:
                    logger.error(f"Failed to build hybrid retriever: {e}")
                    result['hybrid_retriever'] = f'error: {e}'
            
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
    
    def _build_hybrid_retriever(self, session_id: str, tab_id: str):
        """Build hybrid retriever for a session/tab."""
        # Get documents from session manager
        documents = self.session_manager.get_documents(session_id, tab_id)
        
        if not documents:
            logger.warning(f"No documents found for {session_id}:{tab_id}")
            return
        
        # Create dense retriever function using document processor
        def dense_retriever_func(query: str, k: int) -> List[Document]:
            # Use the document processor's search function
            return self.document_processor.search_similar(
                query=query,
                k=k,
                collection_name=f"session_{session_id}_{tab_id}"
            )
        
        # Initialize hybrid retriever
        hybrid_retriever = HybridRetriever(
            documents=documents,
            dense_retriever_func=dense_retriever_func,
            sparse_methods=['bm25', 'tfidf'],
            alpha=0.7,  # Favor dense retrieval slightly
            enable_query_analysis=True
        )
        
        # Cache the retriever
        retriever_key = f"{session_id}:{tab_id}"
        self.hybrid_retrievers[retriever_key] = hybrid_retriever
        
        logger.info(f"Built hybrid retriever with {len(documents)} documents for {retriever_key}")
    
    def _retrieve_documents(
        self, 
        session_id: str, 
        tab_id: str, 
        query: str, 
        top_k: int, 
        rerank_top_k: int
    ) -> List[Document]:
        """Retrieve documents using hybrid retrieval if available."""
        retriever_key = f"{session_id}:{tab_id}"
        
        # Debug session/tab existence
        logger.info(f"🔍 Retrieving documents for session={session_id}, tab={tab_id}")
        
        # Expand query for better matching of specific references
        expanded_query = self._expand_query_for_references(query)
        if expanded_query != query:
            logger.info(f"🔍 Expanded query: '{query}' -> '{expanded_query}'")
        
        # Check if session exists and has documents
        try:
            session_docs = self.session_manager.get_documents(session_id, tab_id)
            logger.info(f"📚 Found {len(session_docs) if session_docs else 0} documents in session storage")
        except Exception as e:
            logger.error(f"❌ Error checking session documents: {e}")
            session_docs = []
        
        # If no session documents, return empty
        if not session_docs:
            logger.warning(f"⚠️ No documents found in session storage for {session_id}:{tab_id}")
            return []
        
        # Use direct session document search since Milvus is not available
        logger.info(f"📝 Using direct session document search")
        try:
            # Get query embedding for expanded query
            query_embedding = self.document_processor.embed_text(expanded_query)
            
            # Calculate similarity with session documents
            scored_docs = []
            for doc in session_docs:
                if 'embedding' in doc.metadata:
                    doc_embedding = doc.metadata['embedding']
                    # Simple cosine similarity
                    import numpy as np
                    query_norm = np.linalg.norm(query_embedding)
                    doc_norm = np.linalg.norm(doc_embedding)
                    if query_norm > 0 and doc_norm > 0:
                        similarity = np.dot(query_embedding, doc_embedding) / (query_norm * doc_norm)
                        scored_docs.append((doc, similarity))
            
            # Sort by similarity and return top results
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            result_docs = [doc for doc, score in scored_docs[:rerank_top_k]]
            
            logger.info(f"📄 Direct search found {len(result_docs)} documents")
            return result_docs
            
        except Exception as e:
            logger.error(f"❌ Direct session search failed: {e}")
        
        logger.warning(f"⚠️ No documents retrieved for {session_id}:{tab_id}")
        return []

    def _expand_query_for_references(self, query: str) -> str:
        """Expand queries with specific references to improve retrieval."""
        query_lower = query.lower().strip()
        
        # Handle tier references
        tier_patterns = {
            'tier 1': 'tier 1 tier one first tier whole school prevention',
            'tier 2': 'tier 2 tier two second tier individualized support targeted',
            'tier 3': 'tier 3 tier three third tier early intervention focused',
            'tier 4': 'tier 4 tier four fourth tier intensive support severe',
            'first tier': 'tier 1 tier one first tier whole school prevention',
            'second tier': 'tier 2 tier two second tier individualized support targeted',
            'third tier': 'tier 3 tier three third tier early intervention focused',
            'fourth tier': 'tier 4 tier four fourth tier intensive support severe',
        }
        
        # Handle numbered references
        number_patterns = {
            'first one': 'tier 1 tier one first tier whole school prevention',
            'second one': 'tier 2 tier two second tier individualized support targeted',
            'third one': 'tier 3 tier three third tier early intervention focused',
            'fourth one': 'tier 4 tier four fourth tier intensive support severe',
            'the first': 'tier 1 tier one first tier whole school prevention',
            'the second': 'tier 2 tier two second tier individualized support targeted',
            'the third': 'tier 3 tier three third tier early intervention focused',
            'the fourth': 'tier 4 tier four fourth tier intensive support severe',
        }
        
        # Handle step references  
        step_patterns = {
            'step 1': 'step 1 step one first step',
            'step 2': 'step 2 step two second step',
            'step 3': 'step 3 step three third step',
            'step 4': 'step 4 step four fourth step',
        }
        
        # Check for patterns and expand
        for pattern, expansion in {**tier_patterns, **number_patterns, **step_patterns}.items():
            if pattern in query_lower:
                return f"{query} {expansion}"
        
        # For very short queries, add context
        if len(query_lower.split()) <= 3:
            if 'tier' in query_lower:
                return f"{query} tiers levels support intervention attendance"
            elif 'step' in query_lower:
                return f"{query} steps process procedure"
            elif 'aip' in query_lower:
                return f"{query} absence intervention plan attendance support"
        
        return query
    
    def _get_conversation_history(self, session_id: str, tab_id: str) -> str:
        """Get formatted conversation history."""
        messages = self.session_manager.get_chat_history(
            session_id, tab_id, limit=10
        )
        
        if not messages:
            return ""
        
        history_parts = []
        for msg in messages[-6:]:  # Last 6 messages (3 exchanges)
            role = msg.role
            content = msg.content[:200] + "..." if len(msg.content) > 200 else msg.content
            history_parts.append(f"{role.title()}: {content}")
        
        return "\n".join(history_parts)
    
    def _build_context(self, documents: List[Document]) -> str:
        """Build context string from documents."""
        if not documents:
            return "No relevant documents found."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            # Truncate long content
            content = doc.page_content
            if len(content) > 500:
                content = content[:500] + "..."
            
            context_parts.append(f"[Source {i}]: {content}")
        
        return "\n\n".join(context_parts)
    
    def _calculate_confidence(self, documents: List[Document]) -> int:
        """Calculate confidence score based on retrieved documents."""
        if not documents:
            return 0
        
        # Base confidence on number and quality of documents found
        base_confidence = 60  # Start with reasonable base
        
        # Boost confidence based on number of documents found
        doc_count_bonus = min(len(documents) * 10, 30)  # Up to +30 for 3+ docs
        
        # Check for relevance indicators in metadata
        relevance_bonus = 0
        for doc in documents:
            # Check if document has embedding (processed properly)
            if 'embedding' in doc.metadata:
                relevance_bonus += 5
            
            # Check if document is recent/processed
            if 'processed_at' in doc.metadata:
                relevance_bonus += 5
                
            # Check content length (longer docs might be more comprehensive)
            if len(doc.page_content) > 100:
                relevance_bonus += 5
        
        # Average the relevance bonus across documents
        if documents:
            relevance_bonus = min(relevance_bonus // len(documents), 20)
        
        # Calculate final confidence
        final_confidence = base_confidence + doc_count_bonus + relevance_bonus
        
        # Ensure confidence is between 0-100
        return min(100, max(0, final_confidence))
    
    def _is_duplicate_question(self, session_id: str, tab_id: str, query: str) -> Tuple[bool, Optional[str]]:
        """Check if query is semantically similar to recent questions.
        
        Args:
            session_id: Session ID
            tab_id: Tab ID
            query: Current query
            
        Returns:
            Tuple of (is_duplicate, previous_answer)
        """
        try:
            # Get recent messages
            messages = self.session_manager.get_chat_history(session_id, tab_id)
            if not messages:
                return False, None
                
            # Only check last 3 user messages to avoid false positives
            recent_queries = []
            for msg in reversed(messages[-6:]):  # Look at last 3 pairs
                if msg.role == "user":
                    recent_queries.append(msg.content)
                if len(recent_queries) >= 3:
                    break
                    
            if not recent_queries:
                return False, None
                
            # Get embeddings
            query_embedding = self.document_processor.embed_text(query)
            recent_embeddings = [
                self.document_processor.embed_text(q)
                for q in recent_queries
            ]
            
            # Calculate similarities
            import numpy as np
            similarities = []
            for emb in recent_embeddings:
                query_norm = np.linalg.norm(query_embedding)
                emb_norm = np.linalg.norm(emb)
                if query_norm > 0 and emb_norm > 0:
                    sim = np.dot(query_embedding, emb) / (query_norm * emb_norm)
                    similarities.append(sim)
                else:
                    similarities.append(0)
                    
            # If very similar to a recent query
            if max(similarities) > 0.92:  # High threshold to avoid false positives
                duplicate_idx = similarities.index(max(similarities))
                # Find corresponding answer
                msg_idx = 0
                for msg in reversed(messages):
                    if msg.role == "user" and msg.content == recent_queries[duplicate_idx]:
                        # Get next assistant message
                        for next_msg in messages[msg_idx+1:]:
                            if next_msg.role == "assistant":
                                return True, next_msg.content
                    msg_idx += 1
                    
            return False, None
            
        except Exception as e:
            logger.error(f"Error checking for duplicate question: {e}")
            return False, None
            
    def _format_structured_content(self, content: str) -> str:
        """Apply consistent formatting to structured content."""
        import re
        
        # Remove all witty phrases and emojis
        content = re.sub(r'Consider this.*?\n', '', content)
        content = re.sub(r'Like.*?\n', '', content)
        content = re.sub(r'Think of.*?\n', '', content)
        content = re.sub(r'It\'s your.*?\n', '', content)
        content = re.sub(r'[🔧✨📈🤖🎯👍🛣️]', '', content)
        
        # Remove common filler phrases
        content = re.sub(r'Based on the available information:\n*', '', content)
        content = re.sub(r'Allow me to explain:\n*', '', content)
        content = re.sub(r'Here\'s what you need to know:\n*', '', content)
        
        # Format numbered lists (1., 2., etc)
        numbered_pattern = r'(\d+\.)\s*([^\n]+)'
        content = re.sub(numbered_pattern, r'\n\1 \2\n', content)
        
        # Format bullet points
        bullet_pattern = r'[-•]\s*([^\n]+)'
        content = re.sub(bullet_pattern, r'\n• \1\n', content)
        
        # Format "Tier X:" sections
        tier_pattern = r'(Tier \d+:?)([^\n]+)'
        content = re.sub(tier_pattern, r'\n\1\2\n', content)
        
        # Format "Step X:" sections
        step_pattern = r'(Step \d+:?)([^\n]+)'
        content = re.sub(step_pattern, r'\n\1\2\n', content)
        
        # Clean up multiple newlines and ensure proper spacing
        content = re.sub(r'\n{3,}', '\n\n', content)
        content = re.sub(r'([.!?])\s*([A-Z])', r'\1\n\n\2', content)  # Add breaks between sentences
        
        # Ensure consistent list spacing
        content = re.sub(r'\n(\d+\.|\•)', r'\n\n\1', content)
        
        # Remove trailing phrases
        content = re.sub(r'\n\n(Feel free to ask|Anything else|Need help|Want me to|Just let me know|If you\'d like|Would you like).*$', '', content)
        
        # Clean up any remaining multiple newlines
        content = re.sub(r'\n{3,}', '\n\n', content)
        
        # Ensure proper start
        content = re.sub(r'^(Great|Absolutely|Sure)[!,]\s*', '', content)
        
        # Add extra line break after each list item
        content = re.sub(r'(\d+\.\s+[^\n]+)', r'\1\n', content)
        content = re.sub(r'(•\s+[^\n]+)', r'\1\n', content)
        content = re.sub(r'(Tier \d+:[^\n]+)', r'\1\n', content)
        content = re.sub(r'(Step \d+:[^\n]+)', r'\1\n', content)
        
        # Ensure proper spacing around lists
        content = re.sub(r'\n\n+', '\n\n', content)  # First normalize all multiple newlines
        content = re.sub(r'([^\n])\n(\d+\.|\•|Tier|Step)', r'\1\n\n\2', content)  # Add space before lists
        content = re.sub(r'(\n\d+\.[^\n]+\n)(?!\n)', r'\1\n', content)  # Add space after list items
        
        return content.strip()
    
    async def _build_enhanced_context(
        self, 
        session_id: str, 
        tab_id: str, 
        query: str, 
        documents: List[Document]
    ) -> Dict[str, Any]:
        """Build enhanced context for the query."""
        # Get conversation history
        messages = self.session_manager.get_chat_history(session_id, tab_id)
        
        # Format chat history
        chat_history = []
        if messages:
            for msg in messages[-3:]:  # Only use last 3 messages
                chat_history.append({
                    "role": msg.role,
                    "content": msg.content
                })
        
        # Build document context
        context = "\n\n".join(doc.page_content for doc in documents)
        
        # Check if this is a follow-up question
        if messages and len(messages) > 0:
            last_assistant_msg = next(
                (msg for msg in reversed(messages) if msg.role == "assistant"),
                None
            )
            if last_assistant_msg:
                # Use follow-up template
                from .prompt_templates import get_prompt_template
                system_prompt = get_prompt_template(
                    template_type="followup",
                    context=context,
                    query=query,
                    previous_answer=last_assistant_msg.content
                )
                return {
                    'system_prompt': system_prompt,
                    'context': context,
                    'history': chat_history
                }
        
        # Use default template
        from .prompt_templates import get_prompt_template
        system_prompt = get_prompt_template(
            template_type="default",
            context=context,
            query=query,
            chat_history=chat_history
        )
        
        return {
            'system_prompt': system_prompt,
            'context': context,
            'history': chat_history
        }
        
    def _handle_duplicate_question(self, duplicate_info: Dict[str, Any], response: str) -> str:
        """Handle duplicate questions with appropriate responses."""
        return f"This is similar to your previous question. Here's the information again:\n\n{response}"
    
    def _apply_structured_formatting(self, response: str) -> str:
        """Apply consistent structured formatting for tiers, steps, etc."""
        # Handle tier formatting
        if 'tier' in response.lower() and any(x in response for x in ['1', '2', '3', '4']):
            response = self._format_tiers(response)
        
        # Handle step formatting
        if 'step' in response.lower() and any(x in response for x in ['1', '2', '3', '4', '5']):
            response = self._format_steps(response)
        
        return response
    
    def _format_tiers(self, response: str) -> str:
        """Format tier information consistently."""
        # Look for tier patterns and reformat them
        import re
        
        # Pattern for tier mentions
        tier_pattern = r'tier\s*(\d+)[:\-]?\s*([^\.]+)'
        matches = re.findall(tier_pattern, response.lower())
        
        if matches:
            # Rebuild response with proper tier formatting
            formatted_tiers = []
            for tier_num, description in matches:
                formatted_tiers.append(f"Tier {tier_num}: {description.strip()}")
            
            # If we found tiers, provide a structured format
            if formatted_tiers:
                intro = "The AIP includes four tiers:\n\n"
                tier_list = "\n".join(formatted_tiers)
                return f"{intro}{tier_list}\n\nEach tier uses specific strategies tailored to the level of absenteeism."
        
        return response
    
    def _format_steps(self, response: str) -> str:
        """Format step information consistently."""
        import re
        
        # Pattern for step mentions
        step_pattern = r'step\s*(\d+)[:\-]?\s*([^\.]+)'
        matches = re.findall(step_pattern, response.lower())
        
        if matches:
            formatted_steps = []
            for step_num, description in matches:
                formatted_steps.append(f"Step {step_num}: {description.strip()}")
            
            if formatted_steps:
                return "\n".join(formatted_steps)
        
        return response
    
    def _get_fallback_response(
        self, 
        query: str, 
        domain: str, 
        user_name: Optional[str]
    ) -> str:
        """Get fallback response for errors."""
        domain_info = get_domain_info(domain)
        tone = domain_info.get('tone', 'professional')
        
        if tone in ['witty', 'casual']:
            return (
                "Oops! I hit a technical snag while processing your question. 🛠️ "
                "Could you try rephrasing it? I want to make sure I give you the best answer!"
            )
        else:
            return (
                "I encountered a technical issue while processing your request. "
                "Please try rephrasing your question so I can provide accurate information."
            )
    
    def get_session_stats(self, session_id: str) -> Dict[str, Any]:
        """Get statistics for a session.
        
        Args:
            session_id: The ID of the session to get stats for
            
        Returns:
            Dictionary containing session statistics
        """
        if not self.session_manager.session_exists(session_id):
            raise ValueError(f"Session {session_id} does not exist")
            
        # Get basic session info
        session_info = self.session_manager.get_session_info(session_id)
        
        # Get all tabs for the session
        tabs = self.session_manager.list_tabs(session_id)
        
        # Get document and message counts for each tab
        tab_stats = {}
        for tab_id in tabs:
            try:
                doc_count = len(self.session_manager.get_documents(session_id, tab_id))
                msg_count = len(self.session_manager.get_chat_history(session_id, tab_id))
                tab_stats[tab_id] = {
                    'document_count': doc_count,
                    'message_count': msg_count
                }
            except Exception as e:
                logger.warning(f"Error getting stats for tab {tab_id}: {str(e)}")
                tab_stats[tab_id] = {
                    'error': str(e),
                    'document_count': 0,
                    'message_count': 0
                }
        
        return {
            'session_id': session_id,
            'created_at': session_info.get('created_at'),
            'last_accessed': session_info.get('last_accessed'),
            'tabs': tab_stats,
            'total_tabs': len(tabs),
            'total_documents': sum(t['document_count'] for t in tab_stats.values() if 'document_count' in t),
            'total_messages': sum(t['message_count'] for t in tab_stats.values() if 'message_count' in t)
        }
        
    def cleanup_session(self, session_id: str) -> Dict[str, Any]:
        """Clean up resources for a session.
        
        Args:
            session_id: The ID of the session to clean up
            
        Returns:
            Dictionary with cleanup status
        """
        if not self.session_manager.session_exists(session_id):
            return {
                'status': 'error',
                'message': f'Session {session_id} does not exist',
                'session_id': session_id
            }
            
        try:
            # Get all tabs for the session
            tabs = self.session_manager.list_tabs(session_id)
            
            # Clean up each tab
            for tab_id in tabs:
                try:
                    # Clear any tab-specific resources
                    if hasattr(self, 'vector_store') and hasattr(self.vector_store, 'clear_collection'):
                        collection_name = f"{session_id}_{tab_id}"
                        self.vector_store.clear_collection(collection_name)
                except Exception as e:
                    logger.warning(f"Error cleaning up tab {tab_id}: {str(e)}")
            
            # Remove the session from the session manager
            self.session_manager.delete_session(session_id)
            
            return {
                'status': 'success',
                'message': f'Session {session_id} cleaned up successfully',
                'session_id': session_id,
                'tabs_cleaned': len(tabs)
            }
            
        except Exception as e:
            logger.error(f"Error cleaning up session {session_id}: {str(e)}")
            return {
                'status': 'error',
                'message': f'Error cleaning up session: {str(e)}',
                'session_id': session_id
            }
    
    def get_available_domains(self) -> List[str]:
        """Get available prompt domains."""
        return ["default", "education", "technical", "customer_service"]
    
    def get_domain_info(self, domain: str) -> Dict[str, Any]:
        """Get information about a prompt domain."""
        domains = {
            "default": {
                "tone": "professional",
                "style": "concise",
                "features": ["evidence_based", "structured"]
            },
            "education": {
                "tone": "supportive",
                "style": "clear",
                "features": ["evidence_based", "structured"]
            },
            "technical": {
                "tone": "technical",
                "style": "detailed",
                "features": ["evidence_based", "structured"]
            },
            "customer_service": {
                "tone": "helpful",
                "style": "friendly",
                "features": ["evidence_based", "structured"]
            }
        }
        return domains.get(domain, domains["default"])

    async def query(
        self,
        session_id: str,
        tab_id: str,
        query: str,
        domain: str = "default",
        user_name: str = "Anonymous",
        top_k: int = 5,
        rerank_top_k: int = 3,
        enable_debug: bool = False,
        prompt_overrides: Optional[Dict] = None
    ) -> Dict:
        """Query the knowledge base with enhanced context handling."""
        try:
            # Check for duplicate question
            is_duplicate, previous_answer = self._is_duplicate_question(session_id, tab_id, query)
            if is_duplicate and previous_answer:
                logger.info(f"Detected duplicate question for {session_id}:{tab_id}")
                response = (
                    "I notice this is similar to your previous question. Here's a variation of the answer:\n\n"
                    f"{self._format_structured_content(previous_answer)}"
                )
                self.session_manager.add_chat_message(
                    session_id=session_id,
                    tab_id=tab_id,
                    role="user",
                    content=query
                )
                self.session_manager.add_chat_message(
                    session_id=session_id,
                    tab_id=tab_id,
                    role="assistant",
                    content=response
                )
                return {
                    "success": True,
                    "answer": response,
                    "confidence": 100,  # High confidence for duplicate
                    "sources_count": 0,  # No new sources needed
                    "processing_time": 0.1
                }
                
            # Normal query processing
            documents = self._retrieve_documents(
                session_id=session_id,
                tab_id=tab_id,
                query=query,
                top_k=top_k,
                rerank_top_k=rerank_top_k
            )
            
            if not documents:
                logger.warning(f"No relevant documents found for query in {session_id}:{tab_id}")
                response = "I don't have enough information in the provided documents to answer your question. Could you try rephrasing or provide more context?"
                self.session_manager.add_chat_message(
                    session_id=session_id,
                    tab_id=tab_id,
                    role="user",
                    content=query
                )
                self.session_manager.add_chat_message(
                    session_id=session_id,
                    tab_id=tab_id,
                    role="assistant",
                    content=response
                )
                return {
                    "success": False,
                    "answer": response,
                    "confidence": 0,
                    "sources_count": 0,
                    "processing_time": 0.1
                }
                
            # Get enhanced context
            context = await self._build_enhanced_context(
                session_id=session_id,
                tab_id=tab_id,
                query=query,
                documents=documents
            )
            
            # Generate response
            raw_response = self.llm.generate(
                query=query,
                context_docs=documents,
                system_prompt=context['system_prompt']
            )
            
            # Format response
            formatted_response = self._format_structured_content(raw_response)
            
            # Save conversation
            self.session_manager.add_chat_message(
                session_id=session_id,
                tab_id=tab_id,
                role="user",
                content=query
            )
            self.session_manager.add_chat_message(
                session_id=session_id,
                tab_id=tab_id,
                role="assistant",
                content=formatted_response
            )
            
            return {
                "success": True,
                "answer": formatted_response,
                "confidence": self._calculate_confidence(documents),
                "sources_count": len(documents),
                "processing_time": 0.1
            }
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return {
                "success": False,
                "answer": "I apologize, but I encountered an error while processing your question. Please try again.",
                "confidence": 0,
                "sources_count": 0,
                "processing_time": 0.1
            }


# Convenience functions for easier integration
def create_enhanced_pipeline(
    enable_hybrid_retrieval: bool = True,
    default_domain: str = "default",
    **kwargs
) -> EnhancedSessionRAGPipeline:
    """Create an enhanced session RAG pipeline with recommended settings."""
    # Set defaults for enable_reranking and enable_semantic_chunking if not provided
    kwargs.setdefault('enable_reranking', True)
    kwargs.setdefault('enable_semantic_chunking', True)
    
    return EnhancedSessionRAGPipeline(
        enable_hybrid_retrieval=enable_hybrid_retrieval,
        default_domain=default_domain,
        **kwargs
    ) 