"""Enhanced session-aware RAG pipeline with all fixes and improvements."""
import logging
import time
import uuid
import hashlib
from typing import List, Dict, Any, Optional, Union, Tuple

# Import Document class properly
try:
    from langchain.schema import Document # type: ignore
except ImportError:
    from langchain_core.documents import Document # type: ignore

from .session_manager import SessionManager, RedisSessionManager
from .smart_milvus_manager import SmartMilvusManager
from .openai_llm import OpenAIChat
from .reranker import DocumentReranker, HybridReranker
from .hybrid_retriever import HybridRetriever
from .prompt_templates import build_prompt, get_domain_info
from .response_enhancer import enhance_response_with_metadata
from .context_manager import ContextManager
from .connection_manager import initialize_connections, connection_manager
from .hybrid_prompting import HybridPromptingSystem, QuestionComplexity
from ..utils.enhanced_document_loader import EnhancedDocumentLoader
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
            self.document_loader = EnhancedDocumentLoader()
            self.text_splitter = DocumentSplitter()
            
            # Initialize LLM
            self.llm = OpenAIChat(
                model_name=llm_model,
                temperature=temperature
            )
            logger.info(f"Initialized OpenAI chat with model: {llm_model}")
            
            # Initialize reranker if enabled (configurable model)
            self.reranker = None
            if enable_reranking:
                try:
                    self.reranker = HybridReranker(
                        cross_encoder_model=settings.reranker_model,
                        enabled=True
                    )
                    logger.info("Successfully initialized BAAI reranker")
                except Exception as e:
                    logger.warning(f"Failed to initialize BAAI reranker: {e}")
            
            # Initialize smart Milvus manager
            self.milvus_manager = SmartMilvusManager(
                embedding_model_name="all-MiniLM-L6-v2",
                max_collections=10  # Keep max 10 active collections
            )
            
            # Initialize context manager
            self.context_manager = ContextManager()
            logger.info("✅ Enhanced context manager initialized")
            
            # Initialize hybrid prompting system
            self.hybrid_prompting = HybridPromptingSystem(domain=default_domain)
            logger.info("✅ Hybrid prompting system initialized")
            
            # Note: Markdown conversion is now handled by EnhancedDocumentLoader
            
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
        """Add documents to a session/tab with Markdown conversion and hybrid retriever integration.
        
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
            
            # STEP 1: Documents are already converted to Markdown by EnhancedDocumentLoader
            logger.info(f"Processing {len(documents)} documents (already in Markdown format)")
            
            # STEP 2: Process documents with text splitting
            processed_docs = self.text_splitter.split_documents(documents)
            
            # STEP 3: Generate embeddings for the processed documents using batch processing
            embeddings = []
            # Generate embeddings using the smart Milvus manager
            logger.info(f"🔄 Generating embeddings for {len(processed_docs)} documents")
            texts = [doc.page_content for doc in processed_docs]
            embeddings = self.milvus_manager.embedding_model.encode(texts, show_progress_bar=True)
            embeddings = [emb.tolist() for emb in embeddings]  # Convert to list format
            logger.info(f"✅ Generated {len(embeddings)} embeddings using batch processing")
            
            # STEP 3: Add embedding data to document metadata
            for doc, embedding in zip(processed_docs, embeddings):
                doc.metadata['embedding'] = embedding
                doc.metadata['session_id'] = session_id
                doc.metadata['tab_id'] = tab_id
                doc.metadata['processed_at'] = time.time()
                # Note: converted_to_markdown already set by EnhancedDocumentLoader
            
            # STEP 4: Store documents in Redis
            success = self.session_manager.store_documents(session_id, tab_id, processed_docs)
            
            processing_time = time.time() - start_time
            
            result = {
                'success': success,
                'original_documents': len(documents),
                'processed_chunks': len(processed_docs),
                'processing_time': round(processing_time, 2),
                'processing_method': 'loader_markdown_conversion + text_splitting'
            }
            
            # Build hybrid retriever if enabled (non-critical for success)
            if self.enable_hybrid_retrieval and rebuild_hybrid_retriever and success:
                try:
                    self._build_hybrid_retriever(session_id, tab_id)
                    result['hybrid_retriever'] = 'built'
                    logger.info(f"Built hybrid retriever for {session_id}:{tab_id}")
                except Exception as e:
                    logger.warning(f"Hybrid retriever build failed (non-critical): {e}")
                    result['hybrid_retriever'] = 'failed_but_documents_stored'
                    # Don't change success to False - documents are still stored and usable
            
            if success:
                logger.info(f"Successfully processed {len(documents)} documents → {len(processed_docs)} chunks for {session_id}:{tab_id}")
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
        """Build separate Milvus (cosine) + BM25 retrieval system."""
        # Get documents from session manager
        documents = self.session_manager.get_documents(session_id, tab_id, use_cache=False)
        
        if not documents:
            logger.warning(f"No documents found for {session_id}:{tab_id}")
            return
        
        # Store documents in session-specific Milvus collection
        success = self.milvus_manager.store_documents(
            documents=documents,
            session_id=session_id,
            tab_id=tab_id
        )
        
        if success:
            logger.info(f"✅ Stored {len(documents)} documents in session collection")
        else:
            logger.error(f"❌ Failed to store documents in session collection")
        
        # Build BM25 index for sparse retrieval
        bm25_retriever = self._build_bm25_index(documents, session_id, tab_id)
        
        # Create retrieval system with BM25 index
        retrieval_system = {
            'bm25_retriever': bm25_retriever,
            'document_count': len(documents)
        }
        
        # Cache the retrieval system
        retriever_key = f"{session_id}:{tab_id}"
        self.hybrid_retrievers[retriever_key] = retrieval_system
        
        logger.info(f"Built Milvus + BM25 retrieval system with {len(documents)} documents for {retriever_key}")
    

    
    def _build_bm25_index(self, documents: List[Document], session_id: str, tab_id: str):
        """Build BM25 index for sparse keyword search with enhanced tokenization."""
        try:
            from rank_bm25 import BM25Okapi # type: ignore
            import re
            
            # Configurable tokenization
            def enhanced_tokenize(text: str) -> List[str]:
                """Smart tokenization that lets LLM handle context understanding."""
                # Convert to lowercase 
                text = text.lower()
                
                # Extract alphanumeric tokens (including numbers)
                tokens = re.findall(r'\b\w+\b', text)
                
                # Add stemmed forms for better matching (configurable stemming)
                enhanced_tokens = []
                for token in tokens:
                    enhanced_tokens.append(token)
                    # Basic stemming - can be made configurable via settings
                    if len(token) > 4:
                        if token.endswith('ing'):
                            enhanced_tokens.append(token[:-3])
                        elif token.endswith('ed'):
                            enhanced_tokens.append(token[:-2])
                        elif token.endswith('s') and not token.endswith('ss'):
                            enhanced_tokens.append(token[:-1])
                
                return enhanced_tokens
            
            # Tokenize documents with enhanced method
            tokenized_docs = []
            all_tokens = set()
            
            for doc in documents:
                tokens = enhanced_tokenize(doc.page_content)
                tokenized_docs.append(tokens)
                all_tokens.update(tokens)
            
            # Handle edge case where no valid tokens found
            if not tokenized_docs or all(len(doc_tokens) == 0 for doc_tokens in tokenized_docs):
                logger.warning("No valid tokens found in documents, using fallback tokenization")
                tokenized_docs = [["document", "content"] for _ in documents]
            
            # Create BM25 index
            bm25 = BM25Okapi(tokenized_docs)
            
            # Store documents reference for retrieval
            bm25_data = {
                'index': bm25,
                'documents': documents,
                'tokenized_docs': tokenized_docs,
                'vocabulary': list(all_tokens)
            }
            
            logger.info(f"Built BM25 index with {len(documents)} documents, {len(all_tokens)} unique tokens for {session_id}:{tab_id}")
            return bm25_data
            
        except ImportError:
            logger.warning("rank-bm25 not available, skipping BM25 indexing")
            return None
        except Exception as e:
            logger.error(f"Error building BM25 index: {e}")
            return None
    
    def _retrieve_documents(
        self, 
        session_id: str, 
        tab_id: str, 
        query: str, 
        top_k: int, 
        rerank_top_k: int
    ) -> List[Document]:
        """Retrieve documents using separate Milvus + BM25 indexes."""
        retriever_key = f"{session_id}:{tab_id}"
        
        # Debug session/tab existence
        logger.info(f"🔍 Retrieving documents for session={session_id}, tab={tab_id}")
        
        # Expand query for better matching of specific references
        expanded_query = self._expand_query_for_references(query)
        if expanded_query != query:
            logger.info(f"🔍 Expanded query: '{query}' -> '{expanded_query}'")
        
        # Check if session exists and has documents
        try:
            session_docs = self.session_manager.get_documents(session_id, tab_id, use_cache=False)
            logger.info(f"📚 Found {len(session_docs) if session_docs else 0} documents in session storage")
        except Exception as e:
            logger.error(f"❌ Error checking session documents: {e}")
            session_docs = []
        
        # If no session documents, return empty
        if not session_docs:
            logger.warning(f"⚠️ No documents found in session storage for {session_id}:{tab_id}")
            return []
        
        # Check if we have the retrieval system built
        if retriever_key not in self.hybrid_retrievers:
            logger.warning(f"No retrieval system found for {retriever_key}, rebuilding...")
            self._build_hybrid_retriever(session_id, tab_id)
            
        retrieval_system = self.hybrid_retrievers.get(retriever_key)
        if not retrieval_system:
            logger.error(f"Failed to build retrieval system for {retriever_key}")
            return session_docs[:top_k]  # Fallback
        
        # Retrieve from both Milvus (cosine) and BM25 (sparse)
        milvus_docs = self._retrieve_from_milvus(
            session_id,
            tab_id,
            expanded_query, 
            top_k
        )
        
        bm25_docs = self._retrieve_from_bm25(
            retrieval_system['bm25_retriever'], 
            expanded_query, 
            top_k
        )
        
        # Combine and deduplicate results
        combined_docs = self._combine_retrieval_results(milvus_docs, bm25_docs, top_k)
        
        logger.info(f"📄 Retrieved {len(combined_docs)} documents from Milvus + BM25")
        return combined_docs

    def _expand_query_for_references(self, query: str) -> str:
        """Expand queries with generic semantic terms for better retrieval."""
        query_lower = query.lower().strip()
        
        # Generic patterns for ordinal/numerical references
        import re
        
        # Handle numbered items generically
        if re.search(r'\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\b', query_lower):
            return f"{query} ordinal sequence numbered list items"
        
        # Handle step/tier/level references generically  
        if re.search(r'\b(step|tier|level|stage|phase)\s*\d*\b', query_lower):
            return f"{query} sequential process hierarchy levels stages"
        
        # Handle list/enumeration references
        if re.search(r'\b(list|items|points|elements|components)\b', query_lower):
            return f"{query} enumerated list items bullet points"
        
        # Handle process/procedure references
        if re.search(r'\b(process|procedure|method|approach|workflow)\b', query_lower):
            return f"{query} methodology step-by-step process workflow"
        
        return query
    
    def _retrieve_from_milvus(self, session_id: str, tab_id: str, query: str, top_k: int) -> List[Document]:
        """Retrieve documents from Milvus using cosine similarity."""
        try:
            results = self.milvus_manager.search_documents(
                query_text=query,
                session_id=session_id,
                tab_id=tab_id,
                top_k=top_k
            )
            
            logger.info(f"Milvus retrieved {len(results)} documents from session collection")
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving from Milvus: {e}")
            return []
    
    def _retrieve_from_bm25(self, bm25_data, query: str, top_k: int) -> List[Document]:
        """Retrieve documents from BM25 index using enhanced keyword matching."""
        try:
            if not bm25_data or 'index' not in bm25_data:
                logger.warning("BM25 data not available")
                return []
            
            import re
            
            # Query tokenization (matches document indexing)
            def enhanced_tokenize_query(text: str) -> List[str]:
                """Tokenize queries using same method as document indexing."""
                text = text.lower()
                
                # NOTE: No hardcoded spell corrections - let LLM handle context understanding
                tokens = re.findall(r'\b\w+\b', text)
                
                # Add stemmed forms for better matching
                enhanced_tokens = []
                for token in tokens:
                    enhanced_tokens.append(token)
                    if len(token) > 4:
                        if token.endswith('ing'):
                            enhanced_tokens.append(token[:-3])
                        elif token.endswith('ed'):
                            enhanced_tokens.append(token[:-2])
                        elif token.endswith('s') and not token.endswith('ss'):
                            enhanced_tokens.append(token[:-1])
                
                return enhanced_tokens
            
            # Tokenize query using enhanced method
            query_tokens = enhanced_tokenize_query(query)
            logger.info(f"BM25 query tokens: {query_tokens}")
            
            if not query_tokens:
                logger.warning("No valid tokens found in query")
                return []
            
            # Get BM25 scores
            bm25_scores = bm25_data['index'].get_scores(query_tokens)
            logger.info(f"BM25 scores: {bm25_scores[:10]}")  # Show first 10 scores
            
            # Get top documents
            documents = bm25_data['documents']
            scored_docs = list(zip(documents, bm25_scores))
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            # BM25 scores can be negative, so use a more permissive threshold
            # Take top documents even if scores are low/negative
            threshold = -1.0  # More permissive threshold
            candidate_docs = [doc for doc, score in scored_docs if score > threshold]
            
            # If no docs meet threshold, take top few regardless of score
            if not candidate_docs:
                logger.warning("No documents met BM25 threshold, taking top documents")
                candidate_docs = [doc for doc, score in scored_docs[:top_k]]
            
            result_docs = candidate_docs[:top_k]
            
            # Add BM25 scores to metadata
            for i, (doc, score) in enumerate(scored_docs[:len(result_docs)]):
                if hasattr(result_docs[i], 'metadata'):
                    result_docs[i].metadata['bm25_score'] = float(score)
            
            logger.info(f"BM25 retrieved {len(result_docs)} documents (threshold: {threshold})")
            return result_docs
            
        except Exception as e:
            logger.error(f"Error retrieving from BM25: {e}")
            return []
    
    def _combine_retrieval_results(self, milvus_docs: List[Document], bm25_docs: List[Document], top_k: int) -> List[Document]:
        """Combine and deduplicate results from Milvus and BM25."""
        try:
            # Use a set to track unique documents by content hash
            seen_hashes = set()
            combined_docs = []
            
            # Combine with preference for Milvus (cosine similarity) results
            for doc in milvus_docs:
                doc_hash = hash(doc.page_content)
                if doc_hash not in seen_hashes:
                    seen_hashes.add(doc_hash)
                    combined_docs.append(doc)
            
            # Add BM25 results that weren't already found
            for doc in bm25_docs:
                doc_hash = hash(doc.page_content)
                if doc_hash not in seen_hashes:
                    seen_hashes.add(doc_hash)
                    combined_docs.append(doc)
            
            # Limit to top_k results
            result_docs = combined_docs[:top_k]
            
            logger.info(f"Combined {len(milvus_docs)} Milvus + {len(bm25_docs)} BM25 → {len(result_docs)} unique documents")
            return result_docs
            
        except Exception as e:
            logger.error(f"Error combining retrieval results: {e}")
            # Fallback to just Milvus results
            return milvus_docs[:top_k] if milvus_docs else bm25_docs[:top_k]
    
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
            query_embedding = self.milvus_manager.embedding_model.encode([query])[0]
            recent_embeddings = [
                self.milvus_manager.embedding_model.encode([q])[0]
                for q in recent_queries
            ]
            
            # Calculate similarities
            import numpy as np # type: ignore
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
        """Build enhanced context using hybrid prompting system."""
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
        
        # Use hybrid prompting system to generate appropriate prompt
        system_prompt, complexity = self.hybrid_prompting.generate_prompt(
                    query=query,
            context=context,
            chat_history=chat_history,
            domain_context=self.default_domain
        ), self.hybrid_prompting.detect_question_complexity(query)
        
        logger.info(f"Generated {complexity.value} prompt for query: '{query[:50]}...'")
        
        return {
            'system_prompt': system_prompt,
            'context': context,
            'history': chat_history,
            'complexity': complexity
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
                intro = "The document includes the following levels:\n\n"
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
                    f"{previous_answer}"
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
            
            # Enhanced formatting based on complexity (single formatting pass)
            complexity = context.get('complexity', QuestionComplexity.SIMPLE)
            formatted_response = self.hybrid_prompting.enhance_response_formatting(
                raw_response, 
                complexity
            )
            
            # Note: Removed double formatting to prevent over-processing
            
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