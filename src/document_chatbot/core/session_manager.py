"""Redis-based session and tab management for document chatbot."""
import json
import time
import hashlib
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import logging

import redis

# Import Document class properly
try:
    from langchain.schema import Document
except ImportError:
    from langchain_core.documents import Document

from ..config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class ChatMessage:
    """Chat message data structure."""
    message_id: str
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: float
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class SessionInfo:
    """Session information data structure."""
    session_id: str
    created_at: float
    last_accessed: float
    tabs: List[str]
    metadata: Optional[Dict[str, Any]] = None


class SessionManager:
    """Base class for session management."""
    
    def __init__(self):
        """Initialize session manager."""
        pass
        
    async def is_healthy(self) -> bool:
        """Check if session manager is healthy."""
        return True
        
    def create_session(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Create a new session."""
        raise NotImplementedError
        
    def create_tab(self, session_id: str, tab_id: Optional[str] = None) -> Dict[str, Any]:
        """Create a new tab in a session."""
        raise NotImplementedError
        
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session information."""
        raise NotImplementedError
        
    def get_tab(self, session_id: str, tab_id: str) -> Optional[Dict[str, Any]]:
        """Get tab information."""
        raise NotImplementedError
        
    def update_session_access(self, session_id: str) -> None:
        """Update session last access time."""
        raise NotImplementedError
        
    def add_chat_message(self, session_id: str, tab_id: str, role: str, content: str) -> None:
        """Add a chat message to the session."""
        raise NotImplementedError
        
    def get_chat_history(self, session_id: str, tab_id: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get chat history for a session/tab."""
        raise NotImplementedError
        
    def store_documents(self, session_id: str, tab_id: str, documents: List[Dict[str, Any]]) -> None:
        """Store documents for a session/tab."""
        raise NotImplementedError
        
    def get_documents(self, session_id: str, tab_id: str) -> List[Dict[str, Any]]:
        """Get documents for a session/tab."""
        raise NotImplementedError


class RedisSessionManager(SessionManager):
    """Redis-based session management."""
    
    def __init__(self):
        """Initialize Redis connection and configuration."""
        self.redis_client = self._init_redis()
        self.session_timeout = settings.session_timeout
        self.cache_timeout = 300  # 5 minutes for cache
        
        # Key patterns
        self.CHAT_KEY = "chat:{session_id}:{tab_id}"
        self.DOCS_KEY = "docs:{session_id}:{tab_id}"
        self.SESSION_KEY = "session:{session_id}"
        self.CACHE_KEY = "cache:{key_type}:{session_id}:{tab_id}"
        
        logger.info("Initialized Redis session manager")
    
    def _init_redis(self) -> redis.Redis:
        """Initialize Redis connection with error handling and fallback logic."""
        # Try with configured settings first
        try:
            redis_client = redis.Redis(
                host=settings.redis_host,
                port=settings.redis_port,
                db=settings.redis_db,
                password=settings.redis_password if settings.redis_password else None,
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=5,
                retry_on_timeout=True,
                health_check_interval=30
            )
            
            # Test connection
            redis_client.ping()
            logger.info(f"Connected to Redis at {settings.redis_host}:{settings.redis_port}")
            return redis_client
            
        except redis.ConnectionError as e:
            logger.warning(f"Failed to connect to Redis at {settings.redis_host}:{settings.redis_port}: {e}")
            
            # Try fallback to localhost:6380 if not already trying that
            if settings.redis_host != "localhost" or settings.redis_port != 6380:
                logger.info("Trying fallback to localhost:6380...")
                try:
                    redis_client = redis.Redis(
                        host="localhost",
                        port=6380,
                        db=settings.redis_db,
                        password=settings.redis_password if settings.redis_password else None,
                        decode_responses=True,
                        socket_timeout=5,
                        socket_connect_timeout=5,
                        retry_on_timeout=True,
                        health_check_interval=30
                    )
                    
                    # Test connection
                    redis_client.ping()
                    logger.info("Connected to Redis at localhost:6380 (fallback)")
                    return redis_client
                    
                except redis.ConnectionError as fallback_error:
                    logger.error(f"Fallback connection also failed: {fallback_error}")
            
            logger.error(f"All Redis connection attempts failed. Original error: {e}")
            raise
            
        except Exception as e:
            logger.error(f"Redis initialization error: {e}")
            raise
    
    def session_exists(self, session_id: str) -> bool:
        """Check if a session exists.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if session exists
        """
        try:
            session_key = self.SESSION_KEY.format(session_id=session_id)
            return bool(self.redis_client.exists(session_key))
        except Exception as e:
            logger.error(f"Error checking session existence {session_id}: {e}")
            return False

    def tab_exists(self, session_id: str, tab_id: str) -> bool:
        """Check if a tab exists in a session.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            
        Returns:
            True if tab exists
        """
        try:
            session_info = self.get_session_info(session_id)
            return session_info is not None and tab_id in session_info.tabs
        except Exception as e:
            logger.error(f"Error checking tab existence {session_id}:{tab_id}: {e}")
            return False

    def list_tabs(self, session_id: str) -> List[str]:
        """List all tabs in a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            List of tab IDs
        """
        try:
            session_info = self.get_session_info(session_id)
            return session_info.tabs if session_info else []
        except Exception as e:
            logger.error(f"Error listing tabs for session {session_id}: {e}")
            return []

    def get_tab_info(self, session_id: str, tab_id: str) -> Dict[str, Any]:
        """Get information about a specific tab.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            
        Returns:
            Dictionary with tab information
        """
        try:
            chat_key = self.CHAT_KEY.format(session_id=session_id, tab_id=tab_id)
            docs_key = self.DOCS_KEY.format(session_id=session_id, tab_id=tab_id)
            
            message_count = self.redis_client.llen(chat_key)
            docs_exist = self.redis_client.exists(docs_key)
            
            return {
                'tab_id': tab_id,
                'message_count': message_count,
                'has_documents': bool(docs_exist),
                'last_message_time': self._get_last_message_time(session_id, tab_id)
            }
        except Exception as e:
            logger.error(f"Error getting tab info {session_id}:{tab_id}: {e}")
            return {}

    def _get_last_message_time(self, session_id: str, tab_id: str) -> Optional[float]:
        """Get timestamp of last message in a tab."""
        try:
            chat_key = self.CHAT_KEY.format(session_id=session_id, tab_id=tab_id)
            last_message = self.redis_client.lindex(chat_key, 0)
            if last_message:
                message_dict = json.loads(last_message)
                return message_dict.get('timestamp')
            return None
        except Exception:
            return None

    def create_session(self, session_id: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Create a new session.
        
        Args:
            session_id: Unique session identifier
            metadata: Optional session metadata
            
        Returns:
            True if session created successfully
        """
        try:
            current_time = time.time()
            session_info = SessionInfo(
                session_id=session_id,
                created_at=current_time,
                last_accessed=current_time,
                tabs=[],
                metadata=metadata or {}
            )
            
            session_key = self.SESSION_KEY.format(session_id=session_id)
            session_data = json.dumps(asdict(session_info))
            
            # Set session with expiration
            self.redis_client.setex(
                session_key, 
                self.session_timeout, 
                session_data
            )
            
            logger.info(f"Created session: {session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error creating session {session_id}: {e}")
            return False
    
    def get_session_info(self, session_id: str) -> Optional[SessionInfo]:
        """Get session information.
        
        Args:
            session_id: Session identifier
            
        Returns:
            SessionInfo object or None if not found
        """
        try:
            session_key = self.SESSION_KEY.format(session_id=session_id)
            session_data = self.redis_client.get(session_key)
            
            if not session_data:
                return None
            
            session_dict = json.loads(session_data)
            return SessionInfo(**session_dict)
            
        except Exception as e:
            logger.error(f"Error getting session info {session_id}: {e}")
            return None
    
    def update_session_access(self, session_id: str, tab_id: Optional[str] = None) -> bool:
        """Update session last accessed time and add tab if provided.
        
        Args:
            session_id: Session identifier
            tab_id: Optional tab identifier to add
            
        Returns:
            True if updated successfully
        """
        try:
            session_info = self.get_session_info(session_id)
            if not session_info:
                return False
            
            session_info.last_accessed = time.time()
            
            # Add tab if provided and not already in list
            if tab_id and tab_id not in session_info.tabs:
                session_info.tabs.append(tab_id)
            
            # Update in Redis
            session_key = self.SESSION_KEY.format(session_id=session_id)
            session_data = json.dumps(asdict(session_info))
            
            self.redis_client.setex(
                session_key, 
                self.session_timeout, 
                session_data
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Error updating session access {session_id}: {e}")
            return False
    
    def add_chat_message(
        self, 
        session_id: str, 
        tab_id: str, 
        role: str, 
        content: str,
        message_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Add a chat message to session/tab.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            role: Message role ('user' or 'assistant')
            content: Message content
            message_id: Optional custom message ID
            metadata: Optional message metadata
            
        Returns:
            Message ID
        """
        try:
            # Generate message ID if not provided
            if not message_id:
                message_id = self._generate_message_id(session_id, tab_id, content)
            
            message = ChatMessage(
                message_id=message_id,
                role=role,
                content=content,
                timestamp=time.time(),
                metadata=metadata or {}
            )
            
            chat_key = self.CHAT_KEY.format(session_id=session_id, tab_id=tab_id)
            
            # Add message to Redis list
            message_data = json.dumps(asdict(message))
            self.redis_client.lpush(chat_key, message_data)
            
            # Set expiration
            self.redis_client.expire(chat_key, self.session_timeout)
            
            # Update session access
            self.update_session_access(session_id, tab_id)
            
            # Clear relevant cache
            self._clear_cache("chat", session_id, tab_id)
            
            logger.debug(f"Added message {message_id} to {session_id}:{tab_id}")
            return message_id
            
        except Exception as e:
            logger.error(f"Error adding chat message: {e}")
            raise
    
    def get_chat_history(
        self, 
        session_id: str, 
        tab_id: str, 
        limit: int = 50,
        use_cache: bool = True
    ) -> List[ChatMessage]:
        """Get chat history for session/tab.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            limit: Maximum number of messages to return
            use_cache: Whether to use cached results
            
        Returns:
            List of ChatMessage objects
        """
        try:
            # Check cache first
            if use_cache:
                cached_history = self._get_cached_chat_history(session_id, tab_id, limit)
                if cached_history is not None:
                    return cached_history
            
            chat_key = self.CHAT_KEY.format(session_id=session_id, tab_id=tab_id)
            
            # Get messages from Redis (newest first)
            message_data_list = self.redis_client.lrange(chat_key, 0, limit - 1)
            
            messages = []
            for message_data in reversed(message_data_list):  # Reverse to get chronological order
                try:
                    message_dict = json.loads(message_data)
                    messages.append(ChatMessage(**message_dict))
                except json.JSONDecodeError:
                    logger.warning(f"Invalid message data in {chat_key}")
                    continue
            
            # Cache the result
            if use_cache and messages:
                self._cache_chat_history(session_id, tab_id, messages, limit)
            
            return messages
            
        except Exception as e:
            logger.error(f"Error getting chat history {session_id}:{tab_id}: {e}")
            return []
    
    def edit_chat_message(
        self, 
        session_id: str, 
        tab_id: str, 
        message_id: str, 
        new_content: str
    ) -> bool:
        """Edit a chat message by message ID.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            message_id: Message identifier to edit
            new_content: New message content
            
        Returns:
            True if message was edited successfully
        """
        try:
            chat_key = self.CHAT_KEY.format(session_id=session_id, tab_id=tab_id)
            
            # Get all messages
            message_data_list = self.redis_client.lrange(chat_key, 0, -1)
            
            # Find and update the message
            for i, message_data in enumerate(message_data_list):
                try:
                    message_dict = json.loads(message_data)
                    if message_dict.get('message_id') == message_id:
                        # Update content and timestamp
                        message_dict['content'] = new_content
                        message_dict['timestamp'] = time.time()
                        
                        # Update in Redis
                        updated_data = json.dumps(message_dict)
                        self.redis_client.lset(chat_key, i, updated_data)
                        
                        # Clear cache
                        self._clear_cache("chat", session_id, tab_id)
                        
                        logger.info(f"Edited message {message_id} in {session_id}:{tab_id}")
                        return True
                        
                except json.JSONDecodeError:
                    continue
            
            logger.warning(f"Message {message_id} not found in {session_id}:{tab_id}")
            return False
            
        except Exception as e:
            logger.error(f"Error editing message {message_id}: {e}")
            return False
    
    def store_documents(
        self, 
        session_id: str, 
        tab_id: str, 
        documents: List[Document]
    ) -> bool:
        """Store documents for session/tab.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            documents: List of Document objects
            
        Returns:
            True if documents stored successfully
        """
        try:
            docs_key = self.DOCS_KEY.format(session_id=session_id, tab_id=tab_id)
            
            # Get existing documents first
            existing_doc_data = []
            existing_documents_json = self.redis_client.get(docs_key)
            if existing_documents_json:
                try:
                    existing_doc_data = json.loads(existing_documents_json)
                except json.JSONDecodeError:
                    logger.warning(f"Failed to parse existing documents for {session_id}:{tab_id}")
                    existing_doc_data = []
            
            # Serialize new documents
            new_doc_data = []
            for doc in documents:
                doc_dict = {
                    'page_content': doc.page_content,
                    'metadata': doc.metadata
                }
                new_doc_data.append(doc_dict)
            
            # Combine existing and new documents
            all_doc_data = existing_doc_data + new_doc_data
            
            # Store in Redis
            documents_json = json.dumps(all_doc_data)
            self.redis_client.setex(docs_key, self.session_timeout, documents_json)
            
            # Update session access
            self.update_session_access(session_id, tab_id)
            
            # Clear document cache
            self._clear_cache("docs", session_id, tab_id)
            
            logger.info(f"Stored {len(new_doc_data)} new documents (total: {len(all_doc_data)}) for {session_id}:{tab_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error storing documents: {e}")
            return False
    
    def get_documents(
        self, 
        session_id: str, 
        tab_id: str,
        use_cache: bool = True
    ) -> List[Document]:
        """Get documents for session/tab.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            use_cache: Whether to use cached results
            
        Returns:
            List of Document objects
        """
        try:
            # Check cache first
            if use_cache:
                cached_docs = self._get_cached_documents(session_id, tab_id)
                if cached_docs is not None:
                    return cached_docs
            
            docs_key = self.DOCS_KEY.format(session_id=session_id, tab_id=tab_id)
            documents_json = self.redis_client.get(docs_key)
            
            if not documents_json:
                return []
            
            # Deserialize documents
            doc_data = json.loads(documents_json)
            documents = []
            
            for doc_dict in doc_data:
                document = Document(
                    page_content=doc_dict['page_content'],
                    metadata=doc_dict['metadata']
                )
                documents.append(document)
            
            # Cache the result
            if use_cache and documents:
                self._cache_documents(session_id, tab_id, documents)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error getting documents {session_id}:{tab_id}: {e}")
            return []
    
    def clear_session_tab(self, session_id: str, tab_id: str) -> bool:
        """Clear all data for a specific session/tab.
        
        Args:
            session_id: Session identifier
            tab_id: Tab identifier
            
        Returns:
            True if cleared successfully
        """
        try:
            chat_key = self.CHAT_KEY.format(session_id=session_id, tab_id=tab_id)
            docs_key = self.DOCS_KEY.format(session_id=session_id, tab_id=tab_id)
            
            # Delete chat and documents
            self.redis_client.delete(chat_key, docs_key)
            
            # Clear cache
            self._clear_cache("chat", session_id, tab_id)
            self._clear_cache("docs", session_id, tab_id)
            
            # Remove tab from session
            session_info = self.get_session_info(session_id)
            if session_info and tab_id in session_info.tabs:
                session_info.tabs.remove(tab_id)
                session_key = self.SESSION_KEY.format(session_id=session_id)
                session_data = json.dumps(asdict(session_info))
                self.redis_client.setex(session_key, self.session_timeout, session_data)
            
            logger.info(f"Cleared session tab {session_id}:{tab_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing session tab {session_id}:{tab_id}: {e}")
            return False
    
    def clear_session(self, session_id: str) -> bool:
        """Clear entire session and all its tabs.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if cleared successfully
        """
        try:
            session_info = self.get_session_info(session_id)
            if not session_info:
                return True
            
            # Clear all tabs
            for tab_id in session_info.tabs:
                self.clear_session_tab(session_id, tab_id)
            
            # Delete session info
            session_key = self.SESSION_KEY.format(session_id=session_id)
            self.redis_client.delete(session_key)
            
            logger.info(f"Cleared entire session {session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing session {session_id}: {e}")
            return False
    
    def get_session_stats(self, session_id: str) -> Dict[str, Any]:
        """Get statistics for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Dictionary with session statistics
        """
        try:
            session_info = self.get_session_info(session_id)
            if not session_info:
                return {}
            
            stats = {
                'session_id': session_id,
                'created_at': session_info.created_at,
                'last_accessed': session_info.last_accessed,
                'tabs_count': len(session_info.tabs),
                'tabs': []
            }
            
            for tab_id in session_info.tabs:
                chat_key = self.CHAT_KEY.format(session_id=session_id, tab_id=tab_id)
                docs_key = self.DOCS_KEY.format(session_id=session_id, tab_id=tab_id)
                
                message_count = self.redis_client.llen(chat_key)
                docs_exist = self.redis_client.exists(docs_key)
                
                tab_stats = {
                    'tab_id': tab_id,
                    'message_count': message_count,
                    'has_documents': bool(docs_exist)
                }
                stats['tabs'].append(tab_stats)
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting session stats {session_id}: {e}")
            return {}
    
    def _generate_message_id(self, session_id: str, tab_id: str, content: str) -> str:
        """Generate unique message ID."""
        timestamp = str(time.time())
        data = f"{session_id}:{tab_id}:{content}:{timestamp}"
        return hashlib.md5(data.encode()).hexdigest()[:16]
    
    def _get_cache_key(self, key_type: str, session_id: str, tab_id: str, suffix: str = "") -> str:
        """Generate cache key."""
        base_key = self.CACHE_KEY.format(
            key_type=key_type, 
            session_id=session_id, 
            tab_id=tab_id
        )
        return f"{base_key}:{suffix}" if suffix else base_key
    
    def _cache_chat_history(
        self, 
        session_id: str, 
        tab_id: str, 
        messages: List[ChatMessage], 
        limit: int
    ) -> None:
        """Cache chat history."""
        try:
            cache_key = self._get_cache_key("chat", session_id, tab_id, str(limit))
            cache_data = [asdict(msg) for msg in messages]
            self.redis_client.setex(cache_key, self.cache_timeout, json.dumps(cache_data))
        except Exception as e:
            logger.warning(f"Failed to cache chat history: {e}")
    
    def _get_cached_chat_history(
        self, 
        session_id: str, 
        tab_id: str, 
        limit: int
    ) -> Optional[List[ChatMessage]]:
        """Get cached chat history."""
        try:
            cache_key = self._get_cache_key("chat", session_id, tab_id, str(limit))
            cached_data = self.redis_client.get(cache_key)
            
            if cached_data:
                cache_data = json.loads(cached_data)
                return [ChatMessage(**msg_dict) for msg_dict in cache_data]
            
            return None
        except Exception as e:
            logger.warning(f"Failed to get cached chat history: {e}")
            return None
    
    def _cache_documents(self, session_id: str, tab_id: str, documents: List[Document]) -> None:
        """Cache documents."""
        try:
            cache_key = self._get_cache_key("docs", session_id, tab_id)
            cache_data = [{'page_content': doc.page_content, 'metadata': doc.metadata} for doc in documents]
            self.redis_client.setex(cache_key, self.cache_timeout, json.dumps(cache_data))
        except Exception as e:
            logger.warning(f"Failed to cache documents: {e}")
    
    def _get_cached_documents(self, session_id: str, tab_id: str) -> Optional[List[Document]]:
        """Get cached documents."""
        try:
            cache_key = self._get_cache_key("docs", session_id, tab_id)
            cached_data = self.redis_client.get(cache_key)
            
            if cached_data:
                cache_data = json.loads(cached_data)
                return [Document(page_content=doc['page_content'], metadata=doc['metadata']) for doc in cache_data]
            
            return None
        except Exception as e:
            logger.warning(f"Failed to get cached documents: {e}")
            return None
    
    def _clear_cache(self, key_type: str, session_id: str, tab_id: str) -> None:
        """Clear cache for session/tab."""
        try:
            pattern = self._get_cache_key(key_type, session_id, tab_id, "*")
            keys = self.redis_client.keys(pattern)
            if keys:
                self.redis_client.delete(*keys)
        except Exception as e:
            logger.warning(f"Failed to clear cache: {e}")
    
    def health_check(self) -> Dict[str, Any]:
        """Check Redis health and return status."""
        try:
            start_time = time.time()
            ping_result = self.redis_client.ping()
            response_time = (time.time() - start_time) * 1000  # ms
            
            info = self.redis_client.info()
            
            return {
                'status': 'healthy' if ping_result else 'unhealthy',
                'response_time_ms': round(response_time, 2),
                'connected_clients': info.get('connected_clients', 0),
                'used_memory_human': info.get('used_memory_human', 'unknown'),
                'redis_version': info.get('redis_version', 'unknown')
            }
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e)
            }