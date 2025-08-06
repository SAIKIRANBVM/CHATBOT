"""Tracing and monitoring utilities using LangSmith."""
import os
import random
from typing import Dict, Any, Optional, Callable, TypeVar, Type
from functools import wraps
from contextlib import contextmanager
import logging

logger = logging.getLogger(__name__)

# Import settings safely
try:
    from ..config import settings
    
    # Get settings with defaults
    LANGSMITH_API_KEY = getattr(settings, 'langsmith_api_key', '')
    LANGSMITH_PROJECT = getattr(settings, 'langsmith_project', 'document-chatbot')
    LANGSMITH_ENDPOINT = getattr(settings, 'langsmith_endpoint', 'https://api.smith.langchain.com')
    ENABLE_TRACING = getattr(settings, 'enable_tracing', False)
    TRACING_SAMPLE_RATE = float(getattr(settings, 'tracing_sample_rate', 0.1))
    
except (ImportError, AttributeError) as e:
    logger.warning(f"Failed to import settings, using environment variables: {e}")
    # Fallback to environment variables if settings import fails
    LANGSMITH_API_KEY = os.getenv('LANGSMITH_API_KEY', '')
    LANGSMITH_PROJECT = os.getenv('LANGSMITH_PROJECT', 'document-chatbot')
    LANGSMITH_ENDPOINT = os.getenv('LANGSMITH_ENDPOINT', 'https://api.smith.langchain.com')
    ENABLE_TRACING = os.getenv('ENABLE_TRACING', 'false').lower() == 'true'
    TRACING_SAMPLE_RATE = float(os.getenv('TRACING_SAMPLE_RATE', '0.1'))

# Only import LangSmith if needed and available
langsmith_available = False
if ENABLE_TRACING and LANGSMITH_API_KEY:
    try:
        from langsmith import Client
        from langchain.callbacks.tracers import LangChainTracer
        from langchain.callbacks.manager import CallbackManager
        langsmith_available = True
        logger.info("LangSmith imports successful")
    except ImportError as e:
        logger.warning(f"LangSmith not available: {e}")
        langsmith_available = False

if not langsmith_available:
    # Create mock classes if not using LangSmith
    class Client: 
        def __init__(self, *args, **kwargs): pass
    class LangChainTracer: 
        def __init__(self, *args, **kwargs): pass
    class CallbackManager: 
        def __init__(self, *args, **kwargs): pass

T = TypeVar('T')

def init_langsmith():
    """Initialize LangSmith client and configure environment."""
    if not ENABLE_TRACING:
        logger.info("LangSmith tracing disabled")
        return False
        
    if not LANGSMITH_API_KEY:
        logger.warning("LANGSMITH_API_KEY not found, tracing disabled")
        return False
        
    if not langsmith_available:
        logger.warning("LangSmith packages not available, tracing disabled")
        return False
    
    try:
        # Set environment variables for LangSmith
        os.environ['LANGCHAIN_TRACING_V2'] = 'true'
        os.environ['LANGCHAIN_API_KEY'] = LANGSMITH_API_KEY
        os.environ['LANGCHAIN_PROJECT'] = LANGSMITH_PROJECT
        os.environ['LANGCHAIN_ENDPOINT'] = LANGSMITH_ENDPOINT
        
        logger.info(f"LangSmith tracing initialized for project: {LANGSMITH_PROJECT}")
        return True
    except Exception as e:
        logger.error(f"Failed to initialize LangSmith tracing: {e}")
        return False


class TracingManager:
    """Manages LangSmith tracing and monitoring."""
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(TracingManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self.enabled = init_langsmith()
            self._client = None
            self._tracer = None
            self._callback_manager = None
            
            if self.enabled and langsmith_available:
                try:
                    self._client = Client()
                    self._tracer = LangChainTracer(project_name=LANGSMITH_PROJECT)
                    self._callback_manager = CallbackManager([self._tracer])
                    logger.info("LangSmith client initialized successfully")
                except Exception as e:
                    logger.error(f"Failed to initialize LangSmith client: {e}")
                    self.enabled = False
            else:
                # Create mock callback manager
                self._callback_manager = CallbackManager([])
                
            self._initialized = True
    
    @property
    def client(self) -> Optional[Client]:
        """Get the LangSmith client instance."""
        return self._client
    
    @property
    def tracer(self) -> Optional[LangChainTracer]:
        """Get the LangChain tracer instance."""
        return self._tracer
    
    @property
    def callback_manager(self) -> Optional[CallbackManager]:
        """Get the callback manager instance."""
        return self._callback_manager
    
    def trace(self, name: Optional[str] = None, component: Optional[str] = None, **trace_kwargs):
        """Decorator to trace a function with LangSmith."""
        def decorator(func: Callable[..., T]) -> Callable[..., T]:
            @wraps(func)
            def wrapper(*args, **kwargs):
                # If tracing is disabled or sampling says no, just run the function
                if not self.enabled or random.random() > TRACING_SAMPLE_RATE:
                    return func(*args, **kwargs)
                
                function_name = name or func.__name__
                if component:
                    function_name = f"{component}.{function_name}"
                
                try:
                    # Run with tracing if available
                    if langsmith_available and self._tracer:
                        # Add callback manager to kwargs if the function accepts it
                        import inspect
                        sig = inspect.signature(func)
                        if 'callbacks' in sig.parameters:
                            kwargs['callbacks'] = self._callback_manager
                        elif 'callback_manager' in sig.parameters:
                            kwargs['callback_manager'] = self._callback_manager
                    
                    result = func(*args, **kwargs)
                    return result
                    
                except Exception as e:
                    logger.error(f"Error in traced function {function_name}: {e}")
                    raise
            
            return wrapper
        return decorator
    
    @contextmanager
    def trace_context(self, name: str, **kwargs):
        """Context manager for tracing a block of code."""
        if not self.enabled or random.random() > TRACING_SAMPLE_RATE:
            yield None
            return
            
        try:
            # Simple context manager - could be enhanced with actual LangSmith context
            logger.debug(f"Starting trace context: {name}")
            yield self._callback_manager
            logger.debug(f"Finished trace context: {name}")
        except Exception as e:
            logger.error(f"Error in trace context {name}: {e}")
            raise

# Global tracing manager instance
tracing = TracingManager()
