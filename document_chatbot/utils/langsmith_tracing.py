"""
LangSmith Tracing Configuration

This module provides utilities for setting up LangSmith tracing in the application.
It initializes the LangSmith client and configures tracing for LangChain operations.
"""

import os
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

def setup_langsmith_tracing() -> None:
    """
    Initialize LangSmith tracing with environment variables.
    
    This function should be called at application startup to enable tracing.
    """
    try:
        from langsmith import Client
        from langchain_core.tracers.langchain import wait_for_all_tracers
        from langchain.callbacks.tracers.langchain import wait_for_all_tracers
        
        # Get configuration from environment
        api_key = os.getenv("LANGSMITH_API_KEY")
        project = os.getenv("LANGSMITH_PROJECT", "chatbot")
        endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
        tracing_enabled = os.getenv("ENABLE_TRACING", "false").lower() == "true"
        sample_rate = float(os.getenv("TRACING_SAMPLE_RATE", "1.0"))
        
        if not api_key or not tracing_enabled:
            logger.info("LangSmith tracing is disabled (no API key or ENABLE_TRACING=False)")
            return
            
        # Initialize LangSmith client
        client = Client(
            api_url=endpoint,
            api_key=api_key,
        )
        
        # Set environment variables for LangChain
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint
        os.environ["LANGCHAIN_API_KEY"] = api_key
        os.environ["LANGCHAIN_PROJECT"] = project
        os.environ["LANGCHAIN_TRACING_SAMPLE_RATE"] = str(sample_rate)
        
        # Configure logging
        logging.basicConfig(level=logging.INFO)
        logger.info(f"LangSmith tracing enabled for project: {project}")
        
        # Ensure all tracers are properly initialized
        wait_for_all_tracers()
        
        return client
        
    except ImportError as e:
        logger.warning(f"Failed to import LangSmith: {e}. Tracing will be disabled.")
    except Exception as e:
        logger.error(f"Error initializing LangSmith tracing: {e}", exc_info=True)
