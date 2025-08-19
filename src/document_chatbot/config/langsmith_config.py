"""
LangSmith Configuration Module

This module handles LangSmith tracing configuration and initialization.
"""

import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# LangSmith configuration
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "chatbot")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
ENABLE_TRACING = os.getenv("ENABLE_TRACING", "false").lower() == "true"
TRACING_SAMPLE_RATE = float(os.getenv("TRACING_SAMPLE_RATE", "1.0"))

def initialize_langsmith() -> Optional[object]:
    """Initialize LangSmith tracing if configured."""
    try:
        if not ENABLE_TRACING or not LANGSMITH_API_KEY:
            logger.info("LangSmith tracing disabled")
            return None
        
        # Set LangChain environment variables
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_ENDPOINT"] = LANGSMITH_ENDPOINT
        os.environ["LANGCHAIN_API_KEY"] = LANGSMITH_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = LANGSMITH_PROJECT
        
        logger.info(f"LangSmith tracing enabled for project: {LANGSMITH_PROJECT}")
        return True
        
    except Exception as e:
        logger.warning(f"Failed to initialize LangSmith: {e}")
        return None

# Initialize on import if configured
if ENABLE_TRACING and LANGSMITH_API_KEY:
    initialize_langsmith()
