"""OpenAI LLM wrapper."""
import os
import logging
from typing import List, Dict, Any, Optional, Union
from openai import AsyncOpenAI, OpenAI

from ..config.settings import settings

logger = logging.getLogger(__name__)

class OpenAIChat:
    """Wrapper for OpenAI's Chat API with RAG support."""
    
    def __init__(
        self, 
        model_name: str = "gpt-4.1-mini", 
        temperature: float = 0.7,
        max_tokens: int = 2000,
        callback_manager=None
    ):
        """Initialize the OpenAI chat interface.
        
        Args:
            model_name: Name of the OpenAI model to use
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum number of tokens to generate
            callback_manager: Callback manager for tracing
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.callback_manager = callback_manager
        
        # Check for API key
        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment variables. "
                "Please set it in your .env file or environment."
            )
        
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.async_client = AsyncOpenAI(api_key=settings.openai_api_key)
        
        logger.info(f"Initialized OpenAI chat with model: {model_name}")

    def generate(
        self,
        query: str,
        context_docs: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """Generate a response using the OpenAI Chat API.
        
        Args:
            query: User's question
            context_docs: List of relevant documents
            system_prompt: Optional system prompt to override default
            **kwargs: Additional arguments to pass to the API
            
        Returns:
            Generated response as a string
        """
        # Prepare messages
        messages = self._prepare_messages(query, context_docs, system_prompt)
        
        # Prepare generation parameters
        params = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **kwargs
        }
        
        try:
            # Make the API call
            response = self.client.chat.completions.create(**params)
            
            # Extract and return the response text
            if response.choices and len(response.choices) > 0:
                return response.choices[0].message.content.strip()
            
            logger.warning("No response content received from OpenAI")
            return "I'm sorry, I couldn't generate a response. Please try again."
            
        except Exception as e:
            logger.error(f"Error calling OpenAI API: {str(e)}", exc_info=True)
            return f"I encountered an error: {str(e)}"
    
    def _prepare_messages(
        self, 
        query: str, 
        context_docs: List[Dict[str, Any]],
        system_prompt: Optional[str] = None
    ) -> List[Dict[str, str]]:
        """Prepare messages for the OpenAI Chat API."""
        messages = []
        
        # Add system message
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        # Add context documents
        if context_docs:
            context = "\n\n".join(doc["text"] for doc in context_docs)
            messages.append({
                "role": "system",
                "content": f"Use the following context to answer the question. If you don't know the answer, just say you don't know.\n\nContext:\n{context}"
            })
        
        # Add user query
        messages.append({"role": "user", "content": query})
        
        return messages

    async def agenerate(
        self,
        query: str,
        context_docs: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """Async version of generate."""
        # Prepare messages
        messages = self._prepare_messages(query, context_docs, system_prompt)
        
        # Prepare generation parameters
        params = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **kwargs
        }
        
        try:
            # Make the async API call
            response = await self.async_client.chat.completions.create(**params)
            
            # Extract and return the response text
            if response.choices and len(response.choices) > 0:
                return response.choices[0].message.content.strip()
            
            logger.warning("No response content received from OpenAI")
            return "I'm sorry, I couldn't generate a response. Please try again."
            
        except Exception as e:
            logger.error(f"Error calling OpenAI API: {str(e)}", exc_info=True)
            return f"I encountered an error: {str(e)}"
    
    def __call__(self, *args, **kwargs):
        """Make the instance callable."""
        return self.generate(*args, **kwargs)