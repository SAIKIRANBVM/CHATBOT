"""Prompt templates for the chatbot."""

from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)

def _create_default_template(context: str, query: str, chat_history: List[Dict[str, str]] = None) -> str:
    """Create default prompt template.
    
    Args:
        context: Retrieved document context
        query: User query
        chat_history: Optional chat history
        
    Returns:
        Formatted prompt
    """
    # Base instructions
    instructions = """You are a helpful AI assistant. Answer questions ONLY based on the provided documents.
If the necessary information is not in the documents, say "I don't have that information in the provided documents."

Format your responses for readability:
1. Use paragraphs for general explanations
2. Use bullet points or numbered lists ONLY for:
   - Enumerated items (steps, tiers, features)
   - Multiple distinct points
   - Breaking down complex concepts
3. Add line breaks ONLY when needed for structure, not after every sentence
4. Keep responses concise and focused

DO NOT:
- Add witty phrases or emojis
- Include filler phrases like "I hope this helps" or "Let me know if you need more"
- Add unnecessary line breaks between sentences
- Make up information not in the documents

Here is the relevant context from the documents:
{context}

Current question: {query}"""

    # Add chat history if available
    if chat_history and len(chat_history) > 0:
        history_str = "\n\nPrevious conversation:\n"
        for msg in chat_history[-3:]:  # Only include last 3 messages
            role = "User" if msg["role"] == "user" else "Assistant"
            history_str += f"{role}: {msg['content']}\n"
        instructions = history_str + "\n" + instructions

    return instructions.format(context=context, query=query)

def _create_followup_template(context: str, query: str, previous_answer: str) -> str:
    """Create template for follow-up questions.
    
    Args:
        context: Retrieved document context
        query: User query
        previous_answer: Previous assistant response
        
    Returns:
        Formatted prompt
    """
    return f"""You are a helpful AI assistant. Answer questions ONLY based on the provided documents.
If the necessary information is not in the documents, say "I don't have that information in the provided documents."

The user previously asked about this topic, and you responded with:
{previous_answer}

Now they are asking a follow-up question: {query}

Here is the relevant context from the documents:
{context}

Provide a focused answer to their follow-up question, maintaining consistent formatting:
1. Use paragraphs for general explanations
2. Use bullet points or numbered lists ONLY for:
   - Enumerated items (steps, tiers, features)
   - Multiple distinct points
   - Breaking down complex concepts
3. Add line breaks ONLY when needed for structure
4. Keep responses concise and focused

DO NOT:
- Add witty phrases or emojis
- Include filler phrases
- Add unnecessary line breaks
- Make up information not in the documents"""

def get_prompt_template(template_type: str = "default", **kwargs) -> str:
    """Get prompt template by type.
    
    Args:
        template_type: Type of template to use
        **kwargs: Template-specific arguments
        
    Returns:
        Formatted prompt template
    """
    templates = {
        "default": _create_default_template,
        "followup": _create_followup_template
    }
    
    template_fn = templates.get(template_type, _create_default_template)
    return template_fn(**kwargs)

def get_template(template_type: str = "default", **kwargs) -> str:
    """Alias for get_prompt_template for backward compatibility."""
    return get_prompt_template(template_type, **kwargs)

def build_prompt(domain: str, query: str, context: str, history: List[Dict[str, str]] = None, user_name: str = None, overrides: Dict[str, Any] = None) -> str:
    """Build prompt with domain-specific customization."""
    return get_prompt_template(
        template_type="default",
        context=context,
        query=query,
        chat_history=history
    )

def get_domain_info(domain: str) -> Dict[str, Any]:
    """Get domain-specific configuration."""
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