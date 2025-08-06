"""
Response enhancement for professional conversational tone with metadata integration.
Supports both basic enhancement and advanced prompt metadata-driven enhancement.
"""
import re
import random
from typing import List, Dict, Any, Optional
import logging
from enum import Enum

logger = logging.getLogger(__name__)

class PromptTone(Enum):
    """Enum for different prompt tones."""
    WITTY = "witty"
    PROFESSIONAL = "professional" 
    EMPATHETIC = "empathetic"
    CASUAL = "casual"
    TECHNICAL = "technical"
    EDUCATIONAL = "educational"

class ResponseEnhancer:
    """Enhanced response enhancer that supports both basic and metadata-driven enhancement."""
    
    # Keywords that indicate serious/high-stakes situations
    SERIOUS_KEYWORDS = {
        'error', 'urgent', 'production', 'failure', 'risk', 'compliance', 
        'deadline', 'migration', 'outage', 'security', 'crash', 'rollback',
        'critical', 'emergency', 'bug', 'broken', 'issue', 'problem'
    }
    
    # Tone-specific openers
    TONE_OPENERS = {
        PromptTone.WITTY: [
            "Great question—let's dive in! 🚀",
            "You're on the right track!",
        "Perfect timing for this question!",
        "Smart question! Here's the breakdown:",
        "I've got you covered on this one:",
            "Spot on question! Let me explain:"
        ],
        PromptTone.PROFESSIONAL: [
            "Here's the information you requested:",
            "Let me address your question:",
            "Based on the available information:",
            "I can help you with that:",
            "Here's what you need to know:",
            "Allow me to explain:"
        ],
        PromptTone.EMPATHETIC: [
            "I understand your question, and I'm here to help:",
            "That's a thoughtful question. Let me explain:",
            "I can see why you'd want to know about this:",
            "Great question! I'm happy to help clarify:",
            "I appreciate you asking about this:",
            "That's exactly the right thing to ask about:"
        ],
        PromptTone.CASUAL: [
            "No worries, here's how we tackle this:",
            "Absolutely! Let me walk you through this:",
        "Great thinking! Here's the solution:",
            "Excellent! Here's what you need to know:",
            "Let me break this down for you:",
            "Sure thing! Here's the scoop:"
        ],
        PromptTone.TECHNICAL: [
            "Here's the technical breakdown:",
            "Based on the documentation:",
            "According to the specifications:",
            "Here's the technical details:",
            "Let me provide the technical information:",
            "From a technical perspective:"
        ],
        PromptTone.EDUCATIONAL: [
            "Let's explore this step by step:",
            "Great learning opportunity! Here's how:",
            "Perfect question for understanding:",
            "Let me help you learn about this:",
            "This is a great example of:",
            "Here's what's happening and why:"
    ]
    }
    
    # Backward compatibility - casual/friendly openers for low-risk queries
    CASUAL_OPENERS = TONE_OPENERS[PromptTone.CASUAL]
    
    # Professional acknowledgments for serious queries
    SERIOUS_OPENERS = [
        "Understood. Here's the precise next step:",
        "Acknowledged. Let me provide the exact information:",
        "I see the issue. Here's the solution:",
        "Noted. Here's what you need to do:",
        "Clear. Let me address this directly:",
        "Confirmed. Here's the immediate action needed:",
        "Received. Here's the critical information:",
        "Processing your request. Here's the response:"
    ]
    
    # Witty/playful touches for casual contexts
    WITTY_PHRASES = [
        "Think of this like clearing cobwebs so your app can breathe again 🙂",
        "It's like having a GPS for your data journey 🗺️",
        "Consider this your digital roadmap to success 🛣️",
        "Think of it as giving your system a friendly nudge in the right direction 👍",
        "Like organizing your digital toolbox for maximum efficiency 🔧",
        "It's like teaching your system a new trick 🎯",
        "Consider this the secret sauce for smooth operations ✨",
        "Think of it as your system's way of staying sharp 📈",
        "Like putting the pieces of a puzzle together perfectly 🧩",
        "It's your digital assistant working behind the scenes 🤖"
    ]
    
    # Closing engagement prompts
    CLOSING_PROMPTS = [
        "Need help with the next step?",
        "Want me to walk you through it?",
        "Hope that clears things up!",
        "Would you like more details on any part?",
        "Does this make sense, or should I explain further?",
        "Ready to move forward with this?",
        "Let me know if you need clarification!",
        "Anything else I can help you with?",
        "Feel free to ask if you have follow-up questions!",
        "Is there a specific part you'd like me to elaborate on?"
    ]
    
    def __init__(self, user_name: Optional[str] = None):
        """Initialize response enhancer.
        
        Args:
            user_name: Optional user name for personalization
        """
        self.user_name = user_name
    
    def enhance_response(
        self, 
        query: str, 
        raw_response: str, 
        confidence: int = 100,
        sources_count: int = 0,
        witty: bool = False  # New flag to explicitly allow wit
    ) -> str:
        """Enhance RAG response with strict structure enforcement.
        
        Args:
            query: Original user query
            raw_response: Raw response from RAG pipeline
            confidence: Confidence score (0-100)
            sources_count: Number of sources used
            witty: If True, allow witty/analogy lines
        Returns:
            Enhanced response with clear structure separation
        """
        try:
            # 1. Serious vs Casual Detection (strict enforcement)
            is_serious = self._is_serious_query(query)
            
            # 2. Opening Hook (mandatory)
            opener = self._get_opener(is_serious)
            if self.user_name:
                opener = self._personalize_opener(opener)
            
            # 3. Core Answer (strict RAG constraint)
            core_answer = self._clean_raw_response(raw_response)
            if not core_answer.strip():
                core_answer = "I don't have that information—can you give me a bit more detail?"
            
            # Add clarifier for terse answers
            if len(core_answer) < 50:
                core_answer += " Let me know if you want a bit more detail."
            
            # 4. Witty Touch (only if explicitly requested)
            witty_phrase = ""
            if witty:
                witty_phrase = self._get_witty_phrase_deterministic()
            # Otherwise, do not add witty/analogy lines
            
            # 5. Closing Engagement (mandatory)
            closing = self._get_closing_prompt(is_serious)
            
            # 6. Structure with clear separation (not run-on sentence)
            response_parts = [opener, core_answer]
            if witty_phrase:
                response_parts.append(witty_phrase)
            response_parts.append(closing)
            
            # Use line breaks for clear structure separation
            enhanced_response = "\n\n".join(response_parts)
            
            logger.debug(f"Enhanced response: {'serious' if is_serious else 'casual'} query, {len(response_parts)} parts")
            return enhanced_response
            
        except Exception as e:
            logger.error(f"Error enhancing response: {e}")
            # Fallback to original response
            return raw_response
    
    def enhance_response_with_metadata(
        self,
        query: str,
        raw_response: str,
        prompt_metadata: Dict[str, Any],
        confidence: int = 100,
        sources_count: int = 0,
        user_name: Optional[str] = None
    ) -> str:
        """Enhanced response using prompt metadata for intelligent enhancement.
        
        Args:
            query: Original user query
            raw_response: Raw response from RAG pipeline  
            prompt_metadata: Metadata from the prompt system
            confidence: Confidence score (0-100)
            sources_count: Number of sources used
            user_name: Optional user name for personalization
            
        Returns:
            Enhanced response using metadata-driven approach
        """
        try:
            # Extract metadata
            tone = prompt_metadata.get('tone', 'professional')
            include_witty = prompt_metadata.get('include_witty', True)
            engagement_rules = prompt_metadata.get('engagement_rules', {})
            seriousness_keywords = prompt_metadata.get('seriousness_keywords', [])
            
            # Convert tone string to enum
            prompt_tone = self._get_prompt_tone(tone)
            
            # Enhanced seriousness detection using metadata
            is_serious = self._is_serious_query_with_metadata(query, seriousness_keywords)
            
            # Get tone-appropriate opener
            opener = self._get_tone_opener(prompt_tone, is_serious)
            if user_name or self.user_name:
                name_to_use = user_name or self.user_name
                opener = self._personalize_opener_with_name(opener, name_to_use)
            
            # Clean and enhance core answer
            core_answer = self._clean_raw_response(raw_response)
            if not core_answer.strip():
                core_answer = "I don't have that information in the provided context. Could you provide more details?"
            
            # Add clarifiers for brief answers
            if len(core_answer) < 50:
                core_answer += " Would you like me to elaborate on any specific aspect?"
            
            # Add witty touch based on metadata and seriousness
            witty_phrase = ""
            if include_witty and not is_serious:
                witty_phrase = self._get_metadata_witty_phrase(prompt_tone, engagement_rules)
            
            # Get appropriate closing
            closing = self._get_metadata_closing(prompt_tone, engagement_rules, is_serious)
            
            # Structure response
            response_parts = [opener, core_answer]
            if witty_phrase:
                response_parts.append(witty_phrase)
            response_parts.append(closing)
            
            # Log enhancement details
            logger.debug(f"Enhanced response with tone: {tone}, witty: {include_witty}, serious: {is_serious}")
            
            return "\n\n".join(response_parts)
            
        except Exception as e:
            logger.error(f"Metadata-driven enhancement failed: {e}")
            # Fallback to basic enhancement
            return self.enhance_response(query, raw_response, confidence, sources_count)
    
    def _is_serious_query(self, query: str) -> bool:
        """Check if query contains serious/high-stakes keywords."""
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in self.SERIOUS_KEYWORDS)
    
    def _get_opener(self, is_serious: bool) -> str:
        """Get appropriate opener based on query context."""
        if is_serious:
            return random.choice(self.SERIOUS_OPENERS)
        else:
            return random.choice(self.CASUAL_OPENERS)
    
    def _clean_raw_response(self, raw_response: str) -> str:
        """Clean and format the raw RAG response."""
        # Remove any system artifacts or metadata references
        cleaned = re.sub(r'\[Source \d+\]', '', raw_response)
        cleaned = re.sub(r'\[Document \d+\]', '', cleaned)
        cleaned = re.sub(r'Based on the provided context[,:]?', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'According to the document[s]?[,:]?', '', cleaned, flags=re.IGNORECASE)
        
        # Clean up extra whitespace
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        return cleaned
    
    def _get_witty_phrase(self) -> Optional[str]:
        """Get a witty phrase for casual contexts."""
        # Only add witty phrase 60% of the time to avoid overuse
        if random.random() < 0.6:
            return random.choice(self.WITTY_PHRASES)
        return None
    
    def _get_witty_phrase_deterministic(self) -> str:
        """Get a witty phrase deterministically for casual contexts."""
        # Always return a witty phrase for casual queries (no probability gating)
        return random.choice(self.WITTY_PHRASES)
    
    def _personalize_opener(self, opener: str) -> str:
        """Deterministically personalize opener with user name."""
        if not self.user_name:
            return opener
        
        # Deterministic personalization (not random)
        if opener.startswith("Great question"):
            return opener.replace("Great question", f"Great question, {self.user_name}")
        elif opener.startswith("Excellent"):
            return opener.replace("Excellent!", f"Excellent question, {self.user_name}!")
        elif opener.startswith("Smart question"):
            return opener.replace("Smart question", f"Smart question, {self.user_name}")
        elif opener.startswith("Perfect timing"):
            return opener.replace("Perfect timing", f"Perfect timing, {self.user_name}")
        
        return opener
    
    def _get_closing_prompt(self, is_serious: bool) -> str:
        """Get appropriate closing prompt."""
        if is_serious:
            # More professional closings for serious contexts
            serious_closings = [
                "Let me know if you need additional details.",
                "Please confirm if this addresses your concern.",
                "Contact me if you need further assistance.",
                "Is there anything else you need clarification on?"
            ]
            return random.choice(serious_closings)
        else:
            return random.choice(self.CLOSING_PROMPTS)
    
    def _personalize_response(self, response: str) -> str:
        """Add personalization using user name."""
        if not self.user_name:
            return response
        
        # Add user name to opener occasionally
        if random.random() < 0.3:  # 30% of the time
            if response.startswith("Great question"):
                response = response.replace("Great question", f"Great question, {self.user_name}")
            elif response.startswith("Excellent"):
                response = response.replace("Excellent!", f"Excellent question, {self.user_name}!")
        
        return response
    
    def enhance_error_response(self, error_message: str) -> str:
        """Enhance error responses to be more user-friendly."""
        if "I don't have" in error_message or "not found" in error_message:
            return (
                "I don't have that specific information in the documents I can access. "
                "Could you provide a bit more context or try rephrasing your question? "
                "I'm here to help once I have the right details!"
            )
        elif "error" in error_message.lower():
            return (
                "I encountered a technical hiccup while processing your request. "
                "Let me try a different approach—could you rephrase your question? "
                "I want to make sure I give you the best possible answer."
            )
        else:
            return f"Hmm, {error_message} Would you like to try asking in a different way?"
    
    def enhance_no_documents_response(self) -> str:
        """Enhance response when no documents are available."""
        return (
            "I don't have any documents to search through in this session yet. "
            "Upload some documents first, and I'll be ready to dive into your questions! "
            "Once you've added your materials, I can provide detailed answers based on your content."
        )
    
    def get_welcome_message(self) -> str:
        """Get a welcome message for new sessions."""
        base_message = (
            "Welcome! I'm here to help you explore and understand your documents. "
            "Upload your files, and I'll provide insightful answers based on their content."
        )
        
        if self.user_name:
            base_message = f"Welcome, {self.user_name}! " + base_message
        
        return base_message + " What would you like to know?"
    
    # Helper methods for metadata-driven enhancement
    
    def _get_prompt_tone(self, tone_str: str) -> PromptTone:
        """Convert tone string to PromptTone enum."""
        tone_mapping = {
            'witty': PromptTone.WITTY,
            'professional': PromptTone.PROFESSIONAL,
            'empathetic': PromptTone.EMPATHETIC,
            'casual': PromptTone.CASUAL,
            'technical': PromptTone.TECHNICAL,
            'educational': PromptTone.EDUCATIONAL
        }
        return tone_mapping.get(tone_str.lower(), PromptTone.PROFESSIONAL)
    
    def _is_serious_query_with_metadata(self, query: str, seriousness_keywords: List[str]) -> bool:
        """Enhanced seriousness detection using metadata keywords."""
        query_lower = query.lower()
        
        # Use metadata keywords if provided
        if seriousness_keywords:
            return any(keyword.lower() in query_lower for keyword in seriousness_keywords)
        
        # Fallback to default keywords
        return self._is_serious_query(query)
    
    def _get_tone_opener(self, prompt_tone: PromptTone, is_serious: bool) -> str:
        """Get opener based on prompt tone."""
        if is_serious:
            return random.choice(self.SERIOUS_OPENERS)
        
        if prompt_tone in self.TONE_OPENERS:
            return random.choice(self.TONE_OPENERS[prompt_tone])
        
        return random.choice(self.TONE_OPENERS[PromptTone.PROFESSIONAL])
    
    def _personalize_opener_with_name(self, opener: str, user_name: str) -> str:
        """Personalize opener with user name."""
        # Simple personalization - add name to greetings
        if any(greeting in opener.lower() for greeting in ['great', 'perfect', 'excellent']):
            return opener.replace("Great", f"Great, {user_name}").replace("Perfect", f"Perfect, {user_name}").replace("Excellent", f"Excellent, {user_name}")
        
        return opener
    
    def _get_metadata_witty_phrase(self, prompt_tone: PromptTone, engagement_rules: Dict[str, Any]) -> str:
        """Get witty phrase based on tone and engagement rules."""
        humor_level = engagement_rules.get('humor_level', 'light')
        
        if prompt_tone == PromptTone.TECHNICAL:
            return ""  # No witty phrases for technical tone
        
        if humor_level == 'none':
            return ""
        
        # Use existing witty phrases
        return random.choice(self.WITTY_PHRASES)
    
    def _get_metadata_closing(self, prompt_tone: PromptTone, engagement_rules: Dict[str, Any], is_serious: bool) -> str:
        """Get closing based on metadata and tone."""
        if is_serious:
            return random.choice([
                "Let me know if you need additional details.",
                "Please confirm if this addresses your concern.",
                "Is there anything else you need clarification on?"
            ])
        
        closer_style = engagement_rules.get('closer_style', 'inviting')
        
        if closer_style == 'action_oriented':
            return random.choice([
                "What's your next step?",
                "How would you like to proceed?",
                "Ready to move forward with this?"
            ])
        elif closer_style == 'thought_provoking':
            return random.choice([
                "What do you think about this approach?",
                "How does this connect to what you already know?",
                "What questions does this raise for you?"
            ])
        else:  # inviting
            return random.choice(self.CLOSING_PROMPTS)


class ContextualResponseEnhancer(ResponseEnhancer):
    """Enhanced version with context awareness."""
    
    def __init__(self, user_name: Optional[str] = None, conversation_history: Optional[List[Dict]] = None):
        """Initialize with conversation context.
        
        Args:
            user_name: Optional user name
            conversation_history: Previous conversation messages
        """
        super().__init__(user_name)
        self.conversation_history = conversation_history or []
    
    def enhance_response(
        self, 
        query: str, 
        raw_response: str, 
        confidence: int = 100,
        sources_count: int = 0
    ) -> str:
        """Enhanced response with conversation context."""
        # Check if this is a follow-up question
        is_followup = self._is_followup_question(query)
        
        if is_followup:
            # Use different openers for follow-up questions
            followup_openers = [
                "Building on that,",
                "Great follow-up!",
                "Expanding on the previous point,",
                "To add to what we discussed,",
                "Following up on that,"
            ]
            
            # Modify the enhancement process for follow-ups
            is_serious = self._is_serious_query(query)
            
            if not is_serious:
                opener = random.choice(followup_openers)
                core_answer = self._clean_raw_response(raw_response)
                closing = self._get_closing_prompt(is_serious)
                
                return f"{opener} {core_answer} {closing}"
        
        # Use standard enhancement for non-follow-ups
        return super().enhance_response(query, raw_response, confidence, sources_count)
    
    def _is_followup_question(self, query: str) -> bool:
        """Check if query appears to be a follow-up."""
        if not self.conversation_history:
            return False
        
        followup_indicators = [
            'what about', 'how about', 'and what', 'also', 'additionally',
            'furthermore', 'moreover', 'can you also', 'what if', 'suppose'
        ]
        
        query_lower = query.lower()
        return any(indicator in query_lower for indicator in followup_indicators)


# Global enhancer instance
_default_enhancer = ResponseEnhancer()


def enhance_response(
    query: str, 
    raw_response: str, 
    confidence: int = 100,
    sources_count: int = 0,
    user_name: Optional[str] = None
) -> str:
    """Convenience function for response enhancement.
    
    Args:
        query: Original user query
        raw_response: Raw response from RAG pipeline
        confidence: Confidence score (0-100)
        sources_count: Number of sources used
        user_name: Optional user name for personalization
        
    Returns:
        Enhanced response with conversational tone
    """
    if user_name:
        enhancer = ResponseEnhancer(user_name)
    else:
        enhancer = _default_enhancer
    
    return enhancer.enhance_response(query, raw_response, confidence, sources_count) 


def enhance_response_with_metadata(
    query: str,
    raw_response: str,
    prompt_metadata: Dict[str, Any],
    confidence: int = 100,
    sources_count: int = 0,
    user_name: Optional[str] = None
) -> str:
    """Convenience function for metadata-driven response enhancement.
    
    Args:
        query: Original user query
        raw_response: Raw response from RAG pipeline
        prompt_metadata: Metadata from the prompt system
        confidence: Confidence score (0-100)
        sources_count: Number of sources used
        user_name: Optional user name for personalization
        
    Returns:
        Enhanced response using metadata-driven approach
    """
    enhancer = ResponseEnhancer(user_name) if user_name else _default_enhancer
    return enhancer.enhance_response_with_metadata(
        query, raw_response, prompt_metadata, confidence, sources_count, user_name
    ) 