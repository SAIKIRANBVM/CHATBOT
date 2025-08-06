"""
Context management with conversation history and follow-up question detection.
Handles both basic document context and advanced reference resolution.
"""

import re
import logging
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class Message:
    role: str
    content: str

@dataclass
class StructuredAnswer:
    """Represents a structured answer with numbered items, steps, etc."""
    content: str
    items: List[Dict[str, Any]]  # [{number: 1, title: "Step 1", content: "..."}]
    answer_type: str  # "steps", "tiers", "list", "points", etc.
    timestamp: float

@dataclass
class FollowUpInfo:
    """Information about detected follow-up questions."""
    is_follow_up: bool
    reference_type: Optional[str] = None
    reference_number: Optional[int] = None
    reference_text: Optional[str] = None
    original_query: str = ""
    matched_pattern: str = ""

class ContextManager:
    """Enhanced context manager with follow-up question detection."""
    
    def __init__(self, max_history: int = 5, max_context_length: int = 4000):
        self.conversation_history: List[Message] = []
        self.context_window: List[str] = []
        self.max_history = max_history
        self.max_context_length = max_context_length
        self.current_context_length = 0
        
        # Follow-up detection patterns
        self.follow_up_patterns = [
            # Step references
            r'(?:step|stage|phase)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)',
            r'(?:the\s+)?(\d+)(?:st|nd|rd|th)\s+(?:step|stage|phase)',
            
            # Tier/level references  
            r'(?:tier|level|grade)\s+(\d+|one|two|three|four|five)',
            r'(?:the\s+)?(\d+)(?:st|nd|rd|th)\s+(?:tier|level|grade)',
            
            # List item references
            r'(?:point|item|option)\s+(\d+|one|two|three|four|five)',
            r'(?:the\s+)?(\d+)(?:st|nd|rd|th)\s+(?:point|item|option)',
            
            # Ordinal references
            r'(?:the\s+)?(first|second|third|fourth|fifth|last|final)',
            r'(?:the\s+)?(\d+)(?:st|nd|rd|th)\s+one',
            
            # Generic references  
            r'(?:that|this|the)\s+(?:step|tier|point|item|option)',
            r'(?:explain|tell me about|elaborate on|expand on)\s+(?:that|this|it)',
        ]
        
        self.number_words = {
            'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
            'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
            'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5,
            'last': -1, 'final': -1
        }

    def add_to_history(self, role: str, content: str) -> None:
        self.conversation_history.append(Message(role, content))
        if len(self.conversation_history) > self.max_history * 2:
            self.conversation_history = self.conversation_history[-self.max_history * 2:]

    def update_context(self, retrieved_docs: List[Any]) -> None:
        self.context_window = []
        self.current_context_length = 0
        
        for doc in retrieved_docs:
            doc_content = doc.page_content if hasattr(doc, 'page_content') else str(doc)
            doc_length = len(doc_content)
            
            if self.current_context_length + doc_length > self.max_context_length:
                remaining = self.max_context_length - self.current_context_length
                if remaining > 100:  # Only add if there's significant space left
                    self.context_window.append(doc_content[:remaining] + "...")
                break
                
            self.context_window.append(doc_content)
            self.current_context_length += doc_length

    def get_formatted_history(self) -> str:
        return "\n".join(
            f"{msg.role.capitalize()}: {msg.content}"
            for msg in self.conversation_history[-self.max_history:]
        )

    def get_context_summary(self) -> str:
        return "\n\n".join(
            f"[Context {i+1}]: {doc}" 
            for i, doc in enumerate(self.context_window)
        )
    
    def clear(self) -> None:
        self.conversation_history = []
        self.context_window = []
        self.current_context_length = 0
    
    # Enhanced follow-up detection methods
    
    def detect_follow_up_question(self, query: str) -> FollowUpInfo:
        """Let the LLM handle context naturally - no hardcoded patterns!"""
        # Only detect explicit numbered references like "step 2", "tier 3"
        query_lower = query.lower()
        numbered_match = re.search(r'\b(?:step|tier|point|item|option)\s*(\d+)\b', query_lower)
        
        if numbered_match:
            ref_number = int(numbered_match.group(1))
            return FollowUpInfo(
                is_follow_up=True,
                reference_type='numbered',
                reference_number=ref_number,
                original_query=query,
                matched_pattern=f'numbered_{ref_number}'
            )
        
        # Let the LLM understand everything else based on conversation history
        return FollowUpInfo(is_follow_up=False, original_query=query)
    
    def extract_structured_answers(self) -> List[StructuredAnswer]:
        """Extract structured answers (steps, tiers, lists) from conversation history."""
        structured_answers = []
        
        for msg in self.conversation_history:
            if msg.role == 'assistant':
                # Detect different types of structured content
                if self._contains_numbered_list(msg.content):
                    items = self._parse_numbered_list(msg.content)
                    if items:
                        answer_type = self._detect_list_type(msg.content)
                        structured_answers.append(StructuredAnswer(
                            content=msg.content,
                            items=items,
                            answer_type=answer_type,
                            timestamp=0  # Could add timestamp to Message if needed
                        ))
        
        return structured_answers
    
    def resolve_follow_up_reference(self, query: str) -> Dict[str, Any]:
        """Resolve references in follow-up questions to specific content."""
        resolution = {
            'resolved': False,
            'referenced_content': None,
            'context_items': [],
            'resolution_confidence': 0.0
        }
        
        follow_up_info = self.detect_follow_up_question(query)
        if not follow_up_info.is_follow_up:
            return resolution
        
        # Only handle explicit numbered references - let LLM handle everything else
        if not self.conversation_history:
            return resolution
            
        # Find the most recent assistant message
        last_assistant_msg = None
        for msg in reversed(self.conversation_history):
            if msg.role == 'assistant':
                last_assistant_msg = msg
                break
        
        if not last_assistant_msg:
            return resolution
        
        # Only process if we have an explicit numbered reference
        if follow_up_info.reference_type == 'numbered' and follow_up_info.reference_number:
            items = self._parse_numbered_list(last_assistant_msg.content)
            if items:
                ref_number = follow_up_info.reference_number
                for item in items:
                    if item['number'] == ref_number:
                        resolution.update({
                            'resolved': True,
                            'referenced_content': item,
                            'context_items': items,
                            'resolution_confidence': 0.95,
                            'source_answer': last_assistant_msg.content,
                            'answer_type': self._detect_list_type(last_assistant_msg.content)
                        })
                        return resolution
        
        return resolution
    
    def build_enhanced_context(self, query: str, documents_context: str = "") -> Dict[str, Any]:
        """Build simple context - let the LLM understand conversation naturally."""
        # Only check for explicit numbered references (step 2, tier 3, etc.)
        follow_up_info = self.detect_follow_up_question(query)
        reference_resolution = None
        
        # Only do special processing for explicit numbered references
        if follow_up_info.is_follow_up and follow_up_info.reference_type == 'numbered':
            reference_resolution = self.resolve_follow_up_reference(query)
        
        enhanced_context = {
            'chat_history': self.get_formatted_history(),
            'documents_context': documents_context,
            'follow_up_info': follow_up_info,
            'reference_resolution': reference_resolution
        }
        
        return enhanced_context
    
    # Helper methods for follow-up detection
    
    def _parse_reference_number(self, ref_text: str) -> Optional[int]:
        """Parse reference number from text."""
        # Try direct number conversion
        if ref_text.isdigit():
            return int(ref_text)
        
        # Try word-to-number conversion
        if ref_text.lower() in self.number_words:
            return self.number_words[ref_text.lower()]
        
        # Extract number from text
        number_match = re.search(r'\d+', ref_text)
        if number_match:
            return int(number_match.group())
        
        return None
    
    def _get_reference_type(self, pattern: str) -> str:
        """Get the type of reference from the pattern."""
        if 'step' in pattern:
            return 'step'
        elif 'tier' in pattern:
            return 'tier'
        elif 'level' in pattern:
            return 'level'
        elif 'point' in pattern:
            return 'point'
        elif 'item' in pattern:
            return 'item'
        else:
            return 'general'
    
    def _contains_numbered_list(self, content: str) -> bool:
        """Check if content contains a numbered list."""
        patterns = [
            r'\d+\.\s+',  # 1. item
            r'\d+\)\s+',  # 1) item
            r'Step\s+\d+',  # Step 1
            r'Tier\s+\d+',  # Tier 1
            r'Level\s+\d+',  # Level 1
        ]
        
        for pattern in patterns:
            if len(re.findall(pattern, content, re.IGNORECASE)) >= 2:
                return True
        return False
    
    def _parse_numbered_list(self, content: str) -> List[Dict[str, Any]]:
        """Parse numbered list items from content."""
        items = []
        
        # Try different numbered list patterns
        patterns = [
            r'(\d+)\.\s+([^\n]+(?:\n(?!\d+\.)[^\n]+)*)',  # 1. item
            r'(\d+)\)\s+([^\n]+(?:\n(?!\d+\))[^\n]+)*)',  # 1) item
            r'Step\s+(\d+):?\s*([^\n]+(?:\n(?!Step\s+\d+)[^\n]+)*)',  # Step 1: content
            r'Tier\s+(\d+):?\s*([^\n]+(?:\n(?!Tier\s+\d+)[^\n]+)*)',  # Tier 1: content
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, content, re.IGNORECASE | re.MULTILINE)
            if matches:
                for match in matches:
                    number = int(match[0])
                    item_content = match[1].strip()
                    
                    # Extract title if present
                    title_match = re.match(r'^([^.!?]*[.!?]?)', item_content)
                    title = title_match.group(1).strip() if title_match else f"Item {number}"
                    
                    items.append({
                        'number': number,
                        'title': title,
                        'content': item_content,
                        'full_text': f"{number}. {item_content}"
                    })
                break
        
        return sorted(items, key=lambda x: x['number'])
    
    def _detect_list_type(self, content: str) -> str:
        """Detect the type of structured list."""
        content_lower = content.lower()
        
        if 'step' in content_lower:
            return 'steps'
        elif 'tier' in content_lower:
            return 'tiers'
        elif 'level' in content_lower:
            return 'levels'
        elif 'point' in content_lower:
            return 'points'
        elif 'reason' in content_lower:
            return 'reasons'
        elif 'benefit' in content_lower:
            return 'benefits'
        elif 'feature' in content_lower:
            return 'features'
        else:
            return 'list'
