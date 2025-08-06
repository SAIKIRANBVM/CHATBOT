from typing import List, Dict, Any, Optional
from dataclasses import dataclass

@dataclass
class Source:
    content: str
    metadata: Dict[str, Any]
    score: Optional[float] = None

class ResponseFormatter:
    @staticmethod
    def format_with_sources(
        response_text: str, 
        sources: List[Any], 
        confidence: int,
        include_sources: bool = False,  # Changed default to False
        include_confidence: bool = False  # Changed default to False
    ) -> str:
        """Format the response in a clean, chat-like format with optional sources and confidence.
        
        Args:
            response_text: The main response text from the LLM
            sources: List of source documents with metadata
            confidence: Confidence score (0-100)
            include_sources: Whether to include source citations
            include_confidence: Whether to include confidence score
            
        Returns:
            Formatted response string
        """
        # Clean up the response text
        response = response_text.strip()
        
        # For a clean ChatGPT-like experience, just return the response
        # unless sources or confidence are explicitly requested
        if not include_sources and not include_confidence:
            return response
        
        # If the response already contains source markers, return as is
        if "Sources:" in response:
            return response
            
        # Add confidence if requested and not already present
        if include_confidence and "Confidence:" not in response:
            response += f"\n\nConfidence: {confidence}%"
        
        # Add sources if requested and not already present
        if include_sources and sources and "Sources:" not in response:
            unique_sources = set()
            source_list = []
            
            for source in sources:
                if hasattr(source, 'metadata'):
                    source_text = source.metadata.get('source', 'Unknown Source')
                    page = source.metadata.get('page')
                    
                    # Clean up source text (remove path, keep filename)
                    if '/' in source_text:
                        source_text = source_text.split('/')[-1]
                    if '\\' in source_text:
                        source_text = source_text.split('\\')[-1]
                    
                    source_id = f"{source_text}:{page}"
                    if source_id not in unique_sources:
                        unique_sources.add(source_id)
                        citation = source_text
                        if page is not None:
                            citation += f" (Page {page})"
                        source_list.append(citation)
            
            if source_list:
                response += "\n\nSources:"
                for i, source in enumerate(source_list, 1):
                    response += f"\n[{i}] {source}"
        
        return response.strip()

    @staticmethod
    def calculate_confidence(similarity_scores: List[float]) -> int:
        """Calculate confidence score from similarity scores.
        
        Args:
            similarity_scores: List of similarity scores (0-1)
            
        Returns:
            Confidence percentage (0-100)
        """
        if not similarity_scores:
            return 0
            
        # Use the highest similarity score as base confidence
        max_similarity = max(similarity_scores)
        
        # Apply non-linear scaling to make lower scores more distinct
        if max_similarity > 0.9:
            confidence = 90 + (max_similarity - 0.9) * 100
        elif max_similarity > 0.7:
            confidence = 70 + (max_similarity - 0.7) * 100
        else:
            confidence = max_similarity * 100
            
        return min(100, int(confidence))
    
    @staticmethod
    def _get_confidence_text(score: int) -> str:
        """Get human-readable confidence level."""
        if score >= 90:
            return "Very High Confidence"
        elif score >= 75:
            return "High Confidence"
        elif score >= 50:
            return "Moderate Confidence"
        elif score >= 25:
            return "Low Confidence"
        return "Very Low Confidence"
