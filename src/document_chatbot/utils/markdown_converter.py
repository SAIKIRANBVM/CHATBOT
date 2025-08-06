"""Markdown conversion utilities for document processing."""

import re
from typing import List, Dict, Any
import logging
from markdownify import markdownify as md
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

class MarkdownConverter:
    """Converts various document formats to Markdown while preserving structure."""
    
    def __init__(self):
        self.heading_pattern = re.compile(r'^.*?([A-Z].*?)(?:\.|:|\n|$)')
        self.list_pattern = re.compile(r'^\s*[-•*]\s+|\d+\.\s+')
        
    def convert_to_markdown(self, text: str, metadata: Dict[str, Any] = None) -> str:
        """
        Convert text to Markdown format, preserving structure.
        
        Args:
            text: Raw text content
            metadata: Optional document metadata (e.g., source format)
            
        Returns:
            Markdown formatted text
        """
        try:
            # Clean up the text
            text = self._clean_text(text)
            
            # Detect and convert potential HTML
            if self._looks_like_html(text):
                text = self._convert_html_to_markdown(text)
                return text
            
            # Convert plain text to markdown
            lines = text.split('\n')
            markdown_lines = []
            in_list = False
            
            for line in lines:
                line = line.strip()
                if not line:
                    markdown_lines.append('')
                    in_list = False
                    continue
                
                # Detect and format headings
                if self._looks_like_heading(line):
                    level = self._get_heading_level(line)
                    heading = self.heading_pattern.match(line).group(1)
                    markdown_lines.append(f"{'#' * level} {heading}\n")
                    continue
                
                # Detect and format lists
                if self._looks_like_list_item(line):
                    if not in_list:
                        markdown_lines.append('')
                    markdown_lines.append(line)
                    in_list = True
                    continue
                
                # Regular paragraph text
                if in_list:
                    markdown_lines.append('')
                    in_list = False
                markdown_lines.append(line)
            
            return '\n'.join(markdown_lines)
            
        except Exception as e:
            logger.error(f"Error converting to Markdown: {e}")
            # Return original text if conversion fails
            return text
    
    def _clean_text(self, text: str) -> str:
        """Clean up common text issues."""
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)
        # Fix line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        # Remove null bytes
        text = text.replace('\x00', '')
        return text.strip()
    
    def _looks_like_html(self, text: str) -> bool:
        """Check if text appears to be HTML."""
        return bool(re.search(r'<[a-z]+[^>]*>', text.lower()))
    
    def _convert_html_to_markdown(self, html: str) -> str:
        """Convert HTML to Markdown using markdownify."""
        try:
            # Clean up HTML first
            soup = BeautifulSoup(html, 'html.parser')
            clean_html = str(soup)
            return md(clean_html)
        except Exception as e:
            logger.error(f"HTML to Markdown conversion failed: {e}")
            return html
    
    def _looks_like_heading(self, line: str) -> bool:
        """Check if line appears to be a heading."""
        # Check for common heading patterns
        if len(line) > 100:  # Too long for a heading
            return False
        if re.match(r'^[A-Z][^a-z]*$', line):  # All caps
            return True
        if re.match(r'^(?:Section|Chapter|Part)\s+\d+', line, re.I):
            return True
        if self.heading_pattern.match(line):
            return True
        return False
    
    def _get_heading_level(self, line: str) -> int:
        """Determine appropriate heading level."""
        if re.match(r'^(?:Section|Chapter)\s+\d+', line, re.I):
            return 1
        if re.match(r'^[A-Z][^a-z]*$', line):
            return 2
        return 3
    
    def _looks_like_list_item(self, line: str) -> bool:
        """Check if line appears to be a list item."""
        return bool(self.list_pattern.match(line))