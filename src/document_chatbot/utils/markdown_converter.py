"""Enhanced Markdown conversion utilities for document processing."""

import re
from typing import List, Dict, Any, Optional
import logging

# Optional imports for enhanced functionality
try:
    from markdownify import markdownify as md # type: ignore
    from bs4 import BeautifulSoup # type: ignore
    MARKDOWN_LIBS_AVAILABLE = True
except ImportError:
    MARKDOWN_LIBS_AVAILABLE = False
    logging.Logger.warning("markdownify and/or beautifulsoup4 not available. Basic conversion only.")

logger = logging.getLogger(__name__)

class MarkdownConverter:
    """Enhanced converter for various document formats to Markdown while preserving structure."""
    
    def __init__(self):
        self.heading_pattern = re.compile(r'^.*?([A-Z].*?)(?:\.|:|\n|$)')
        self.list_pattern = re.compile(r'^\s*[-•*]\s+|\d+\.\s+')
        
        # File type specific patterns
        self.table_pattern = re.compile(r'(\S+\s+\S+\s+\S+.*)', re.MULTILINE)
        self.formula_pattern = re.compile(r'[=≈≠±∑∏∫√π]|[0-9]+\s*[x×]\s*[0-9]+')
        
        # Enhanced patterns for different file types
        self.file_type_handlers = {
            'pdf': self._handle_pdf_content,
            'docx': self._handle_docx_content,
            'doc': self._handle_doc_content,
            'txt': self._handle_txt_content,
            'html': self._handle_html_content,
            'xlsx': self._handle_excel_content,
            'xls': self._handle_excel_content,
            'csv': self._handle_csv_content
        }
        
    def convert_to_markdown(self, text: str, metadata: Dict[str, Any] = None) -> str:
        """
        Enhanced conversion to Markdown format with file-type specific handling.
        
        Args:
            text: Raw text content
            metadata: Document metadata (file_type, source, etc.)
            
        Returns:
            Markdown formatted text with preserved structure
        """
        try:
            metadata = metadata or {}
            
            # Determine file type from metadata
            file_type = self._get_file_type(metadata)
            logger.info(f"Converting {file_type} content to Markdown")
            
            # Clean up the text first
            text = self._clean_text(text)
            
            # Apply file-type specific handling
            if file_type in self.file_type_handlers:
                text = self.file_type_handlers[file_type](text, metadata)
            
            # Detect and convert HTML content
            if self._looks_like_html(text):
                return self._convert_html_to_markdown(text)
            
            # Enhanced markdown conversion with structure preservation
            markdown_content = self._convert_to_structured_markdown(text)
            
            # Add metadata header if significant information exists
            if metadata and self._should_add_metadata_header(metadata):
                metadata_header = self._create_metadata_header(metadata)
                markdown_content = f"{metadata_header}\n\n{markdown_content}"
            
            return markdown_content
            
        except Exception as e:
            logger.error(f"Error converting to Markdown: {e}")
            # Return original text if conversion fails
            return text
    
    def _get_file_type(self, metadata: Dict[str, Any]) -> str:
        """Extract file type from metadata."""
        # Try different metadata keys
        file_type = metadata.get('file_type', '').lower()
        if not file_type and 'source' in metadata:
            source = metadata['source']
            if '.' in source:
                file_type = source.split('.')[-1].lower()
        return file_type or 'txt'
    
    def _convert_to_structured_markdown(self, text: str) -> str:
        """Convert text to structured markdown with enhanced formatting."""
        lines = text.split('\n')
        markdown_lines = []
        in_list = False
        in_table = False
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                markdown_lines.append('')
                in_list = False
                in_table = False
                continue
            
            # Handle tables
            if self._looks_like_table_row(line, lines, i):
                if not in_table:
                    # Start of table - add header if this looks like a header row
                    markdown_lines.append('')
                    markdown_lines.append(self._format_table_row(line))
                    # Add separator row
                    cols = len(line.split())
                    separator = '|' + '---|' * cols
                    markdown_lines.append(separator)
                    in_table = True
                else:
                    markdown_lines.append(self._format_table_row(line))
                continue
            else:
                in_table = False
            
            # Handle formulas
            if self._contains_formula(line):
                markdown_lines.append(f"**Formula:** `{line}`")
                continue
            
            # Handle headings
            if self._looks_like_heading(line):
                level = self._get_heading_level(line)
                if self.heading_pattern.match(line):
                    heading = self.heading_pattern.match(line).group(1)
                else:
                    heading = line
                markdown_lines.append(f"{'#' * level} {heading}")
                continue
            
            # Handle lists
            if self._looks_like_list_item(line):
                if not in_list:
                    markdown_lines.append('')
                # Convert to markdown list format
                if line.startswith(('- ', '• ', '* ')):
                    markdown_lines.append(line)
                elif re.match(r'^\d+\.', line):
                    markdown_lines.append(line)
                else:
                    markdown_lines.append(f"- {line}")
                in_list = True
                continue
            
            # Regular paragraph
            if in_list:
                markdown_lines.append('')
                in_list = False
            markdown_lines.append(line)
        
        return '\n'.join(markdown_lines)
    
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
    
    # === FILE TYPE SPECIFIC HANDLERS ===
    
    def _handle_pdf_content(self, text: str, metadata: Dict[str, Any]) -> str:
        """Handle PDF-specific content formatting."""
        # PDFs often have broken line formatting
        # Fix common PDF text extraction issues
        text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)  # Fix hyphenated words across lines
        text = re.sub(r'\n(?=[a-z])', ' ', text)  # Join lines that don't end sentences
        return text
    
    def _handle_docx_content(self, text: str, metadata: Dict[str, Any]) -> str:
        """Handle DOCX-specific content formatting."""
        # DOCX usually preserves structure better
        # But may have extra formatting marks
        text = re.sub(r'\x07', '', text)  # Remove bell characters
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', '', text)  # Remove control chars
        return text
    
    def _handle_doc_content(self, text: str, metadata: Dict[str, Any]) -> str:
        """Handle DOC-specific content formatting."""
        return self._handle_docx_content(text, metadata)  # Similar to DOCX
    
    def _handle_txt_content(self, text: str, metadata: Dict[str, Any]) -> str:
        """Handle plain text content."""
        return text  # No special handling needed
    
    def _handle_html_content(self, text: str, metadata: Dict[str, Any]) -> str:
        """Handle HTML content - convert to markdown."""
        if MARKDOWN_LIBS_AVAILABLE:
            return self._convert_html_to_markdown(text)
        return text
    
    def _handle_excel_content(self, text: str, metadata: Dict[str, Any]) -> str:
        """Handle Excel content - format as tables."""
        # Excel content is often tab or comma separated
        lines = text.split('\n')
        table_lines = []
        
        for line in lines:
            if '\t' in line or ',' in line:
                # Convert to markdown table
                cells = line.split('\t') if '\t' in line else line.split(',')
                table_row = '| ' + ' | '.join(cell.strip() for cell in cells) + ' |'
                table_lines.append(table_row)
            else:
                table_lines.append(line)
        
        return '\n'.join(table_lines)
    
    def _handle_csv_content(self, text: str, metadata: Dict[str, Any]) -> str:
        """Handle CSV content - format as markdown table."""
        return self._handle_excel_content(text, metadata)
    
    # === ENHANCED DETECTION METHODS ===
    
    def _looks_like_table_row(self, line: str, all_lines: List[str], index: int) -> bool:
        """Detect if line is part of a table."""
        # Check for multiple columns separated by whitespace or delimiters
        if '\t' in line or '|' in line:
            return True
        
        # Check for aligned columns (3+ words with consistent spacing)
        words = line.split()
        if len(words) >= 3:
            # Check if next/previous lines have similar structure
            similar_structure_count = 0
            for i in range(max(0, index-2), min(len(all_lines), index+3)):
                if i != index and len(all_lines[i].split()) >= 3:
                    similar_structure_count += 1
            return similar_structure_count >= 2
        
        return False
    
    def _format_table_row(self, line: str) -> str:
        """Format a line as a markdown table row."""
        if '|' in line:
            return line if line.startswith('|') else f"|{line}|"
        elif '\t' in line:
            cells = line.split('\t')
            return '| ' + ' | '.join(cell.strip() for cell in cells) + ' |'
        else:
            # Space-separated columns
            words = line.split()
            return '| ' + ' | '.join(words) + ' |'
    
    def _contains_formula(self, line: str) -> bool:
        """Check if line contains mathematical formulas."""
        return bool(self.formula_pattern.search(line))
    
    def _should_add_metadata_header(self, metadata: Dict[str, Any]) -> bool:
        """Determine if metadata header should be added."""
        important_keys = ['title', 'author', 'date', 'source', 'file_type']
        return any(key in metadata and metadata[key] for key in important_keys)
    
    def _create_metadata_header(self, metadata: Dict[str, Any]) -> str:
        """Create a markdown metadata header."""
        header_parts = []
        
        if 'title' in metadata:
            header_parts.append(f"# {metadata['title']}")
        
        if 'author' in metadata:
            header_parts.append(f"**Author:** {metadata['author']}")
        
        if 'date' in metadata:
            header_parts.append(f"**Date:** {metadata['date']}")
            
        if 'source' in metadata:
            header_parts.append(f"**Source:** {metadata['source']}")
        
        return '\n'.join(header_parts) if header_parts else ""