"""Semantic chunking utilities for intelligent document splitting."""
from typing import List, Optional, Dict, Any, Tuple
import logging
import numpy as np
from langchain.schema import Document
from ..config.settings import settings

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    SEMANTIC_CHUNKING_AVAILABLE = True
except ImportError:
    logger.warning("sentence-transformers or sklearn not available, falling back to basic chunking")
    SEMANTIC_CHUNKING_AVAILABLE = False
    
    class SentenceTransformer:
        def __init__(self, *args, **kwargs):
            pass
        def encode(self, *args, **kwargs):
            return []


class SemanticChunker:
    """Creates semantically coherent chunks using sentence embeddings."""
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        min_chunk_size: int = 100,
        max_chunk_size: int = 1500,
        similarity_threshold: float = 0.75,
        sentence_split_regex: str = r'[.!?]+(?:\s+|$)',
        enabled: bool = True
    ):
        """Initialize the semantic chunker.
        
        Args:
            model_name: Sentence transformer model for embeddings
            min_chunk_size: Minimum chunk size in characters
            max_chunk_size: Maximum chunk size in characters
            similarity_threshold: Similarity threshold for grouping sentences
            sentence_split_regex: Regex pattern for splitting sentences
            enabled: Whether semantic chunking is enabled
        """
        self.model_name = model_name
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.similarity_threshold = similarity_threshold
        self.sentence_split_regex = sentence_split_regex
        self.enabled = enabled and SEMANTIC_CHUNKING_AVAILABLE
        
        if self.enabled:
            try:
                self.model = SentenceTransformer(model_name)
                logger.info(f"Initialized semantic chunker with model: {model_name}")
            except Exception as e:
                logger.error(f"Failed to initialize semantic chunker: {e}")
                self.enabled = False
        else:
            self.model = None
            logger.info("Semantic chunking disabled, using fallback")
    
    def split_text_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using regex."""
        import re
        
        # Split by sentence-ending punctuation
        sentences = re.split(self.sentence_split_regex, text)
        
        # Clean and filter sentences
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and len(sentence) > 10:  # Filter very short sentences
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences
    
    def calculate_sentence_embeddings(self, sentences: List[str]) -> np.ndarray:
        """Calculate embeddings for sentences."""
        if not self.enabled or not sentences:
            return np.array([])
        
        try:
            embeddings = self.model.encode(sentences, convert_to_numpy=True)
            return embeddings
        except Exception as e:
            logger.error(f"Error calculating embeddings: {e}")
            return np.array([])
    
    def group_sentences_by_similarity(
        self, 
        sentences: List[str], 
        embeddings: np.ndarray
    ) -> List[List[int]]:
        """Group sentences into semantically similar clusters."""
        if not self.enabled or len(sentences) == 0 or embeddings.size == 0:
            # Fallback: group by approximate character limit
            groups = []
            current_group = []
            current_length = 0
            
            for i, sentence in enumerate(sentences):
                sentence_length = len(sentence)
                if current_length + sentence_length > self.max_chunk_size and current_group:
                    groups.append(current_group)
                    current_group = [i]
                    current_length = sentence_length
                else:
                    current_group.append(i)
                    current_length += sentence_length
            
            if current_group:
                groups.append(current_group)
            
            return groups
        
        try:
            # Calculate similarity matrix
            similarity_matrix = cosine_similarity(embeddings)
            
            # Group sentences using similarity threshold
            groups = []
            used_sentences = set()
            
            for i, sentence in enumerate(sentences):
                if i in used_sentences:
                    continue
                
                current_group = [i]
                current_length = len(sentence)
                used_sentences.add(i)
                
                # Find similar sentences to add to this group
                for j in range(i + 1, len(sentences)):
                    if j in used_sentences:
                        continue
                    
                    # Check if sentence is similar enough and within size limits
                    similarity = similarity_matrix[i][j]
                    sentence_length = len(sentences[j])
                    
                    if (similarity >= self.similarity_threshold and 
                        current_length + sentence_length <= self.max_chunk_size):
                        current_group.append(j)
                        current_length += sentence_length
                        used_sentences.add(j)
                
                groups.append(current_group)
            
            return groups
            
        except Exception as e:
            logger.error(f"Error grouping sentences: {e}")
            # Fallback to simple grouping
            return self.group_sentences_by_similarity(sentences, np.array([]))
    
    def create_chunks_from_groups(
        self, 
        sentences: List[str], 
        groups: List[List[int]]
    ) -> List[str]:
        """Create text chunks from sentence groups."""
        chunks = []
        
        for group in groups:
            if not group:
                continue
            
            # Combine sentences in the group
            chunk_sentences = [sentences[i] for i in group]
            chunk_text = ". ".join(chunk_sentences)
            
            # Ensure chunk meets minimum size requirements
            if len(chunk_text) >= self.min_chunk_size:
                chunks.append(chunk_text)
            elif chunks:
                # Merge with previous chunk if too small
                chunks[-1] += ". " + chunk_text
            else:
                # Keep even if too small (first chunk)
                chunks.append(chunk_text)
        
        return chunks
    
    def split_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Document]:
        """Split text into semantic chunks.
        
        Args:
            text: Text to split
            metadata: Metadata to add to each chunk
            
        Returns:
            List of document chunks
        """
        if not text or not isinstance(text, str):
            logger.warning("Invalid text provided for semantic chunking")
            return []
        
        try:
            # Step 1: Split into sentences
            sentences = self.split_text_into_sentences(text)
            if not sentences:
                return []
            
            logger.debug(f"Split text into {len(sentences)} sentences")
            
            # Step 2: Calculate embeddings
            embeddings = self.calculate_sentence_embeddings(sentences)
            
            # Step 3: Group by similarity
            groups = self.group_sentences_by_similarity(sentences, embeddings)
            
            logger.debug(f"Created {len(groups)} semantic groups")
            
            # Step 4: Create chunks
            chunk_texts = self.create_chunks_from_groups(sentences, groups)
            
            # Step 5: Convert to Document objects
            documents = []
            for i, chunk_text in enumerate(chunk_texts):
                chunk_metadata = {
                    "chunk_id": i,
                    "chunk_type": "semantic",
                    "chunk_size": len(chunk_text),
                    "sentence_count": len([s for s in sentences if s in chunk_text]),
                    **(metadata or {})
                }
                
                documents.append(Document(
                    page_content=chunk_text,
                    metadata=chunk_metadata
                ))
            
            logger.info(f"Created {len(documents)} semantic chunks from text")
            return documents
            
        except Exception as e:
            logger.error(f"Error in semantic chunking: {e}")
            # Fallback to simple chunking
            return self._fallback_chunking(text, metadata)
    
    def split_documents(
        self, 
        documents: List[Document], 
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """Split multiple documents into semantic chunks.
        
        Args:
            documents: List of documents to split
            metadata: Additional metadata to add to each chunk
            
        Returns:
            List of document chunks
        """
        if not documents:
            logger.warning("No documents provided for semantic chunking")
            return []
        
        all_chunks = []
        
        for doc in documents:
            if not doc.page_content:
                logger.warning(f"Skipping document with empty content: {doc}")
                continue
            
            # Combine original metadata with new metadata
            combined_metadata = {**doc.metadata}
            if metadata:
                combined_metadata.update(metadata)
            
            # Split this document
            chunks = self.split_text(doc.page_content, combined_metadata)
            all_chunks.extend(chunks)
        
        logger.info(f"Split {len(documents)} documents into {len(all_chunks)} semantic chunks")
        return all_chunks
    
    def _fallback_chunking(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Document]:
        """Fallback to simple character-based chunking."""
        logger.info("Using fallback character-based chunking")
        
        chunks = []
        chunk_size = self.max_chunk_size
        overlap = min(200, chunk_size // 4)  # 25% overlap
        
        for i in range(0, len(text), chunk_size - overlap):
            chunk_text = text[i:i + chunk_size].strip()
            if chunk_text:
                chunk_metadata = {
                    "chunk_id": len(chunks),
                    "chunk_type": "character",
                    "chunk_size": len(chunk_text),
                    **(metadata or {})
                }
                
                chunks.append(Document(
                    page_content=chunk_text,
                    metadata=chunk_metadata
                ))
        
        return chunks


class HybridChunker:
    """Combines semantic and structural chunking strategies."""
    
    def __init__(
        self,
        semantic_model: str = "all-MiniLM-L6-v2",
        max_chunk_size: int = 1500,
        use_structural_hints: bool = True
    ):
        """Initialize hybrid chunker.
        
        Args:
            semantic_model: Model for semantic chunking
            max_chunk_size: Maximum chunk size
            use_structural_hints: Whether to use document structure (headers, etc.)
        """
        self.semantic_chunker = SemanticChunker(
            model_name=semantic_model,
            max_chunk_size=max_chunk_size
        )
        self.use_structural_hints = use_structural_hints
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents using hybrid approach."""
        if self.use_structural_hints:
            return self._split_with_structure(documents)
        else:
            return self.semantic_chunker.split_documents(documents)
    
    def _split_with_structure(self, documents: List[Document]) -> List[Document]:
        """Split documents considering structure (headers, paragraphs, etc.)."""
        all_chunks = []
        
        for doc in documents:
            text = doc.page_content
            
            # First, try to split by structural elements
            structural_sections = self._identify_sections(text)
            
            if len(structural_sections) > 1:
                # Process each section separately
                for section_text in structural_sections:
                    if len(section_text.strip()) > 50:  # Skip very short sections
                        section_chunks = self.semantic_chunker.split_text(
                            section_text, doc.metadata
                        )
                        all_chunks.extend(section_chunks)
            else:
                # No clear structure, use semantic chunking on entire document
                chunks = self.semantic_chunker.split_text(text, doc.metadata)
                all_chunks.extend(chunks)
        
        return all_chunks
    
    def _identify_sections(self, text: str) -> List[str]:
        """Identify document sections based on structural hints."""
        import re
        
        # Look for headers (lines that start with #, or are in ALL CAPS, etc.)
        lines = text.split('\n')
        sections = []
        current_section = []
        
        for line in lines:
            line = line.strip()
            
            # Check if this looks like a header
            if (line and (
                line.startswith('#') or  # Markdown header
                (len(line) < 100 and line.isupper()) or  # ALL CAPS header
                re.match(r'^\d+\.', line) or  # Numbered section
                line.endswith(':') and len(line) < 100  # Colon-ended header
            )):
                # Start new section
                if current_section:
                    sections.append('\n'.join(current_section))
                    current_section = [line]
                else:
                    current_section.append(line)
            else:
                current_section.append(line)
        
        # Add final section
        if current_section:
            sections.append('\n'.join(current_section))
        
        # If we only found one section, return the original text
        if len(sections) <= 1:
            return [text]
        
        return sections 