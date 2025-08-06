"""Text splitting utilities for document chunking."""
from typing import List, Optional, Dict, Any, Union
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import logging
from ..config.settings import settings

logger = logging.getLogger(__name__)

class DocumentSplitter:
    """Handles splitting of documents into chunks with improved reliability."""
    
    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[List[str]] = None
    ):
        """Initialize the document splitter with improved defaults.
        
        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to use for splitting text
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        
        # More robust default separators
        self.separators = separators or [
            "\n\n",  # Double newlines (paragraphs)
            "\n",    # Single newlines
            ". ",     # Period followed by space (sentence boundaries)
            "? ",     # Question mark followed by space
            "! ",     # Exclamation mark followed by space
            " ",      # Space
            "",       # No separator (fallback to character split)
        ]
        
        logger.info(f"Initializing DocumentSplitter with chunk_size={self.chunk_size}, "
                  f"chunk_overlap={self.chunk_overlap}")
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
        )
    
    def split_documents(
        self, 
        documents: List[Document], 
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """Split documents into chunks with improved error handling and logging.
        
        Args:
            documents: List of documents to split
            metadata: Additional metadata to add to each chunk
            
        Returns:
            List of document chunks
        """
        if not documents:
            logger.warning("No documents provided to split")
            return []
            
        logger.info(f"Splitting {len(documents)} documents with chunk_size={self.chunk_size}, "
                  f"chunk_overlap={self.chunk_overlap}")
        
        try:
            # Ensure we have valid documents with content
            valid_docs = []
            for doc in documents:
                if not doc.page_content or not isinstance(doc.page_content, str):
                    logger.warning(f"Skipping document with invalid content: {doc}")
                    continue
                valid_docs.append(doc)
            
            if not valid_docs:
                logger.error("No valid documents with page_content found")
                return []
                
            # Split the documents
            chunks = self.text_splitter.split_documents(valid_docs)
            
            # Add metadata if provided
            if metadata:
                for chunk in chunks:
                    chunk.metadata.update(metadata)
            
            logger.info(f"Successfully split into {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error splitting documents: {str(e)}", exc_info=True)
            # Fallback to simple splitting if recursive splitting fails
            return self._fallback_split(documents, metadata)
    
    def _fallback_split(
        self,
        documents: List[Document],
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """Fallback splitting method if the main splitter fails."""
        logger.warning("Using fallback document splitting method")
        
        chunks = []
        for doc in documents:
            if not doc.page_content:
                continue
                
            # Simple character-based splitting as fallback
            content = doc.page_content
            for i in range(0, len(content), self.chunk_size - self.chunk_overlap):
                chunk_content = content[i:i + self.chunk_size]
                chunk_metadata = doc.metadata.copy()
                if metadata:
                    chunk_metadata.update(metadata)
                chunks.append(Document(
                    page_content=chunk_content,
                    metadata=chunk_metadata
                ))
        
        logger.info(f"Fallback split produced {len(chunks)} chunks")
        return chunks
    
    def split_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Document]:
        """Split a single text into document chunks.
        
        Args:
            text: Text to split
            metadata: Metadata to add to each chunk
            
        Returns:
            List of document chunks
        """
        if not text or not isinstance(text, str):
            logger.warning("Invalid text provided for splitting")
            return []
            
        doc = Document(page_content=text, metadata=metadata or {})
        return self.split_documents([doc])
