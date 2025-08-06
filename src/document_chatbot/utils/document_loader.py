"""Document loading and processing utilities."""
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple
import logging
import fitz  # PyMuPDF
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredFileLoader,
    UnstructuredExcelLoader,
    CSVLoader,
)
from langchain.schema import Document
import pytesseract
from PIL import Image
import io
import numpy as np
import pandas as pd
import tempfile

logger = logging.getLogger(__name__)

class DocumentLoader:
    """Handles loading of various document types with OCR fallback for image-based PDFs."""
    
    SUPPORTED_EXTENSIONS = {
        '.pdf': 'pdf',
        '.docx': 'docx',
        '.txt': 'text',
        '.md': 'text',
        '.csv': 'csv',
        '.xlsx': 'excel',
        '.xls': 'excel',
    }
    
    @classmethod
    def _extract_text_with_ocr(cls, image_bytes: bytes) -> str:
        """Extract text from image using OCR."""
        try:
            # Import settings to get configurable Tesseract path
            from ..config.settings import settings
            pytesseract.pytesseract.tesseract_cmd = settings.tesseract_path
            image = Image.open(io.BytesIO(image_bytes))
            return pytesseract.image_to_string(image)
        except Exception as e:
            logger.warning(f"OCR failed: {str(e)}")
            return ""
    
    @classmethod
    def _process_pdf_page(cls, page) -> Tuple[str, Dict[str, Any]]:
        """Process a single PDF page with fallback to OCR if no text is found."""
        # Try to extract text normally first
        text = page.get_text()
        
        # If no text or very little text found, try OCR
        if not text.strip() or len(text.strip()) < 50:  # Arbitrary threshold
            logger.info(f"No text found in page {page.number + 1}, attempting OCR...")
            
            # Get page as image
            pix = page.get_pixmap()
            img_bytes = pix.tobytes("png")
            
            # Extract text using OCR
            text = cls._extract_text_with_ocr(img_bytes)
            
            if not text.strip():
                logger.warning(f"No text could be extracted from page {page.number + 1}")
        
        # Get page metadata
        metadata = {
            'source': page.parent.name,
            'page': page.number,
            'total_pages': page.parent.page_count,
        }
        
        return text, metadata
    
    @classmethod
    def _load_pdf_with_ocr_fallback(cls, file_path: Path) -> List[Document]:
        """Load a PDF with OCR fallback for image-based pages."""
        try:
            documents = []
            with fitz.open(file_path) as doc:
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    text, metadata = cls._process_pdf_page(page)
                    
                    # Only add non-empty pages
                    if text.strip():
                        documents.append(Document(
                            page_content=text,
                            metadata=metadata
                        ))
            
            return documents
            
        except Exception as e:
            logger.error(f"Error processing PDF {file_path}: {str(e)}", exc_info=True)
            raise
    
    @classmethod
    def _process_excel_file(cls, file_path: Path) -> List[Document]:
        """Process an Excel file into documents, one per sheet.
        
        Args:
            file_path: Path to the Excel file
            
        Returns:
            List of Document objects, one per sheet
        """
        try:
            # Read all sheets from the Excel file
            excel_file = pd.ExcelFile(file_path)
            documents = []
            
            for sheet_name in excel_file.sheet_names:
                # Read the sheet into a DataFrame
                df = pd.read_excel(excel_file, sheet_name=sheet_name)
                
                # Convert DataFrame to a formatted string
                content = f"Sheet: {sheet_name}\n\n"
                content += df.to_string()
                
                # Create document with metadata
                doc = Document(
                    page_content=content,
                    metadata={
                        'source': str(file_path),
                        'sheet_name': sheet_name,
                        'rows': len(df),
                        'columns': len(df.columns),
                        'file_type': 'excel'
                    }
                )
                documents.append(doc)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error processing Excel file {file_path}: {e}")
            raise

    @classmethod
    def get_loader(cls, file_path: Union[str, Path]):
        """Get the appropriate loader for the given file."""
        file_path = Path(file_path)
        ext = file_path.suffix.lower()
        
        if ext not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {ext}")
            
        file_type = cls.SUPPORTED_EXTENSIONS[ext]
        
        if file_type == 'pdf':
            return PyPDFLoader(str(file_path))
        elif file_type == 'docx':
            return Docx2txtLoader(str(file_path))
        elif file_type == 'csv':
            return CSVLoader(file_path=str(file_path))
        elif file_type == 'excel':
            # For Excel files, we use our custom processor
            return cls._process_excel_file(file_path)
        else:  # text, md, etc.
            return TextLoader(str(file_path), encoding='utf-8')
    
    @classmethod
    def load_document(cls, file_path: Union[str, Path]) -> List[Document]:
        """Load a document from file path."""
        file_path = Path(file_path)
        ext = file_path.suffix.lower()
        
        if ext == '.pdf':
            # Special handling for PDFs with OCR fallback
            return cls._load_pdf_with_ocr_fallback(file_path)
        elif ext in ['.xlsx', '.xls']:
            # Handle Excel files
            return cls._process_excel_file(file_path)
        else:
            # Use the appropriate loader for other file types
            loader = cls.get_loader(file_path)
            if isinstance(loader, list):  # Already a list of documents (from Excel)
                return loader
            return loader.load()
    
    @classmethod
    def load_documents_from_directory(cls, directory: Union[str, Path], 
                                    recursive: bool = False) -> List[Document]:
        """Load all supported documents from a directory."""
        directory = Path(directory)
        if not directory.is_dir():
            raise ValueError(f"{directory} is not a valid directory")
            
        pattern = "**/*" if recursive else "*"
        all_docs = []
        
        for ext in cls.SUPPORTED_EXTENSIONS:
            for file_path in directory.glob(f"{pattern}{ext}"):
                try:
                    logger.info(f"Processing file: {file_path}")
                    docs = cls.load_document(file_path)
                    all_docs.extend(docs)
                    logger.info(f"Successfully processed {len(docs)} chunks from {file_path}")
                except Exception as e:
                    logger.error(f"Error processing {file_path}: {str(e)}", exc_info=True)
                    continue
        
        return all_docs
