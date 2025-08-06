"""Test script for document ingestion and text splitting with multiple file formats."""
import os
import logging
import tempfile
from pathlib import Path
from typing import Dict, Any, List
from fpdf import FPDF
from docx import Document as DocxDocument
from src.document_chatbot.utils.document_loader import DocumentLoader
from src.document_chatbot.utils.text_splitter import DocumentSplitter

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class TestDocumentGenerator:
    """Helper class to generate test documents in different formats."""
    
    @staticmethod
    def create_text_file(file_path: Path, content: str) -> None:
        """Create a text file with given content."""
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
    
    @staticmethod
    def create_pdf_file(file_path: Path, content: str) -> None:
        """Create a PDF file with given content."""
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        # Split content into lines that fit PDF width
        lines = content.split('\n')
        for line in lines:
            pdf.multi_cell(0, 10, txt=line, align='L')
        pdf.output(str(file_path))
    
    @staticmethod
    def create_docx_file(file_path: Path, content: str) -> None:
        """Create a DOCX file with given content."""
        doc = DocxDocument()
        for paragraph in content.split('\n\n'):
            doc.add_paragraph(paragraph)
        doc.save(str(file_path))

def test_document_ingestion(test_dir: Path, file_extension: str, content: str) -> bool:
    """Test document loading for a specific file type."""
    test_file = test_dir / f"test_document{file_extension}"
    
    try:
        # Create test file
        if file_extension == '.txt':
            TestDocumentGenerator.create_text_file(test_file, content)
        elif file_extension == '.pdf':
            TestDocumentGenerator.create_pdf_file(test_file, content)
        elif file_extension == '.docx':
            TestDocumentGenerator.create_docx_file(test_file, content)
        else:
            raise ValueError(f"Unsupported file extension: {file_extension}")
        
        logger.info(f"\n{'='*50}")
        logger.info(f"Testing {file_extension.upper()} file: {test_file}")
        logger.info(f"File size: {test_file.stat().st_size} bytes")
        
        # Test document loading
        logger.info("Testing document loading...")
        documents = DocumentLoader.load_document(test_file)
        logger.info(f"Loaded {len(documents)} document(s)")
        
        for i, doc in enumerate(documents[:3]):  # Show first 3 pages if multi-page
            preview = doc.page_content.replace('\n', ' ').strip()
            logger.info(f"Document {i+1} preview: {preview[:100]}...")
        
        # Test text splitting
        logger.info("\nTesting text splitting...")
        splitter = DocumentSplitter(chunk_size=100, chunk_overlap=20)
        chunks = splitter.split_documents(documents)
        
        logger.info(f"Split into {len(chunks)} chunks")
        for i, chunk in enumerate(chunks[:3]):  # Show first 3 chunks
            preview = chunk.page_content.replace('\n', ' ').strip()
            logger.info(f"Chunk {i+1} ({len(chunk.page_content)} chars): {preview[:80]}...")
        
        return True
        
    except Exception as e:
        logger.error(f"Error testing {file_extension} file: {e}", exc_info=True)
        return False
    finally:
        # Clean up test file
        if test_file.exists():
            test_file.unlink()

if __name__ == "__main__":
    # Test content with multiple paragraphs and special characters
    test_content = """Document Title

This is a test document with multiple paragraphs.

It includes different sections to test the document loading and text splitting functionality.

Special characters: !@#$%^&*()_+{}[]|\\:;"'<>,.?/~`

Let's see how well our system handles various document formats!"""
    
    # Create a temporary directory for test files
    with tempfile.TemporaryDirectory() as temp_dir:
        test_dir = Path(temp_dir)
        
        # Test different file formats
        formats_to_test = ['.txt', '.pdf', '.docx']
        results = {}
        
        for fmt in formats_to_test:
            results[fmt] = test_document_ingestion(test_dir, fmt, test_content)
    
    # Print summary
    logger.info("\n" + "="*50)
    logger.info("TEST SUMMARY")
    logger.info("="*50)
    
    all_passed = all(results.values())
    for fmt, success in results.items():
        status = "✅ PASSED" if success else "❌ FAILED"
        logger.info(f"{fmt.upper()}: {status}")
    
    if all_passed:
        logger.info("\n✅ All document format tests completed successfully!")
    else:
        failed = [fmt for fmt, success in results.items() if not success]
        logger.error(f"\n❌ Some tests failed: {', '.join(f.upper() for f in failed)}")
