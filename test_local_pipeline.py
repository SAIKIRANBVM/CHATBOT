"""Test script for the local document processing pipeline."""
import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from src.document_chatbot.core.document_processor import DocumentProcessor

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_pdf_processing(pdf_path: Path, collection_name: str = "test_docs"):
    """Test the complete local document processing pipeline with a PDF file."""
    try:
        # Initialize document processor
        logger.info("Initializing document processor...")
        processor = DocumentProcessor(collection_name=collection_name)
        
        # Extract text from PDF
        logger.info(f"Extracting text from {pdf_path}...")
        text = processor.extract_text_from_pdf(pdf_path)
        logger.info(f"Extracted {len(text)} characters")
        
        # Chunk the text
        logger.info("Chunking text...")
        chunks = processor.chunk_text(text, chunk_size=1000, overlap=200)
        logger.info(f"Split into {len(chunks)} chunks")
        
        # Convert chunks to Document objects
        from langchain.schema import Document
        documents = [
            Document(
                page_content=chunk,
                metadata={
                    "source": str(pdf_path.name),
                    "chunk_num": i,
                    "total_chunks": len(chunks)
                }
            )
            for i, chunk in enumerate(chunks)
        ]
        
        # Store documents in Milvus
        logger.info("Storing documents in Milvus...")
        doc_ids = processor.store_documents(documents)
        logger.info(f"Stored {len(doc_ids)} document chunks")
        
        # Get collection stats
        stats = processor.get_collection_stats()
        logger.info(f"Collection stats: {stats}")
        
        # Test similarity search
        test_queries = [
            "What is the main topic of this document?",
            "Can you summarize the key points?",
            "What are the most important concepts?"
        ]
        
        for query in test_queries:
            logger.info(f"\nSearching for: '{query}'")
            results = processor.search_similar(query, k=2)
            
            if not results:
                logger.warning("No results found")
                continue
                
            for i, doc in enumerate(results, 1):
                score = doc.metadata.get('score', 0)
                source = doc.metadata.get('source', 'N/A')
                logger.info(f"\nResult {i} (score: {score:.4f}):")
                logger.info(f"Source: {source}")
                logger.info(f"Content: {doc.page_content[:200]}...\n")
        
        return True
        
    except Exception as e:
        logger.error(f"Error in document processing test: {e}", exc_info=True)
        return False
    finally:
        logger.info("Test completed")

if __name__ == "__main__":
    # Load environment variables
    load_dotenv()
    
    # Test with the PDF file in test_docs
    test_pdf = next(Path("test_docs").glob("*.pdf"), None)
    if not test_pdf:
        logger.error("No PDF files found in test_docs directory")
        exit(1)
        
    logger.info(f"Found PDF file: {test_pdf}")
    
    if not test_pdf.exists():
        logger.error(f"Test PDF not found at {test_pdf.absolute()}")
        logger.info("Please create a 'test_docs' directory and add a 'sample.pdf' file.")
        exit(1)
    
    # Run the test
    success = test_pdf_processing(test_pdf)
    
    if success:
        logger.info("✅ Document processing test completed successfully!")
    else:
        logger.error("❌ Document processing test failed")
