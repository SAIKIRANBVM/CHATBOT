"""Enhanced document loader supporting multiple file types with robust processing."""
import os
import json
import logging
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path
from dataclasses import dataclass
import tempfile

# Import with fallback for LangChain
try:
    from langchain.schema import Document  # type: ignore
except ImportError:
    try:
        from langchain_core.documents import Document  # type: ignore
    except ImportError:
        # Fallback Document class if LangChain not available
        class Document:
            def __init__(self, page_content: str, metadata: dict = None):
                self.page_content = page_content
                self.metadata = metadata or {}

logger = logging.getLogger(__name__)

# Import libraries with fallbacks
try:
    import pandas as pd  # type: ignore
    PANDAS_AVAILABLE = True
except ImportError:
    logger.warning("pandas not available - Excel/CSV support limited")
    PANDAS_AVAILABLE = False
    pd = None

try:
    import fitz  # type: ignore # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    try:
        import PyMuPDF as fitz # type: ignore
        PYMUPDF_AVAILABLE = True
    except ImportError:
        logger.warning("PyMuPDF not available - PDF support limited")
        PYMUPDF_AVAILABLE = False
        fitz = None

try:
    from docx import Document as DocxDocument # type: ignore
    DOCX_AVAILABLE = True
except ImportError:
    logger.warning("python-docx not available - Word support limited")
    DOCX_AVAILABLE = False

try:
    import pytesseract # type: ignore
    from PIL import Image # type: ignore
    OCR_AVAILABLE = True
except ImportError:
    logger.warning("OCR dependencies not available")
    OCR_AVAILABLE = False


@dataclass
class FileMetadata:
    """Metadata for processed files."""
    filename: str
    file_type: str
    file_size: int
    processing_time: float
    chunk_count: int
    error_message: Optional[str] = None
    additional_info: Optional[Dict[str, Any]] = None


class EnhancedDocumentLoader:
    """Enhanced document loader supporting multiple file types."""
    
    SUPPORTED_EXTENSIONS = {
        # Text formats
        '.txt': 'text',
        '.md': 'markdown',
        '.log': 'text',
        
        # PDF
        '.pdf': 'pdf',
        
        # Microsoft Office
        '.docx': 'word',
        '.doc': 'word',
        '.xlsx': 'excel',
        '.xls': 'excel',
        
        # Data formats
        '.csv': 'csv',
        '.json': 'json',
        '.jsonl': 'jsonl',
        '.tsv': 'tsv',
        
        # Web formats
        '.html': 'html',
        '.htm': 'html',
        '.xml': 'xml'
    }
    
    def __init__(
        self,
        chunk_size: int = 1000,
        preserve_tables: bool = True,
        include_metadata: bool = True,
        max_file_size_mb: int = 100,
        convert_to_markdown: bool = True
    ):
        """Initialize the enhanced document loader with Markdown conversion.
        
        Args:
            chunk_size: Maximum size for text chunks
            preserve_tables: Whether to preserve table structure in tabular data
            include_metadata: Whether to include rich metadata
            max_file_size_mb: Maximum file size to process (in MB)
            convert_to_markdown: Whether to automatically convert all documents to Markdown
        """
        self.chunk_size = chunk_size
        self.preserve_tables = preserve_tables
        self.include_metadata = include_metadata
        self.max_file_size_mb = max_file_size_mb
        self.convert_to_markdown = convert_to_markdown
        
        # Initialize Markdown converter if enabled
        if self.convert_to_markdown:
            try:
                from .markdown_converter import MarkdownConverter
                self.markdown_converter = MarkdownConverter()
                logger.info("✅ Markdown converter enabled for automatic document conversion")
            except ImportError as e:
                logger.warning(f"Could not initialize MarkdownConverter: {e}. Disabling markdown conversion.")
                self.convert_to_markdown = False
                self.markdown_converter = None
        else:
            self.markdown_converter = None
            logger.info("❌ Markdown conversion disabled")
        
        logger.info(f"Initialized EnhancedDocumentLoader with chunk_size={chunk_size}, markdown_conversion={convert_to_markdown}")
    
    def load_document(self, file_path: Union[str, Path]) -> Tuple[List[Document], FileMetadata]:
        """Load a document from file with comprehensive error handling.
        
        Args:
            file_path: Path to the file to load
            
        Returns:
            Tuple of (documents list, file metadata)
        """
        import time
        start_time = time.time()
        
        file_path = Path(file_path)
        
        if not file_path.exists():
            error_msg = f"File not found: {file_path}"
            logger.error(error_msg)
            return [], FileMetadata(
                filename=file_path.name,
                file_type="unknown",
                file_size=0,
                processing_time=0,
                chunk_count=0,
                error_message=error_msg
            )
        
        # Check file size
        file_size = file_path.stat().st_size
        if file_size > self.max_file_size_mb * 1024 * 1024:
            error_msg = f"File too large: {file_size / (1024*1024):.1f}MB > {self.max_file_size_mb}MB"
            logger.error(error_msg)
            return [], FileMetadata(
                filename=file_path.name,
                file_type="oversized",
                file_size=file_size,
                processing_time=0,
                chunk_count=0,
                error_message=error_msg
            )
        
        # Determine file type
        file_extension = file_path.suffix.lower()
        file_type = self.SUPPORTED_EXTENSIONS.get(file_extension, 'unknown')
        
        if file_type == 'unknown':
            error_msg = f"Unsupported file type: {file_extension}"
            logger.error(error_msg)
            return [], FileMetadata(
                filename=file_path.name,
                file_type=file_type,
                file_size=file_size,
                processing_time=0,
                chunk_count=0,
                error_message=error_msg
            )
        
        try:
            # Route to appropriate loader
            documents = self._route_to_loader(file_path, file_type)
            
            processing_time = time.time() - start_time
            
            metadata = FileMetadata(
                filename=file_path.name,
                file_type=file_type,
                file_size=file_size,
                processing_time=processing_time,
                chunk_count=len(documents),
                additional_info=self._get_file_info(file_path, file_type)
            )
            
            logger.info(f"Successfully loaded {len(documents)} chunks from {file_path.name}")
            return documents, metadata
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"Error processing {file_path.name}: {str(e)}"
            logger.error(error_msg, exc_info=True)
            
            return [], FileMetadata(
                filename=file_path.name,
                file_type=file_type,
                file_size=file_size,
                processing_time=processing_time,
                chunk_count=0,
                error_message=error_msg
            )
    
    def _route_to_loader(self, file_path: Path, file_type: str) -> List[Document]:
        """Route file to appropriate loader based on type with automatic Markdown conversion."""
        loaders = {
            'text': self._load_text,
            'markdown': self._load_text,
            'pdf': self._load_pdf,
            'word': self._load_word,
            'excel': self._load_excel,
            'csv': self._load_csv,
            'tsv': self._load_csv,
            'json': self._load_json,
            'jsonl': self._load_jsonl,
            'html': self._load_html,
            'xml': self._load_xml
        }
        
        # Load documents using appropriate loader
        loader = loaders.get(file_type, self._load_text)
        documents = loader(file_path)
        
        # AUTOMATICALLY CONVERT TO MARKDOWN for better LLM understanding
        if self.convert_to_markdown and self.markdown_converter and documents:
            logger.info(f"🔄 Converting {len(documents)} {file_type} documents to Markdown")
            markdown_documents = []
            
            for i, doc in enumerate(documents):
                try:
                    # Prepare metadata for conversion
                    conversion_metadata = {
                        **doc.metadata,
                        'file_type': file_type,
                        'source': str(file_path),
                        'original_format': file_type
                    }
                    
                    # Convert to Markdown
                    markdown_content = self.markdown_converter.convert_to_markdown(
                        text=doc.page_content,
                        metadata=conversion_metadata
                    )
                    
                    # Create new document with Markdown content
                    markdown_doc = Document(
                        page_content=markdown_content,
                        metadata={
                            **conversion_metadata,
                            'converted_to_markdown': True,
                            'original_length': len(doc.page_content),
                            'markdown_length': len(markdown_content),
                            'conversion_method': 'enhanced_document_loader'
                        }
                    )
                    
                    markdown_documents.append(markdown_doc)
                    
                except Exception as e:
                    logger.warning(f"Failed to convert document {i+1} to Markdown: {e}. Using original.")
                    # Add conversion failure metadata
                    doc.metadata['markdown_conversion_failed'] = True
                    doc.metadata['conversion_error'] = str(e)
                    markdown_documents.append(doc)
            
            logger.info(f"✅ Successfully converted to Markdown: {len(markdown_documents)} documents")
            return markdown_documents
        
        return documents
    
    def _load_text(self, file_path: Path) -> List[Document]:
        """Load plain text files."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            # Try alternative encodings
            for encoding in ['latin-1', 'cp1252', 'iso-8859-1']:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        content = f.read()
                    logger.info(f"Successfully decoded {file_path.name} with {encoding}")
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise UnicodeDecodeError("Unable to decode file with any encoding")
        
        return self._chunk_text(content, {
            'source': str(file_path),
            'file_type': 'text',
            'encoding': 'utf-8'
        })
    
    def _load_pdf(self, file_path: Path) -> List[Document]:
        """Load PDF files with OCR fallback."""
        if not PYMUPDF_AVAILABLE:
            raise ImportError("PyMuPDF not available for PDF processing")
        
        documents = []
        
        try:
            with fitz.open(file_path) as pdf_doc:
                for page_num in range(len(pdf_doc)):
                    page = pdf_doc.load_page(page_num)
                    text = page.get_text()
                    
                    # OCR fallback for image-based PDFs with optimization
                    if not text.strip() and OCR_AVAILABLE:
                        logger.info(f"No text found on page {page_num + 1}, attempting OCR...")
                        
                        try:
                            from ..config.settings import settings
                            pytesseract.pytesseract.tesseract_cmd = settings.tesseract_path
                            
                            # Optimize OCR performance with lower resolution and faster config
                            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))  # 1.5x scale instead of full resolution
                            img_data = pix.tobytes("png")
                            
                            import io
                            image = Image.open(io.BytesIO(img_data))
                            
                            # Use fast OCR configuration
                            text = pytesseract.image_to_string(
                                image, 
                                config='--oem 1 --psm 6 -c tessedit_do_invert=0'  # Fast single block mode
                            )
                        except Exception as ocr_error:
                            logger.warning(f"OCR failed for page {page_num + 1}: {ocr_error}")
                            continue
                    
                    if text.strip():
                        doc = Document(
                            page_content=text,
                            metadata={
                                'source': str(file_path),
                                'page': page_num + 1,
                                'total_pages': len(pdf_doc),
                                'file_type': 'pdf'
                            }
                        )
                        documents.append(doc)
        
        except Exception as e:
            logger.error(f"Error processing PDF {file_path}: {str(e)}", exc_info=True)
            raise
        
        return documents
    
    def _load_word(self, file_path: Path) -> List[Document]:
        """Load Word documents."""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx not available for Word processing")
        
        try:
            doc = DocxDocument(file_path)
            
            # Extract text from paragraphs
            text_content = []
            tables_content = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_content.append(paragraph.text)
            
            # Extract tables if preserve_tables is enabled
            if self.preserve_tables:
                for table in doc.tables:
                    table_data = []
                    for row in table.rows:
                        row_data = [cell.text.strip() for cell in row.cells]
                        table_data.append(row_data)
                    
                    if table_data:
                        table_text = self._format_table_as_text(table_data)
                        tables_content.append(table_text)
            
            # Combine content
            all_content = text_content + tables_content
            full_text = '\n\n'.join(all_content)
            
            return self._chunk_text(full_text, {
                'source': str(file_path),
                'file_type': 'word',
                'paragraphs': len(text_content),
                'tables': len(tables_content)
            })
            
        except Exception as e:
            logger.error(f"Error loading Word document: {e}")
            raise
    
    def _load_excel(self, file_path: Path) -> List[Document]:
        """Load Excel files using robust processor."""
        try:
            # Import robust Excel processor
            from .excel_processor import RobustExcelProcessor
            
            # Initialize processor with current settings
            processor = RobustExcelProcessor(
                chunk_size=self.chunk_size,
                preserve_formatting=self.preserve_tables,
                include_comments=self.include_metadata
            )
            
            # Process Excel file
            result = processor.process_excel_file(file_path)
            
            # Log any errors or warnings
            for error in result.errors:
                logger.warning(f"Excel processing error: {error}")
            
            for warning in result.warnings:
                logger.info(f"Excel processing warning: {warning}")
            
            # Return documents
            if result.documents:
                logger.info(f"Successfully processed Excel: {result.sheets_processed}/{result.total_sheets} sheets, "
                           f"{len(result.documents)} documents in {result.processing_time:.2f}s")
                return result.documents
            else:
                logger.warning(f"No documents extracted from Excel file: {file_path}")
                return []
            
        except ImportError:
            # Fallback to basic pandas processing
            logger.warning("RobustExcelProcessor not available, using basic pandas processing")
            return self._load_excel_fallback(file_path)
        except Exception as e:
            logger.error(f"Error loading Excel file: {e}")
            # Try fallback
            try:
                return self._load_excel_fallback(file_path)
            except Exception as fallback_error:
                logger.error(f"Fallback Excel processing also failed: {fallback_error}")
                raise
    
    def _load_excel_fallback(self, file_path: Path) -> List[Document]:
        """Fallback Excel loading using basic pandas."""
        if not PANDAS_AVAILABLE:
            raise ImportError("pandas not available for Excel processing")
        
        documents = []
        
        try:
            # Read all sheets
            excel_file = pd.ExcelFile(file_path)
            
            for sheet_name in excel_file.sheet_names:
                try:
                    df = pd.read_excel(excel_file, sheet_name=sheet_name)
                    
                    if df.empty:
                        continue
                    
                    # Convert DataFrame to text
                    if self.preserve_tables:
                        # Preserve table structure
                        content = self._dataframe_to_structured_text(df, sheet_name)
                    else:
                        # Convert to plain text
                        content = df.to_string(index=False)
                    
                    doc = Document(
                        page_content=content,
                        metadata={
                            'source': str(file_path),
                            'sheet_name': sheet_name,
                            'file_type': 'excel_fallback',
                            'rows': len(df),
                            'columns': len(df.columns),
                            'column_names': list(df.columns)
                        }
                    )
                    documents.append(doc)
                    
                except Exception as sheet_error:
                    logger.warning(f"Error processing sheet {sheet_name}: {sheet_error}")
                    continue
            
            return documents
            
        except Exception as e:
            logger.error(f"Error loading Excel file with fallback: {e}")
            raise
    
    def _load_csv(self, file_path: Path) -> List[Document]:
        """Load CSV/TSV files."""
        if not PANDAS_AVAILABLE:
            raise ImportError("pandas not available for CSV processing")
        
        try:
            # Determine separator
            separator = '\t' if file_path.suffix.lower() == '.tsv' else ','
            
            # Try to read with different encodings
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    df = pd.read_csv(file_path, sep=separator, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise UnicodeDecodeError("Unable to decode CSV with any encoding")
            
            if df.empty:
                return []
            
            # Handle large files by chunking
            if len(df) > 10000:  # Chunk large files
                documents = []
                chunk_size = 5000
                
                for i in range(0, len(df), chunk_size):
                    chunk_df = df.iloc[i:i + chunk_size]
                    
                    if self.preserve_tables:
                        content = self._dataframe_to_structured_text(chunk_df, f"chunk_{i//chunk_size + 1}")
                    else:
                        content = chunk_df.to_string(index=False)
                    
                    doc = Document(
                        page_content=content,
                        metadata={
                            'source': str(file_path),
                            'file_type': 'csv',
                            'chunk': i // chunk_size + 1,
                            'chunk_start_row': i,
                            'chunk_end_row': min(i + chunk_size, len(df)),
                            'total_rows': len(df),
                            'columns': len(df.columns),
                            'column_names': list(df.columns)
                        }
                    )
                    documents.append(doc)
                
                return documents
            else:
                # Small file, process as single document
                if self.preserve_tables:
                    content = self._dataframe_to_structured_text(df, "data")
                else:
                    content = df.to_string(index=False)
                
                return [Document(
                    page_content=content,
                    metadata={
                        'source': str(file_path),
                        'file_type': 'csv',
                        'rows': len(df),
                        'columns': len(df.columns),
                        'column_names': list(df.columns)
                    }
                )]
        
        except Exception as e:
            logger.error(f"Error loading CSV file: {e}")
            raise
    
    def _load_json(self, file_path: Path) -> List[Document]:
        """Load JSON files."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            documents = []
            
            if isinstance(data, list):
                # Handle JSON arrays
                for i, item in enumerate(data):
                    content = json.dumps(item, indent=2, ensure_ascii=False)
                    
                    doc = Document(
                        page_content=content,
                        metadata={
                            'source': str(file_path),
                            'file_type': 'json',
                            'array_index': i,
                            'total_items': len(data),
                            'item_type': type(item).__name__
                        }
                    )
                    documents.append(doc)
            
            elif isinstance(data, dict):
                # Handle single JSON object
                # Break into logical chunks if large
                if len(str(data)) > self.chunk_size:
                    # Split by top-level keys
                    for key, value in data.items():
                        content = f"Key: {key}\n\n{json.dumps(value, indent=2, ensure_ascii=False)}"
                        
                        doc = Document(
                            page_content=content,
                            metadata={
                                'source': str(file_path),
                                'file_type': 'json',
                                'json_key': key,
                                'value_type': type(value).__name__
                            }
                        )
                        documents.append(doc)
                else:
                    # Small JSON, keep as single document
                    content = json.dumps(data, indent=2, ensure_ascii=False)
                    
                    doc = Document(
                        page_content=content,
                        metadata={
                            'source': str(file_path),
                            'file_type': 'json',
                            'object_keys': list(data.keys()) if isinstance(data, dict) else []
                        }
                    )
                    documents.append(doc)
            
            else:
                # Handle primitive types
                content = json.dumps(data, indent=2, ensure_ascii=False)
                
                doc = Document(
                    page_content=content,
                    metadata={
                        'source': str(file_path),
                        'file_type': 'json',
                        'data_type': type(data).__name__
                    }
                )
                documents.append(doc)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error loading JSON file: {e}")
            raise
    
    def _load_jsonl(self, file_path: Path) -> List[Document]:
        """Load JSONL (JSON Lines) files."""
        documents = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        data = json.loads(line)
                        content = json.dumps(data, indent=2, ensure_ascii=False)
                        
                        doc = Document(
                            page_content=content,
                            metadata={
                                'source': str(file_path),
                                'file_type': 'jsonl',
                                'line_number': line_num,
                                'data_type': type(data).__name__
                            }
                        )
                        documents.append(doc)
                        
                    except json.JSONDecodeError as json_error:
                        logger.warning(f"Invalid JSON on line {line_num}: {json_error}")
                        continue
            
            return documents
            
        except Exception as e:
            logger.error(f"Error loading JSONL file: {e}")
            raise
    
    def _load_html(self, file_path: Path) -> List[Document]:
        """Load HTML files."""
        try:
            # Try BeautifulSoup if available, otherwise basic text extraction
            try:
                from bs4 import BeautifulSoup # type: ignore
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                soup = BeautifulSoup(content, 'html.parser')
                
                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.decompose()
                
                # Extract text
                text = soup.get_text()
                
                # Clean up whitespace
                lines = (line.strip() for line in text.splitlines())
                chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                text = ' '.join(chunk for chunk in chunks if chunk)
                
            except ImportError:
                # Fallback to basic text extraction
                logger.warning("BeautifulSoup not available, using basic HTML processing")
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Very basic HTML tag removal
                import re
                text = re.sub('<[^<]+?>', '', content)
                text = re.sub(r'\s+', ' ', text).strip()
            
            return self._chunk_text(text, {
                'source': str(file_path),
                'file_type': 'html'
            })
            
        except Exception as e:
            logger.error(f"Error loading HTML file: {e}")
            raise
    
    def _load_xml(self, file_path: Path) -> List[Document]:
        """Load XML files."""
        try:
            import xml.etree.ElementTree as ET
            
            tree = ET.parse(file_path)
            root = tree.getroot()
            
            # Extract text content from XML
            def extract_text(element, path=""):
                texts = []
                current_path = f"{path}/{element.tag}" if path else element.tag
                
                if element.text and element.text.strip():
                    texts.append(f"{current_path}: {element.text.strip()}")
                
                for child in element:
                    texts.extend(extract_text(child, current_path))
                
                return texts
            
            text_parts = extract_text(root)
            full_text = '\n'.join(text_parts)
            
            return self._chunk_text(full_text, {
                'source': str(file_path),
                'file_type': 'xml',
                'root_tag': root.tag
            })
            
        except Exception as e:
            logger.error(f"Error loading XML file: {e}")
            raise
    
    def _chunk_text(self, text: str, base_metadata: Dict[str, Any]) -> List[Document]:
        """Split text into chunks."""
        if not text.strip():
            return []
        
        documents = []
        chunk_size = self.chunk_size
        overlap = min(200, chunk_size // 4)  # 25% overlap
        
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i:i + chunk_size].strip()
            if chunk:
                metadata = {
                    **base_metadata,
                    'chunk_index': len(documents),
                    'chunk_start': i,
                    'chunk_end': min(i + chunk_size, len(text)),
                    'total_length': len(text)
                }
                
                doc = Document(page_content=chunk, metadata=metadata)
                documents.append(doc)
        
        return documents
    
    def _dataframe_to_structured_text(self, df: Any, name: str) -> str:
        """Convert DataFrame to structured text format."""
        lines = [f"Table: {name}"]
        lines.append(f"Rows: {len(df)}, Columns: {len(df.columns)}")
        lines.append("")
        
        # Add column headers
        lines.append("Columns: " + " | ".join(str(col) for col in df.columns))
        lines.append("-" * 50)
        
        # Add sample data (first few rows)
        sample_size = min(10, len(df))
        for idx, row in df.head(sample_size).iterrows():
            row_text = " | ".join(str(val) for val in row.values)
            lines.append(row_text)
        
        if len(df) > sample_size:
            lines.append(f"... and {len(df) - sample_size} more rows")
        
        return "\n".join(lines)
    
    def _format_table_as_text(self, table_data: List[List[str]]) -> str:
        """Format table data as readable text."""
        if not table_data:
            return ""
        
        lines = ["Table Data:"]
        for row in table_data:
            lines.append(" | ".join(cell for cell in row))
        
        return "\n".join(lines)
    
    def _get_file_info(self, file_path: Path, file_type: str) -> Dict[str, Any]:
        """Get additional file information."""
        info = {
            'extension': file_path.suffix,
            'size_mb': round(file_path.stat().st_size / (1024 * 1024), 2)
        }
        
        if file_type == 'excel' and PANDAS_AVAILABLE:
            try:
                excel_file = pd.ExcelFile(file_path)
                info['sheet_names'] = excel_file.sheet_names
                info['sheet_count'] = len(excel_file.sheet_names)
            except Exception:
                pass
        
        return info
    
    def load_documents_batch(self, file_paths: List[Union[str, Path]]) -> Tuple[List[Document], List[FileMetadata]]:
        """Load multiple documents in batch.
        
        Args:
            file_paths: List of file paths to process
            
        Returns:
            Tuple of (all documents, metadata for each file)
        """
        all_documents = []
        all_metadata = []
        
        for file_path in file_paths:
            try:
                documents, metadata = self.load_document(file_path)
                all_documents.extend(documents)
                all_metadata.append(metadata)
                
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                all_metadata.append(FileMetadata(
                    filename=Path(file_path).name,
                    file_type="error",
                    file_size=0,
                    processing_time=0,
                    chunk_count=0,
                    error_message=str(e)
                ))
        
        return all_documents, all_metadata
    
    @classmethod
    def get_supported_extensions(cls) -> List[str]:
        """Get list of supported file extensions."""
        return list(cls.SUPPORTED_EXTENSIONS.keys())
    
    @classmethod
    def is_supported(cls, file_path: Union[str, Path]) -> bool:
        """Check if file type is supported."""
        extension = Path(file_path).suffix.lower()
        return extension in cls.SUPPORTED_EXTENSIONS 