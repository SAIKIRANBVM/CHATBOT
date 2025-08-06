"""Robust Excel file processing with comprehensive error handling."""
import logging
import tempfile
import warnings
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple, Iterator
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

from langchain.schema import Document

logger = logging.getLogger(__name__)

# Suppress openpyxl warnings
warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

# Import libraries with fallbacks
try:
    import pandas as pd
    import openpyxl
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException
    OPENPYXL_AVAILABLE = True
except ImportError:
    logger.warning("openpyxl not available - modern Excel support limited")
    OPENPYXL_AVAILABLE = False

try:
    import xlrd
    from xlrd.biffh import XLRDError
    XLRD_AVAILABLE = True
except ImportError:
    logger.warning("xlrd not available - legacy Excel support limited")
    XLRD_AVAILABLE = False

try:
    import pyxlsb
    PYXLSB_AVAILABLE = True
except ImportError:
    logger.warning("pyxlsb not available - .xlsb support limited")
    PYXLSB_AVAILABLE = False


@dataclass
class ExcelProcessingResult:
    """Result of Excel processing operation."""
    documents: List[Document]
    sheets_processed: int
    total_sheets: int
    processing_time: float
    errors: List[str]
    warnings: List[str]
    file_info: Dict[str, Any]


@dataclass
class SheetInfo:
    """Information about an Excel sheet."""
    name: str
    rows: int
    columns: int
    has_data: bool
    is_hidden: bool
    sheet_type: str
    data_types: Dict[str, str]
    comments_count: int


class RobustExcelProcessor:
    """Robust Excel processor handling various formats and edge cases."""
    
    SUPPORTED_FORMATS = {
        '.xlsx': 'modern',
        '.xlsm': 'modern_macro',
        '.xls': 'legacy',
        '.xlsb': 'binary'
    }
    
    def __init__(
        self,
        chunk_size: int = 1000,
        max_file_size_mb: int = 200,
        max_memory_mb: int = 512,
        preserve_formatting: bool = True,
        include_hidden_sheets: bool = False,
        include_comments: bool = True,
        parallel_processing: bool = True,
        max_workers: int = 4
    ):
        """Initialize Excel processor with configuration.
        
        Args:
            chunk_size: Maximum characters per text chunk
            max_file_size_mb: Maximum file size to process
            max_memory_mb: Maximum memory usage limit
            preserve_formatting: Whether to preserve cell formatting
            include_hidden_sheets: Whether to process hidden sheets
            include_comments: Whether to extract cell comments
            parallel_processing: Whether to process sheets in parallel
            max_workers: Maximum number of worker threads
        """
        self.chunk_size = chunk_size
        self.max_file_size_mb = max_file_size_mb
        self.max_memory_mb = max_memory_mb
        self.preserve_formatting = preserve_formatting
        self.include_hidden_sheets = include_hidden_sheets
        self.include_comments = include_comments
        self.parallel_processing = parallel_processing
        self.max_workers = max_workers
        
        logger.info(f"Initialized RobustExcelProcessor with max_file_size={max_file_size_mb}MB")
    
    def process_excel_file(
        self, 
        file_path: Union[str, Path],
        password: Optional[str] = None,
        sheet_names: Optional[List[str]] = None,
        progress_callback: Optional[callable] = None
    ) -> ExcelProcessingResult:
        """Process Excel file with comprehensive error handling.
        
        Args:
            file_path: Path to Excel file
            password: Optional password for protected files
            sheet_names: Optional list of specific sheets to process
            progress_callback: Optional callback for progress updates
            
        Returns:
            ExcelProcessingResult with documents and metadata
        """
        start_time = time.time()
        file_path = Path(file_path)
        errors = []
        warnings = []
        
        # Validate file
        validation_result = self._validate_file(file_path)
        if not validation_result['valid']:
            return ExcelProcessingResult(
                documents=[],
                sheets_processed=0,
                total_sheets=0,
                processing_time=time.time() - start_time,
                errors=[validation_result['error']],
                warnings=[],
                file_info={}
            )
        
        try:
            # Get file format and choose processor
            file_format = self._detect_format(file_path)
            
            if file_format == 'legacy':
                result = self._process_legacy_excel(file_path, sheet_names, progress_callback)
            elif file_format in ['modern', 'modern_macro']:
                result = self._process_modern_excel(file_path, password, sheet_names, progress_callback)
            elif file_format == 'binary':
                result = self._process_binary_excel(file_path, sheet_names, progress_callback)
            else:
                raise ValueError(f"Unsupported Excel format: {file_format}")
            
            # Add processing metadata
            result.processing_time = time.time() - start_time
            result.file_info.update({
                'file_size_mb': round(file_path.stat().st_size / (1024 * 1024), 2),
                'format': file_format,
                'processing_method': self._get_processing_method(file_format)
            })
            
            logger.info(f"Processed Excel file: {result.sheets_processed}/{result.total_sheets} sheets, "
                       f"{len(result.documents)} documents in {result.processing_time:.2f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing Excel file {file_path}: {str(e)}", exc_info=True)
            return ExcelProcessingResult(
                documents=[],
                sheets_processed=0,
                total_sheets=0,
                processing_time=time.time() - start_time,
                errors=[f"Failed to process Excel file: {str(e)}"],
                warnings=[],
                file_info={'error': str(e)}
            )
    
    def _validate_file(self, file_path: Path) -> Dict[str, Any]:
        """Validate Excel file before processing."""
        if not file_path.exists():
            return {'valid': False, 'error': f"File not found: {file_path}"}
        
        # Check file size
        file_size_mb = file_path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.max_file_size_mb:
            return {'valid': False, 'error': f"File too large: {file_size_mb:.1f}MB > {self.max_file_size_mb}MB"}
        
        # Check file extension
        if file_path.suffix.lower() not in self.SUPPORTED_FORMATS:
            return {'valid': False, 'error': f"Unsupported Excel format: {file_path.suffix}"}
        
        # Basic file integrity check
        try:
            with open(file_path, 'rb') as f:
                header = f.read(8)
                if not header:
                    return {'valid': False, 'error': "File is empty"}
        except Exception as e:
            return {'valid': False, 'error': f"Cannot read file: {str(e)}"}
        
        return {'valid': True}
    
    def _detect_format(self, file_path: Path) -> str:
        """Detect Excel file format."""
        extension = file_path.suffix.lower()
        return self.SUPPORTED_FORMATS.get(extension, 'unknown')
    
    def _get_processing_method(self, file_format: str) -> str:
        """Get processing method name for format."""
        methods = {
            'legacy': 'xlrd',
            'modern': 'openpyxl',
            'modern_macro': 'openpyxl',
            'binary': 'pyxlsb'
        }
        return methods.get(file_format, 'unknown')
    
    def _process_modern_excel(
        self, 
        file_path: Path, 
        password: Optional[str],
        sheet_names: Optional[List[str]],
        progress_callback: Optional[callable]
    ) -> ExcelProcessingResult:
        """Process modern Excel files (.xlsx, .xlsm) using openpyxl."""
        if not OPENPYXL_AVAILABLE:
            raise ImportError("openpyxl not available for modern Excel processing")
        
        documents = []
        errors = []
        warnings = []
        
        try:
            # Load workbook with error handling
            wb = self._load_workbook_safely(file_path, password)
            
            sheet_names_to_process = sheet_names or wb.sheetnames
            total_sheets = len(sheet_names_to_process)
            sheets_processed = 0
            
            # Get sheet information
            sheet_info = self._analyze_sheets(wb, sheet_names_to_process)
            
            # Process sheets
            if self.parallel_processing and len(sheet_names_to_process) > 1:
                # Parallel processing for multiple sheets
                documents, sheet_errors = self._process_sheets_parallel(wb, sheet_names_to_process, progress_callback)
                errors.extend(sheet_errors)
                sheets_processed = len(documents)
            else:
                # Sequential processing
                for i, sheet_name in enumerate(sheet_names_to_process):
                    try:
                        if progress_callback:
                            progress_callback(i, total_sheets, f"Processing sheet: {sheet_name}")
                        
                        sheet_docs = self._process_sheet_openpyxl(wb[sheet_name], sheet_name, file_path)
                        documents.extend(sheet_docs)
                        sheets_processed += 1
                        
                    except Exception as e:
                        error_msg = f"Error processing sheet '{sheet_name}': {str(e)}"
                        errors.append(error_msg)
                        logger.warning(error_msg)
            
            return ExcelProcessingResult(
                documents=documents,
                sheets_processed=sheets_processed,
                total_sheets=total_sheets,
                processing_time=0,  # Will be set by caller
                errors=errors,
                warnings=warnings,
                file_info={'sheet_info': sheet_info}
            )
            
        except Exception as e:
            raise Exception(f"Failed to process modern Excel file: {str(e)}")
    
    def _load_workbook_safely(self, file_path: Path, password: Optional[str]):
        """Safely load workbook with comprehensive error handling."""
        try:
            # Try with password first if provided
            if password:
                try:
                    return load_workbook(file_path, password=password, read_only=True, data_only=True)
                except Exception as pwd_error:
                    logger.warning(f"Failed to open with password: {pwd_error}")
            
            # Try without password
            return load_workbook(file_path, read_only=True, data_only=True)
            
        except InvalidFileException as e:
            if "not a zip file" in str(e).lower():
                raise Exception("File appears to be corrupted or not a valid Excel file")
            raise Exception(f"Invalid Excel file format: {str(e)}")
        
        except PermissionError:
            raise Exception("Permission denied - file may be open in another application")
        
        except Exception as e:
            raise Exception(f"Cannot open Excel file: {str(e)}")
    
    def _analyze_sheets(self, workbook, sheet_names: List[str]) -> List[SheetInfo]:
        """Analyze sheets to get metadata."""
        sheet_info = []
        
        for sheet_name in sheet_names:
            try:
                if sheet_name not in workbook.sheetnames:
                    continue
                
                sheet = workbook[sheet_name]
                
                # Basic info
                max_row = sheet.max_row
                max_col = sheet.max_column
                
                # Check if sheet has data
                has_data = False
                for row in sheet.iter_rows(min_row=1, max_row=min(10, max_row), values_only=True):
                    if any(cell is not None and str(cell).strip() for cell in row):
                        has_data = True
                        break
                
                # Get data types from first few rows
                data_types = self._analyze_data_types(sheet)
                
                # Count comments
                comments_count = len([cell for row in sheet.iter_rows() for cell in row if cell.comment])
                
                info = SheetInfo(
                    name=sheet_name,
                    rows=max_row,
                    columns=max_col,
                    has_data=has_data,
                    is_hidden=sheet.sheet_state == 'hidden',
                    sheet_type=sheet.sheet_type,
                    data_types=data_types,
                    comments_count=comments_count
                )
                
                sheet_info.append(info)
                
            except Exception as e:
                logger.warning(f"Could not analyze sheet {sheet_name}: {e}")
        
        return sheet_info
    
    def _analyze_data_types(self, sheet) -> Dict[str, str]:
        """Analyze data types in sheet columns."""
        data_types = {}
        
        try:
            # Sample first 100 rows to determine types
            sample_rows = min(100, sheet.max_row)
            
            for col_idx in range(1, min(sheet.max_column + 1, 26)):  # Limit to 26 columns for performance
                col_letter = openpyxl.utils.get_column_letter(col_idx)
                types_found = set()
                
                for row_idx in range(1, sample_rows + 1):
                    cell = sheet.cell(row=row_idx, column=col_idx)
                    if cell.value is not None:
                        types_found.add(type(cell.value).__name__)
                
                if types_found:
                    data_types[col_letter] = ', '.join(sorted(types_found))
        
        except Exception as e:
            logger.debug(f"Could not analyze data types: {e}")
        
        return data_types
    
    def _process_sheet_openpyxl(self, sheet, sheet_name: str, file_path: Path) -> List[Document]:
        """Process individual sheet using openpyxl."""
        documents = []
        
        try:
            # Skip hidden sheets if not included
            if not self.include_hidden_sheets and sheet.sheet_state == 'hidden':
                logger.debug(f"Skipping hidden sheet: {sheet_name}")
                return documents
            
            # Skip empty sheets
            if not sheet.max_row or sheet.max_row == 1:
                logger.debug(f"Skipping empty sheet: {sheet_name}")
                return documents
            
            # Extract data efficiently
            data_text = self._extract_sheet_data_openpyxl(sheet)
            
            if not data_text.strip():
                return documents
            
            # Create chunks
            chunks = self._create_text_chunks(data_text)
            
            for i, chunk in enumerate(chunks):
                metadata = {
                    'source': str(file_path),
                    'sheet_name': sheet_name,
                    'chunk_index': i,
                    'total_chunks': len(chunks),
                    'file_type': 'excel',
                    'rows': sheet.max_row,
                    'columns': sheet.max_column,
                    'sheet_type': sheet.sheet_type
                }
                
                doc = Document(page_content=chunk, metadata=metadata)
                documents.append(doc)
            
            logger.debug(f"Processed sheet '{sheet_name}': {len(chunks)} chunks")
            return documents
            
        except Exception as e:
            logger.error(f"Error processing sheet '{sheet_name}': {str(e)}")
            return []
    
    def _extract_sheet_data_openpyxl(self, sheet) -> str:
        """Extract data from sheet efficiently."""
        lines = []
        
        try:
            # Get header row
            header_values = []
            for cell in sheet[1]:
                value = self._format_cell_value(cell)
                header_values.append(value)
            
            if any(header_values):
                lines.append("Columns: " + " | ".join(header_values))
                lines.append("-" * 50)
            
            # Process data rows (limit for memory efficiency)
            max_rows = min(sheet.max_row, 10000)  # Limit to prevent memory issues
            
            for row_idx in range(2, max_rows + 1):
                row_values = []
                for cell in sheet[row_idx]:
                    value = self._format_cell_value(cell)
                    row_values.append(value)
                
                # Skip completely empty rows
                if any(val.strip() for val in row_values):
                    lines.append(" | ".join(row_values))
                
                # Add progress for very large sheets
                if row_idx % 1000 == 0:
                    logger.debug(f"Processed {row_idx} rows")
            
            # Add summary if truncated
            if sheet.max_row > max_rows:
                lines.append(f"\n... and {sheet.max_row - max_rows} more rows")
            
        except Exception as e:
            logger.warning(f"Error extracting sheet data: {e}")
            return ""
        
        return "\n".join(lines)
    
    def _format_cell_value(self, cell) -> str:
        """Format cell value with type preservation."""
        if cell.value is None:
            return ""
        
        try:
            # Handle different data types
            if isinstance(cell.value, str):
                return cell.value.strip()
            elif isinstance(cell.value, (int, float)):
                # Preserve number formatting if available
                if cell.number_format and cell.number_format != 'General':
                    return str(cell.value)
                return str(cell.value)
            elif hasattr(cell.value, 'isoformat'):  # datetime
                return cell.value.isoformat()
            else:
                return str(cell.value)
        except Exception:
            return str(cell.value) if cell.value is not None else ""
    
    def _process_legacy_excel(
        self, 
        file_path: Path,
        sheet_names: Optional[List[str]],
        progress_callback: Optional[callable]
    ) -> ExcelProcessingResult:
        """Process legacy Excel files (.xls) using xlrd."""
        if not XLRD_AVAILABLE:
            raise ImportError("xlrd not available for legacy Excel processing")
        
        documents = []
        errors = []
        
        try:
            workbook = xlrd.open_workbook(file_path)
            available_sheets = workbook.sheet_names()
            
            sheet_names_to_process = sheet_names or available_sheets
            total_sheets = len(sheet_names_to_process)
            sheets_processed = 0
            
            for i, sheet_name in enumerate(sheet_names_to_process):
                try:
                    if progress_callback:
                        progress_callback(i, total_sheets, f"Processing sheet: {sheet_name}")
                    
                    if sheet_name not in available_sheets:
                        errors.append(f"Sheet '{sheet_name}' not found")
                        continue
                    
                    sheet = workbook.sheet_by_name(sheet_name)
                    sheet_docs = self._process_sheet_xlrd(sheet, sheet_name, file_path)
                    documents.extend(sheet_docs)
                    sheets_processed += 1
                    
                except Exception as e:
                    error_msg = f"Error processing sheet '{sheet_name}': {str(e)}"
                    errors.append(error_msg)
                    logger.warning(error_msg)
            
            return ExcelProcessingResult(
                documents=documents,
                sheets_processed=sheets_processed,
                total_sheets=total_sheets,
                processing_time=0,
                errors=errors,
                warnings=[],
                file_info={'format': 'legacy', 'available_sheets': available_sheets}
            )
            
        except XLRDError as e:
            raise Exception(f"XLRD error processing legacy Excel: {str(e)}")
        except Exception as e:
            raise Exception(f"Failed to process legacy Excel file: {str(e)}")
    
    def _process_sheet_xlrd(self, sheet, sheet_name: str, file_path: Path) -> List[Document]:
        """Process sheet using xlrd for legacy Excel files."""
        documents = []
        
        try:
            if sheet.nrows == 0:
                return documents
            
            lines = []
            
            # Process header
            if sheet.nrows > 0:
                header_values = []
                for col_idx in range(sheet.ncols):
                    cell_value = sheet.cell_value(0, col_idx)
                    header_values.append(str(cell_value) if cell_value else "")
                
                if any(header_values):
                    lines.append("Columns: " + " | ".join(header_values))
                    lines.append("-" * 50)
            
            # Process data rows
            max_rows = min(sheet.nrows, 10000)
            for row_idx in range(1, max_rows):
                row_values = []
                for col_idx in range(sheet.ncols):
                    cell_value = sheet.cell_value(row_idx, col_idx)
                    row_values.append(str(cell_value) if cell_value else "")
                
                if any(val.strip() for val in row_values):
                    lines.append(" | ".join(row_values))
            
            if sheet.nrows > max_rows:
                lines.append(f"\n... and {sheet.nrows - max_rows} more rows")
            
            data_text = "\n".join(lines)
            
            if data_text.strip():
                chunks = self._create_text_chunks(data_text)
                
                for i, chunk in enumerate(chunks):
                    metadata = {
                        'source': str(file_path),
                        'sheet_name': sheet_name,
                        'chunk_index': i,
                        'total_chunks': len(chunks),
                        'file_type': 'excel_legacy',
                        'rows': sheet.nrows,
                        'columns': sheet.ncols
                    }
                    
                    doc = Document(page_content=chunk, metadata=metadata)
                    documents.append(doc)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error processing legacy sheet '{sheet_name}': {str(e)}")
            return []
    
    def _process_binary_excel(
        self, 
        file_path: Path,
        sheet_names: Optional[List[str]],
        progress_callback: Optional[callable]
    ) -> ExcelProcessingResult:
        """Process binary Excel files (.xlsb) using pyxlsb."""
        if not PYXLSB_AVAILABLE:
            # Fallback to pandas for .xlsb
            return self._process_with_pandas_fallback(file_path, sheet_names, progress_callback)
        
        # Implementation for pyxlsb would go here
        # For now, use pandas fallback
        return self._process_with_pandas_fallback(file_path, sheet_names, progress_callback)
    
    def _process_with_pandas_fallback(
        self, 
        file_path: Path,
        sheet_names: Optional[List[str]],
        progress_callback: Optional[callable]
    ) -> ExcelProcessingResult:
        """Fallback processing using pandas."""
        documents = []
        errors = []
        
        try:
            # Read Excel file with pandas
            excel_file = pd.ExcelFile(file_path)
            available_sheets = excel_file.sheet_names
            
            sheet_names_to_process = sheet_names or available_sheets
            total_sheets = len(sheet_names_to_process)
            sheets_processed = 0
            
            for i, sheet_name in enumerate(sheet_names_to_process):
                try:
                    if progress_callback:
                        progress_callback(i, total_sheets, f"Processing sheet: {sheet_name}")
                    
                    df = pd.read_excel(excel_file, sheet_name=sheet_name)
                    
                    if df.empty:
                        continue
                    
                    # Convert DataFrame to text
                    data_text = self._dataframe_to_text(df, sheet_name)
                    
                    if data_text.strip():
                        chunks = self._create_text_chunks(data_text)
                        
                        for j, chunk in enumerate(chunks):
                            metadata = {
                                'source': str(file_path),
                                'sheet_name': sheet_name,
                                'chunk_index': j,
                                'total_chunks': len(chunks),
                                'file_type': 'excel_pandas',
                                'rows': len(df),
                                'columns': len(df.columns),
                                'column_names': list(df.columns)
                            }
                            
                            doc = Document(page_content=chunk, metadata=metadata)
                            documents.append(doc)
                    
                    sheets_processed += 1
                    
                except Exception as e:
                    error_msg = f"Error processing sheet '{sheet_name}' with pandas: {str(e)}"
                    errors.append(error_msg)
                    logger.warning(error_msg)
            
            return ExcelProcessingResult(
                documents=documents,
                sheets_processed=sheets_processed,
                total_sheets=total_sheets,
                processing_time=0,
                errors=errors,
                warnings=[],
                file_info={'format': 'pandas_fallback', 'available_sheets': available_sheets}
            )
            
        except Exception as e:
            raise Exception(f"Pandas fallback failed: {str(e)}")
    
    def _dataframe_to_text(self, df: pd.DataFrame, sheet_name: str) -> str:
        """Convert DataFrame to structured text."""
        lines = [f"Sheet: {sheet_name}"]
        lines.append(f"Rows: {len(df)}, Columns: {len(df.columns)}")
        lines.append("")
        
        # Add headers
        lines.append("Columns: " + " | ".join(str(col) for col in df.columns))
        lines.append("-" * 50)
        
        # Add data (limit for memory)
        max_rows = min(len(df), 5000)
        for idx, row in df.head(max_rows).iterrows():
            row_text = " | ".join(str(val) if pd.notna(val) else "" for val in row.values)
            lines.append(row_text)
        
        if len(df) > max_rows:
            lines.append(f"... and {len(df) - max_rows} more rows")
        
        return "\n".join(lines)
    
    def _create_text_chunks(self, text: str) -> List[str]:
        """Split text into manageable chunks."""
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        overlap = min(200, self.chunk_size // 4)
        
        for i in range(0, len(text), self.chunk_size - overlap):
            chunk = text[i:i + self.chunk_size].strip()
            if chunk:
                chunks.append(chunk)
        
        return chunks
    
    def _process_sheets_parallel(self, workbook, sheet_names: List[str], progress_callback) -> Tuple[List[Document], List[str]]:
        """Process sheets in parallel using ThreadPoolExecutor."""
        documents = []
        errors = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit tasks
            future_to_sheet = {
                executor.submit(self._process_sheet_openpyxl, workbook[sheet_name], sheet_name, Path("temp")): sheet_name
                for sheet_name in sheet_names if sheet_name in workbook.sheetnames
            }
            
            # Collect results
            completed = 0
            for future in as_completed(future_to_sheet):
                sheet_name = future_to_sheet[future]
                try:
                    sheet_docs = future.result(timeout=300)  # 5 minute timeout per sheet
                    documents.extend(sheet_docs)
                    completed += 1
                    
                    if progress_callback:
                        progress_callback(completed, len(sheet_names), f"Completed sheet: {sheet_name}")
                        
                except Exception as e:
                    error_msg = f"Error processing sheet '{sheet_name}' in parallel: {str(e)}"
                    errors.append(error_msg)
                    logger.warning(error_msg)
        
        return documents, errors
    
    @classmethod
    def get_supported_formats(cls) -> List[str]:
        """Get list of supported Excel formats."""
        return list(cls.SUPPORTED_FORMATS.keys())
    
    @classmethod
    def is_excel_file(cls, file_path: Union[str, Path]) -> bool:
        """Check if file is a supported Excel format."""
        extension = Path(file_path).suffix.lower()
        return extension in cls.SUPPORTED_FORMATS 