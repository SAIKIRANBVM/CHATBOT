# 🤖 Intelligent Document-Based Chatbot Framework

A scalable and modular **RAG (Retrieval-Augmented Generation)** framework that can ingest various document types, convert them into semantic vector embeddings, store them in **Milvus**, and respond to user questions using **LangChain** and **OpenAI**.

## ✨ Features

- **Multi-format Document Support**: PDF, DOCX, TXT, MD, CSV
- **OCR Capability**: Automatic text extraction from image-based PDFs
- **Vector Search**: Powered by Milvus for fast semantic similarity search
- **Clean Responses**: ChatGPT-like conversational answers without verbose metadata
- **Modular Architecture**: Easy to extend with new document types and LLMs
- **Deduplication**: Intelligent handling of duplicate content
- **Configurable**: Environment-based configuration for all settings

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Document      │    │   Text          │    │   Vector        │
│   Loaders       │───▶│   Splitters     │───▶│   Database      │
│                 │    │                 │    │   (Milvus)      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                        │
┌─────────────────┐    ┌─────────────────┐             │
│   User Query    │───▶│   RAG Pipeline  │◀────────────┘
│                 │    │                 │
└─────────────────┘    └─────────────────┘
                                │
                       ┌─────────────────┐
                       │   OpenAI LLM    │
                       │   Response      │
                       └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites

1. **Python 3.8+**
2. **Milvus** (vector database)
3. **Tesseract OCR** (for image-based PDFs)
4. **OpenAI API Key**

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd CHUNKING
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   cp env.example .env
   # Edit .env with your configuration
   ```

4. **Start Milvus** (using Docker)
   ```bash
   docker-compose up -d
   ```

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

## ⚙️ Configuration

All settings are configured through environment variables. See `env.example` for all available options:

### Core Settings
- `OPENAI_API_KEY`: Your OpenAI API key
- `MILVUS_HOST`: Milvus server host (default: localhost)
- `CHUNK_SIZE`: Document chunk size (default: 1000)
- `TESSERACT_PATH`: Path to Tesseract executable

### Example .env
```env
OPENAI_API_KEY=sk-your-api-key-here
MILVUS_HOST=localhost
MILVUS_PORT=19530
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TESSERACT_PATH=C:\Program Files\Tesseract-OCR\tesseract.exe
```

## 📁 Project Structure

```
CHUNKING/
├── app.py                          # Streamlit UI
├── data_ingestion.py              # SQL Server integration
├── requirements.txt               # Dependencies
├── env.example                   # Environment template
├── docker-compose.yaml          # Milvus setup
└── src/
    └── document_chatbot/
        ├── config/
        │   └── settings.py       # Configuration management
        ├── core/
        │   ├── rag_pipeline.py   # Main RAG orchestration
        │   ├── document_processor.py  # Vector storage
        │   ├── openai_llm.py     # LLM integration
        │   ├── context_manager.py # Conversation handling
        │   ├── response_formatter.py # Response cleaning
        │   └── prompt_templates.py   # Prompt management
        └── utils/
            ├── document_loader.py # Multi-format loading
            └── text_splitter.py  # Intelligent chunking
```

## 🔧 Usage

### Basic Usage (Streamlit UI)

1. **Upload Documents**: Use the sidebar to upload PDF, DOCX, or TXT files
2. **Process Documents**: Click "Process Documents" to add them to the knowledge base
3. **Ask Questions**: Type questions in the chat interface
4. **Get Answers**: Receive clean, conversational responses

### Programmatic Usage

```python
from src.document_chatbot.core.rag_pipeline import RAGPipeline
from src.document_chatbot.utils.document_loader import DocumentLoader

# Initialize the pipeline
rag = RAGPipeline(
    collection_name="my_documents",
    llm_model="gpt-4.1-mini"
)

# Load and add documents
loader = DocumentLoader()
docs = loader.load_document("path/to/document.pdf")
rag.add_documents(docs)

# Query the system
result = rag.query("What is AIP?")
print(result['answer'])
```

### SQL Server Integration

```python
from data_ingestion import SQLServerConnector, create_documents_from_query_results

# Connect to SQL Server
connector = SQLServerConnector()
results = connector.execute_query("SELECT * FROM your_table")

# Convert to documents
docs = create_documents_from_query_results(
    results,
    content_columns=['title', 'content'],
    metadata_columns=['id', 'date']
)

# Add to RAG pipeline
rag.add_documents(docs)
```

## 🎯 Key Improvements Made

### 1. **Fixed Duplicate Results**
- Added deduplication logic in `search_similar()`
- Prevents identical chunks from being returned multiple times

### 2. **Clean ChatGPT-like Responses**
- Updated prompt templates for conversational tone
- Removed verbose metadata from responses
- Made source citations optional

### 3. **Better Configuration**
- Centralized all settings in `config/settings.py`
- Made Tesseract path configurable
- Environment-based configuration

### 4. **Improved Error Handling**
- Proper logging throughout the application
- User-friendly error messages
- Graceful failure handling

### 5. **Temporary File Management**
- Uses proper temporary files for uploads
- Automatic cleanup of temporary files
- Secure file handling

### 6. **Industry Best Practices**
- Type hints throughout
- Comprehensive logging
- Modular, extensible architecture
- Proper dependency management

## 🔌 Extensibility

### Adding New Document Types

```python
# In document_loader.py
SUPPORTED_EXTENSIONS = {
    '.pdf': 'pdf',
    '.docx': 'docx',
    '.txt': 'text',
    '.xlsx': 'excel',  # Add new type
}

@classmethod
def get_loader(cls, file_path):
    # Add loader logic for new type
    if file_type == 'excel':
        return ExcelLoader(str(file_path))
```

### Adding New LLMs

```python
# Create new LLM class following the interface
class AnthropicLLM:
    def generate(self, query: str, context_docs: List[Document], system_prompt: str = None) -> str:
        # Implementation
        pass
```

## 📊 Performance Tips

1. **Chunk Size**: Adjust `CHUNK_SIZE` based on your document types
2. **Embedding Model**: Use faster models for large datasets
3. **Milvus Tuning**: Configure Milvus for your hardware
4. **Caching**: Embedding cache reduces processing time

## 🐛 Troubleshooting

### Common Issues

1. **OCR Not Working**
   - Ensure Tesseract is installed and path is correct
   - Check `TESSERACT_PATH` in environment

2. **Milvus Connection Failed**
   - Verify Milvus is running: `docker ps`
   - Check host/port settings

3. **OpenAI API Errors**
   - Verify API key is valid
   - Check rate limits and quotas

### Logs

Application logs are written to:
- Console output
- `app.log` file

## 📝 Contributing

1. Follow PEP 8 style guidelines
2. Add type hints to all functions
3. Include docstrings for classes and methods
4. Write tests for new functionality
5. Update documentation for changes

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Built with ❤️ using LangChain, Milvus, and OpenAI**
