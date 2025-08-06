# Document Chatbot Backend API

A production-ready FastAPI backend for a RAG (Retrieval-Augmented Generation) based document chatbot with Redis session management, hybrid retrieval, and flexible prompt system.

## 🚀 Features

- **Session Management**: Redis-backed session isolation with unique IDs
- **Document Processing**: Support for PDF, DOCX, TXT, XLSX formats  
- **Hybrid Retrieval**: Dense + sparse (BM25, TF-IDF) search methods
- **Flexible Prompts**: YAML-based domain-specific prompt configurations
- **Enhanced Responses**: Tone-aware response enhancement with personalization
- **Health Monitoring**: Real-time service health checks and monitoring
- **Comprehensive API**: RESTful endpoints with OpenAPI documentation
- **Production Ready**: Error handling, logging, validation, and security

## 📋 Prerequisites

- Python 3.8+
- Redis server
- Milvus vector database
- OpenAI API key

## 🛠️ Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Set up environment variables:**
```bash
# Copy and edit environment file
cp .env.example .env
```

Required environment variables:
```bash
# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4.1-mini

# Redis Configuration  
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0
REDIS_PASSWORD=

# Milvus Configuration
MILVUS_HOST=localhost
MILVUS_PORT=19530

# Session Management
SESSION_TIMEOUT=3600
ENABLE_SESSION_MANAGEMENT=true

# Features
ENABLE_RERANKING=true
ENABLE_TRACING=false
```

3. **Start services:**
```bash
# Start Redis
redis-server

# Start Milvus (using Docker)
docker run -d --name milvus -p 19530:19530 milvusdb/milvus:latest
```

## 🚀 Quick Start

### Start the API Server

```bash
# Development mode
uvicorn backend.api:app --reload --host 0.0.0.0 --port 8000

# Production mode  
uvicorn backend.api:app --host 0.0.0.0 --port 8000 --workers 1
```

The API will be available at:
- **API**: http://localhost:8000
- **Documentation**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Basic Usage Example

```python
import httpx

# Create session
session_response = httpx.post("http://localhost:8000/session/new", json={
    "user_name": "John Doe",
    "domain": "default"
})
session = session_response.json()
session_id = session["session_id"]
tab_id = session["tab_id"]

# Upload document
with open("document.pdf", "rb") as f:
    files = {"files": ("document.pdf", f, "application/pdf")}
    upload_response = httpx.post(
        "http://localhost:8000/upload",
        params={"session_id": session_id, "tab_id": tab_id},
        files=files
    )

# Query knowledge base
query_response = httpx.post("http://localhost:8000/query", json={
    "session_id": session_id,
    "tab_id": tab_id,
    "query": "What is this document about?",
    "enable_debug": True
})
answer = query_response.json()["answer"]
print(answer)
```

## 📚 API Documentation

### Authentication

Currently, the API doesn't require authentication, but HTTPBearer security is configured for future implementation.

### Core Endpoints

#### 1. Health Check
```http
GET /health
```
Returns comprehensive health status of all services.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-01T12:00:00Z",
  "version": "2.0.0",
  "services": {
    "redis": {"status": "healthy", "description": "Session storage"},
    "milvus": {"status": "healthy", "description": "Vector database"},
    "rag_pipeline": {"status": "healthy", "description": "Main processing pipeline"}
  },
  "uptime": 3600.5
}
```

#### 2. Create Session
```http
POST /session/new
```

**Request:**
```json
{
  "user_name": "John Doe",
  "domain": "default",
  "metadata": {
    "custom_field": "value"
  }
}
```

**Response:**
```json
{
  "session_id": "sess_1642158234567_a1b2c3d4",
  "tab_id": "tab_1642158234_abc123",
  "created": true,
  "message": "Session created successfully",
  "expires_at": "2024-01-01T13:00:00Z"
}
```

#### 3. Upload Documents
```http
POST /upload?session_id={session_id}&tab_id={tab_id}
```

**Request:** Multipart form with files
- Supports: PDF, DOCX, TXT, XLSX, XLS
- Multiple files allowed

**Response:**
```json
{
  "success": true,
  "session_id": "sess_1642158234567_a1b2c3d4",
  "tab_id": "tab_1642158234_abc123",
  "files_processed": 2,
  "chunks_created": 15,
  "processing_time": 2.45,
  "files_status": [
    {
      "filename": "document.pdf",
      "size": 1024000,
      "status": "success",
      "chunks": 8,
      "error": null
    }
  ],
  "hybrid_retriever_built": true
}
```

#### 4. Query Knowledge Base
```http
POST /query
```

**Request:**
```json
{
  "session_id": "sess_1642158234567_a1b2c3d4",
  "tab_id": "tab_1642158234_abc123",
  "query": "What is machine learning?",
  "domain": "education",
  "user_name": "Student",
  "top_k": 5,
  "rerank_top_k": 3,
  "enable_debug": true,
  "prompt_overrides": {
    "tone": "casual",
    "include_witty": true
  }
}
```

**Response:**
```json
{
  "success": true,
  "answer": "Great question! Machine learning is like teaching computers to learn patterns...",
  "raw_answer": "Machine learning is a subset of artificial intelligence...",
  "confidence": 87,
  "sources_count": 3,
  "processing_time": 1.23,
  "session_info": {
    "session_id": "sess_1642158234567_a1b2c3d4",
    "tab_id": "tab_1642158234_abc123",
    "user_name": "Student"
  },
  "prompt_info": {
    "domain": "education",
    "tone": "empathetic",
    "template_info": {
      "has_few_shot": true,
      "engagement_enabled": {
        "opener": true,
        "closer": true,
        "personalization": true
      }
    }
  },
  "retrieval_info": {
    "method": "hybrid",
    "documents_retrieved": 3,
    "hybrid_stats": {
      "dense_weight": 0.7,
      "sparse_methods": ["bm25", "tfidf"]
    }
  },
  "sources": [
    {
      "content": "Machine learning is a method of data analysis...",
      "metadata": {
        "source": "ml_textbook.pdf",
        "page": 1
      },
      "similarity_score": 0.89,
      "rerank_score": 0.92
    }
  ]
}
```

#### 5. Session Statistics
```http
GET /session/{session_id}/stats
```

**Response:**
```json
{
  "session_id": "sess_1642158234567_a1b2c3d4",
  "created_at": 1642158234.567,
  "last_accessed": 1642159234.567,
  "tabs_count": 2,
  "total_messages": 15,
  "documents_count": 3,
  "features": {
    "hybrid_retrieval": true,
    "flexible_prompts": true,
    "response_enhancement": true
  }
}
```

#### 6. Delete Session
```http
DELETE /session/{session_id}
```

**Response:**
```json
{
  "message": "Session sess_1642158234567_a1b2c3d4 deleted successfully"
}
```

#### 7. Available Domains
```http
GET /domains
```

**Response:**
```json
{
  "domains": ["default", "education", "technical", "customer_service"],
  "domain_configurations": {
    "default": {
      "tone": "professional",
      "include_witty": true,
      "temperature": 0.7,
      "max_tokens": 1000,
      "has_few_shot_examples": false,
      "few_shot_count": 0
    },
    "education": {
      "tone": "empathetic",
      "include_witty": true,
      "temperature": 0.8,
      "max_tokens": 1200,
      "has_few_shot_examples": true,
      "few_shot_count": 1
    }
  }
}
```

## 🎯 Domain-Specific Prompts

The API supports flexible prompt domains configured via YAML files:

### Creating Custom Domains

1. **Create YAML file in `prompts/` directory:**
```yaml
# prompts/medical.yaml
system: |
  You are a medical information assistant. Provide accurate medical information based on the context.
  
  Context: {context}
  Previous conversation: {history}
  
  Guidelines:
  - Always recommend consulting healthcare professionals
  - Be precise and evidence-based
  - Use appropriate medical terminology
  - Include disclaimers when necessary

user: "{query}"

few_shot_examples:
  - query: "What are symptoms of diabetes?"
    response: "Common symptoms of diabetes include increased thirst, frequent urination..."

metadata:
  tone: "professional"
  include_witty: false
  temperature: 0.5
  max_tokens: 1500
  engagement_rules:
    opener: true
    closer: true
    personalization: false
  seriousness_keywords:
    - "diagnosis"
    - "treatment"
    - "medication"
    - "surgery"
```

2. **Use in API calls:**
```json
{
  "query": "What are the symptoms of diabetes?",
  "domain": "medical"
}
```

## 🧪 Testing

### Run Test Suite

```bash
# Install test dependencies
pip install pytest pytest-asyncio httpx

# Run all tests
pytest backend/tests/ -v

# Run specific test categories
pytest backend/tests/test_api.py::TestSessionManagement -v
pytest backend/tests/test_api.py::TestDocumentProcessing -v
pytest backend/tests/test_api.py::TestQueryProcessing -v

# Run with coverage
pytest backend/tests/ --cov=backend --cov-report=html
```

### Test Categories

- **Health Checks**: Service status and monitoring
- **Session Management**: Create, read, update, delete sessions
- **Document Processing**: File upload, parsing, chunking
- **Query Processing**: Knowledge base queries with various options
- **Error Handling**: Validation, edge cases, error responses
- **Performance**: Concurrent usage, large documents
- **Integration**: End-to-end workflows

### Manual Testing with curl

```bash
# Health check
curl http://localhost:8000/health

# Create session
curl -X POST http://localhost:8000/session/new \
  -H "Content-Type: application/json" \
  -d '{"user_name": "Test User", "domain": "default"}'

# Upload document
curl -X POST "http://localhost:8000/upload?session_id=SESSION_ID&tab_id=TAB_ID" \
  -F "files=@document.pdf"

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "SESSION_ID",
    "tab_id": "TAB_ID", 
    "query": "What is this document about?",
    "enable_debug": true
  }'
```

## 🔧 Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | - | OpenAI API key (required) |
| `OPENAI_MODEL` | `gpt-4.1-mini` | OpenAI model to use |
| `REDIS_HOST` | `localhost` | Redis server host |
| `REDIS_PORT` | `6379` | Redis server port |
| `REDIS_DB` | `0` | Redis database number |
| `MILVUS_HOST` | `localhost` | Milvus server host |
| `MILVUS_PORT` | `19530` | Milvus server port |
| `SESSION_TIMEOUT` | `3600` | Session timeout in seconds |
| `ENABLE_RERANKING` | `true` | Enable document reranking |
| `CHUNK_SIZE` | `1000` | Document chunk size |
| `CHUNK_OVERLAP` | `200` | Chunk overlap size |

### Logging Configuration

```python
import logging

# Configure logging level
logging.basicConfig(level=logging.INFO)

# API logs to backend.log
# Access logs to stdout
```

## 🚀 Production Deployment

### Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Production Considerations

1. **Security**:
   - Implement authentication/authorization
   - Use HTTPS in production
   - Configure CORS properly
   - Rate limiting

2. **Performance**:
   - Use single worker for session consistency
   - Configure connection pooling
   - Implement caching strategies
   - Monitor resource usage

3. **Monitoring**:
   - Health check endpoints
   - Metrics collection
   - Error tracking
   - Log aggregation

4. **Scaling**:
   - Horizontal scaling with load balancer
   - Redis cluster for high availability
   - Milvus clustering
   - Background task queues

## 🔍 Troubleshooting

### Common Issues

1. **Redis Connection Failed**:
   ```bash
   # Check Redis status
   redis-cli ping
   
   # Check configuration
   echo $REDIS_HOST $REDIS_PORT
   ```

2. **Milvus Connection Failed**:
   ```bash
   # Check Milvus status
   docker ps | grep milvus
   
   # Restart Milvus
   docker restart milvus
   ```

3. **Document Processing Errors**:
   - Check file format support
   - Verify file size limits  
   - Review temporary file permissions

4. **Query Performance Issues**:
   - Check vector database indexing
   - Monitor embedding generation time
   - Review retrieval parameters

### Debug Mode

Enable debug mode for detailed error information:

```json
{
  "query": "test query",
  "enable_debug": true
}
```

This includes:
- Raw LLM responses
- Source document details
- Retrieval method information
- Processing time breakdowns

## 📝 API Changelog

### v2.0.0
- Enhanced session management with Redis
- Hybrid retrieval implementation
- Flexible prompt system with YAML configuration
- Comprehensive error handling
- Production-ready features

### v1.0.0  
- Basic RAG functionality
- Simple session management
- Document upload and processing
- Basic query interface

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details. 