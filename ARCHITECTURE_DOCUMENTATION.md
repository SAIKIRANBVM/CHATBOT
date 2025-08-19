# 🏗️ **RAG System Architecture Documentation**

## 📋 **System Overview**

This is a comprehensive Retrieval-Augmented Generation (RAG) system with advanced hybrid prompting, multi-modal document processing, and session-based management.

## 🎯 **Key Features**

### **🧠 Advanced AI Capabilities**
- **Hybrid Prompting System**: Chain-of-Thought + Few-Shot examples
- **Question Complexity Detection**: Simple, Moderate, Complex
- **Dynamic Prompt Selection**: Automatically adapts to question type
- **BAAI Reranking**: State-of-the-art document relevance scoring

### **📊 Dual Retrieval System**
- **Milvus Vector Database**: Cosine similarity for semantic search
- **BM25 Sparse Retrieval**: Keyword-based sparse retrieval
- **Hybrid Combination**: Best of both dense and sparse methods
- **Session-Specific Collections**: Isolated per conversation

### **📄 Multi-Modal Document Processing**
- **PDF**: PyMuPDF for text extraction
- **DOCX**: python-docx for Word documents
- **Excel**: pandas for CSV/XLSX files
- **OCR**: pytesseract for image text extraction
- **Chunking**: Semantic chunking with 1000/200 overlap

## 🔄 **Complete Architecture Flow**

### **1. Frontend Layer (React + TypeScript)**
```
React UI → ChatPanel → API Gateway
     ↓
SourcesPanel → DocumentUpload → FastAPI
```

### **2. Document Processing Pipeline**
```
File Upload → EnhancedDocumentLoader → DocumentSplitter → Embeddings
     ↓              ↓                      ↓              ↓
   Format        Extract Text          Chunk Text    Generate Vectors
  Detection                                              (384-dim)
```

### **3. Storage Architecture**
```
Documents → [Milvus Vector DB] ← Session Collections
    ↓              ↓                     ↓
BM25 Index → [Redis Cache] ← Session Management
```

### **4. Query Processing Pipeline**
```
User Query → Complexity Detection → Prompt Selection
     ↓              ↓                    ↓
Hybrid Retrieval → BAAI Reranker → GPT-4.1-mini
     ↓              ↓                    ↓
[Milvus + BM25] → Top Documents → Generated Answer
```

## 🧩 **Component Details**

### **Frontend Components**

#### **ChatPanel.tsx**
- **Purpose**: Main chat interface
- **Features**: Real-time messaging, complexity-aware prompting
- **Optimizations**: React.memo, useCallback, useMemo
- **Accessibility**: ARIA labels, keyboard navigation

#### **SourcesPanel.tsx**
- **Purpose**: Document management and upload
- **Features**: Multi-file upload, selection tracking, validation
- **File Limits**: 10 files max, 10MB each, validated types
- **Real-time Updates**: Upload progress, document status

### **Backend Components**

#### **EnhancedSessionRAGPipeline**
- **Purpose**: Core RAG orchestration
- **Features**: Session management, hybrid retrieval, prompting
- **Architecture**: Microservice-style with dependency injection
- **Error Handling**: Graceful degradation, fallback mechanisms

#### **HybridPromptingSystem**
- **Purpose**: Intelligent prompt generation
- **Complexity Detection**: Keyword analysis + structure patterns
- **Prompt Types**:
  - **Simple**: Direct factual questions
  - **Moderate**: Analytical questions with structure
  - **Complex**: Multi-step reasoning with Chain-of-Thought

#### **DocumentProcessor**
- **Purpose**: Vector operations and search
- **Embedding Model**: SentenceTransformer (all-MiniLM-L6-v2)
- **Search Methods**: `search()`, `search_similar()`
- **Collection Management**: Dynamic schema creation

## 🗄️ **Database Architecture**

### **Milvus Vector Database**
```
Collections:
├── document_chunks (global)
└── session_{session_id}_{tab_id} (isolated per session)

Schema:
├── id: VARCHAR(64) PRIMARY KEY
├── text: VARCHAR(65535)
├── embedding: FLOAT_VECTOR(384)
└── metadata: JSON
```

### **Redis Session Store**
```
Keys:
├── session:{session_id}:info
├── session:{session_id}:tab:{tab_id}:documents
├── session:{session_id}:tab:{tab_id}:messages
└── session:{session_id}:tab:{tab_id}:bm25_index
```

## 🔍 **Retrieval Strategy**

### **Hybrid Retrieval Process**
1. **Query Expansion**: Add context for specific references (tiers, steps)
2. **Parallel Retrieval**:
   - Milvus: Semantic similarity search (cosine)
   - BM25: Keyword-based sparse retrieval
3. **Result Combination**: Deduplicate by content hash
4. **BAAI Reranking**: Relevance-based final scoring

### **Prompt Engineering**

#### **Simple Questions** (Direct Facts)
```
User: What is tier 1?
System: Direct answer with specific facts from context
```

#### **Moderate Questions** (Structured Analysis)
```
User: How do tier 1 and tier 2 differ?
System: Bullet-pointed comparison with clear structure
```

#### **Complex Questions** (Chain-of-Thought)
```
User: Develop a comprehensive attendance strategy
System: 
**Thinking Process:**
1. Analyze the problem components
2. Consider available interventions
3. Design implementation phases

**Final Answer:**
[Structured multi-phase strategy]
```

## 🚀 **Performance Optimizations**

### **Frontend**
- **Component Memoization**: React.memo on all major components
- **Callback Optimization**: useCallback for event handlers
- **State Optimization**: useMemo for computed values
- **Code Splitting**: Dynamic imports for large components

### **Backend**
- **Connection Pooling**: Persistent Milvus/Redis connections
- **Embedding Caching**: Disk-based cache for repeated queries
- **Batch Processing**: Efficient document chunking
- **Session Isolation**: Per-session collections prevent data mixing

## 🔒 **Security & Reliability**

### **Error Handling**
- **Graceful Degradation**: System continues if one component fails
- **Fallback Mechanisms**: Redis/Milvus connection fallbacks
- **Comprehensive Logging**: Detailed error tracking
- **Health Monitoring**: Service status endpoints

### **Data Isolation**
- **Session-Specific Collections**: No data leakage between users
- **Temporary File Cleanup**: Automatic upload cleanup
- **Memory Management**: Efficient document processing

## 📊 **Monitoring & Health**

### **Health Endpoint** (`/health`)
```json
{
  "status": "healthy",
  "services": {
    "redis": {"status": "healthy"},
    "milvus": {"status": "healthy"},
    "rag_pipeline": {"status": "healthy"},
    "session_manager": {"status": "healthy"}
  },
  "uptime": 1036.59
}
```

### **Service Dependencies**
- **Redis**: Session storage, BM25 indexes
- **Milvus**: Vector storage, similarity search
- **OpenAI**: LLM generation
- **External**: MinIO (storage), Etcd (coordination), Attu (admin)

## 🛠️ **Development & Testing**

### **Testing Strategy**
- **Unit Tests**: Individual component testing
- **Integration Tests**: End-to-end pipeline testing
- **Performance Tests**: Load testing for concurrent users
- **API Tests**: Automated endpoint validation

### **Deployment Architecture**
```
Docker Compose:
├── Milvus (Port 19530)
├── Redis (Port 6380)
├── MinIO (Port 9001)
├── Etcd (Port 2379)
├── Attu Admin (Port 8001)
└── FastAPI Backend (Port 8000)
```

## 🔧 **Configuration**

### **Environment Variables**
```bash
OPENAI_API_KEY=your_key_here
REDIS_HOST=localhost
REDIS_PORT=6380
MILVUS_HOST=localhost
MILVUS_PORT=19530
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

### **Model Configuration**
- **Embedding Model**: all-MiniLM-L6-v2 (384 dimensions)
- **LLM Model**: GPT-4.1-mini (temperature: 0.7)
- **Reranker**: BAAI/bge-reranker-v2-m3
- **Vector Index**: IVF_FLAT with L2 distance

## 📈 **Scalability Considerations**

### **Horizontal Scaling**
- **Stateless Backend**: Can run multiple API instances
- **Session Isolation**: No shared state between sessions
- **Database Clustering**: Milvus and Redis support clustering

### **Performance Tuning**
- **Batch Size**: Configurable document processing batches
- **Connection Pools**: Optimized database connections
- **Caching Strategy**: Multi-level caching (embedding, results)
- **Index Optimization**: IVF_FLAT with tunable parameters

## 🎯 **Key Improvements Made**

### **Fixed Critical Issues**
1. ✅ **Missing Method**: Added `search_similar()` to DocumentProcessor
2. ✅ **Milvus Schema**: Fixed dynamic field schema for session collections
3. ✅ **Response Quality**: Removed aggressive formatting that destroyed content
4. ✅ **Connection Fallbacks**: Robust Redis/Milvus connection handling
5. ✅ **Indentation Errors**: Fixed Python syntax issues

### **Enhanced Features**
1. 🧠 **Hybrid Prompting**: Chain-of-Thought + Few-Shot examples
2. 🔍 **Dual Retrieval**: Milvus (dense) + BM25 (sparse) combination
3. 📊 **Session Isolation**: Per-session Milvus collections
4. 🎯 **Complexity Detection**: Automatic prompt selection
5. 🔄 **BAAI Reranking**: State-of-the-art relevance scoring

## 🎉 **System Status**

**✅ ALL CRITICAL ISSUES RESOLVED:**
- Backend starts successfully
- Document upload working
- Session management functional  
- Query processing operational
- Hybrid retrieval system active
- Prompting system optimized

The system is now production-ready with enterprise-grade reliability and performance!
