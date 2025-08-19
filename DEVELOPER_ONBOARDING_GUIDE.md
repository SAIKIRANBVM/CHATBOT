# 🚀 Complete Developer Onboarding Guide

> **The Ultimate Guide to Understanding and Working with the Document Chatbot System**

## 📋 Table of Contents

1. [🏗️ System Architecture Overview](#system-architecture-overview)
2. [🔧 Environment Setup](#environment-setup)
3. [🗄️ Database & Infrastructure](#database--infrastructure)
4. [🖥️ Backend Deep Dive](#backend-deep-dive)
5. [🎨 Frontend Architecture](#frontend-architecture)
6. [🧪 Testing Framework](#testing-framework)
7. [🚀 Deployment & Production](#deployment--production)
8. [🛠️ Development Workflow](#development-workflow)
9. [🔍 Troubleshooting Guide](#troubleshooting-guide)
10. [📚 API Documentation](#api-documentation)

---

## 🏗️ System Architecture Overview

### High-Level Architecture
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   Backend       │    │   Vector DB     │
│   (React/Next)  │◄──►│   (FastAPI)     │◄──►│   (Milvus)      │
│   Port: 3000    │    │   Port: 8000    │    │   Port: 19530   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Storybook     │    │   Redis Cache   │    │   Minio Storage │
│   Port: 6006    │    │   Port: 6379    │    │   Port: 9000    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Technology Stack

#### Frontend
- **Framework**: React 18 with Next.js 14
- **State Management**: Zustand + React Query
- **Styling**: Tailwind CSS + Design System Tokens
- **Testing**: Jest + React Testing Library + Playwright
- **Build Tool**: Vite
- **Documentation**: Storybook

#### Backend
- **Framework**: FastAPI (Python 3.12+)
- **Vector Database**: Milvus 2.3.9
- **Cache**: Redis
- **AI/ML**: OpenAI GPT-4, LangChain
- **Document Processing**: PyMuPDF, python-docx, pandas
- **Monitoring**: LangSmith (optional)

#### Infrastructure
- **Containerization**: Docker + Docker Compose
- **Vector Storage**: Milvus with etcd + MinIO
- **Session Management**: Redis
- **File Storage**: Local + MinIO object storage

---

## 🔧 Environment Setup

### Prerequisites
```bash
# Required software versions
Node.js >= 18.0.0
Python >= 3.12.0
Docker >= 20.10.0
Docker Compose >= 2.0.0
Git >= 2.30.0
```

### 1. Clone and Setup Project
```bash
# Clone repository
git clone <repository-url>
cd CHUNKING

# Verify directory structure
ls -la
# Should see: frontend/, backend/, src/, docker-compose.yaml, etc.
```

### 2. Environment Variables Setup
```bash
# Create .env file in project root (already in .gitignore)
cat > .env << 'EOF'
# Core Configuration
OPENAI_API_KEY=sk-your-api-key-here
OPENAI_MODEL=gpt-4o-mini
TEMPERATURE=0.7
HYBRID_ALPHA=0.7

# Vector Database (Milvus)
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_USER=
MILVUS_PASSWORD=
MILVUS_DB=default

# Document Processing
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# OCR Configuration
TESSERACT_PATH=C:\Program Files\Tesseract-OCR\tesseract.exe

# LangSmith Tracing (Optional)
LANGSMITH_API_KEY=llsv2_pt_your_key_here
LANGSMITH_PROJECT=chatbot
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
ENABLE_TRACING=true
TRACING_SAMPLE_RATE=1.0

# Development
DEBUG=true
LOG_LEVEL=INFO
EOF
```

### 3. Install Dependencies

#### Frontend Dependencies
```bash
cd frontend

# Install Node.js dependencies
npm install

# Install Playwright browsers (for E2E tests)
npx playwright install

# Verify installation
npm run type-check
```

#### Backend Dependencies
```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt

# Install additional development dependencies
pip install pytest pytest-cov black flake8 mypy
```

### 4. Install External Tools

#### Tesseract OCR (for PDF OCR support)
```bash
# Windows: Download from
# https://github.com/UB-Mannheim/tesseract/wiki
# Install to: C:\Program Files\Tesseract-OCR\

# macOS:
brew install tesseract

# Ubuntu/Debian:
sudo apt-get install tesseract-ocr
```

---

## 🗄️ Database & Infrastructure

### Milvus Vector Database

#### What is Milvus?
- **Purpose**: Stores and searches high-dimensional vectors (document embeddings)
- **Performance**: Handles millions of vectors with millisecond search times
- **Scalability**: Distributed architecture for production workloads

#### Start Milvus Stack
```bash
# Start all services (Milvus, etcd, MinIO, Attu admin UI)
docker-compose up -d

# Verify all containers are running
docker ps
# Should show: milvus-standalone, milvus-etcd, milvus-minio, milvus-attu

# Check logs
docker-compose logs -f standalone
```

#### Milvus Ports & Access
- **Milvus API**: `localhost:19530` (main database connection)
- **Milvus Admin UI (Attu)**: `http://localhost:3000`
- **MinIO Storage**: `localhost:9000` (admin: minioadmin/minioadmin)
- **etcd**: `localhost:2379` (metadata storage)

#### Milvus Admin UI (Attu)
```bash
# Access: http://localhost:3000
# Connection settings:
Host: standalone
Port: 19530
```

#### Collection Schema
```python
# Document chunks are stored as:
{
    "id": "doc_123_chunk_001",           # Unique identifier
    "vector": [0.1, 0.2, ..., 0.384],   # 384-dimensional embedding
    "content": "actual text content",    # Original text
    "metadata": {
        "source": "document.pdf",
        "page": 5,
        "chunk_index": 1,
        "session_id": "session_123",
        "domain": "technical"
    }
}
```

### Redis Session Management

#### Setup Redis
```bash
# Option 1: Use Docker
docker run -d -p 6379:6379 --name redis redis:alpine

# Option 2: Install locally
# Windows: Download from https://redis.io/downloads
# macOS: brew install redis
# Ubuntu: sudo apt-get install redis-server

# Test connection
redis-cli ping
# Should return: PONG
```

#### Redis Data Structure
```python
# Session data structure:
{
    "session:123": {
        "id": "session_123",
        "name": "My Chat Session",
        "created_at": "2024-01-15T10:30:00Z",
        "domain": "technical",
        "tabs": [
            {
                "id": "tab_001",
                "name": "Chat",
                "messages": [...],
                "documents": [...]
            }
        ]
    }
}
```

---

## 🖥️ Backend Deep Dive

### Project Structure
```
backend/
├── api.py                          # 🎯 Main FastAPI application
├── requirements.txt                # 📦 Python dependencies
src/document_chatbot/
├── config/
│   ├── settings.py                 # ⚙️ Configuration management
│   └── langsmith_config.py         # 📊 LangSmith tracing setup
├── core/
│   ├── enhanced_session_rag_pipeline.py  # 🧠 Main RAG pipeline
│   ├── session_manager.py          # 👥 Session management
│   ├── connection_manager.py       # 🔌 Database connections
│   ├── hybrid_retriever.py         # 🔍 Advanced search
│   └── prompt_templates.py         # 📝 AI prompts
├── utils/
│   ├── enhanced_document_loader.py # 📄 Document processing
│   ├── text_splitter.py           # ✂️ Text chunking
│   └── excel_processor.py         # 📊 Excel file handling
└── api/
    └── session_api.py             # 🌐 Session API endpoints
```

### Key Components Explained

#### 1. Enhanced Session RAG Pipeline (`enhanced_session_rag_pipeline.py`)
```python
class EnhancedSessionRAGPipeline:
    """
    The brain of the system - handles the complete RAG workflow:
    1. Document ingestion and processing
    2. Vector storage and retrieval
    3. Context-aware response generation
    4. Session and domain management
    """
    
    def __init__(self):
        self.document_loader = EnhancedDocumentLoader()  # Process docs
        self.text_splitter = DocumentSplitter()         # Chunk text
        self.vector_store = MilvusVectorStore()          # Store vectors
        self.llm = ChatOpenAI()                          # AI model
        self.session_manager = RedisSessionManager()     # Sessions
```

#### 2. Document Processing Pipeline
```python
# Document processing flow:
File Upload → EnhancedDocumentLoader → Text Splitter → Embeddings → Milvus

# Supported formats:
- PDF (with OCR fallback)
- Word (.docx, .doc)
- Excel (.xlsx, .xls) 
- Text (.txt, .md)
- CSV/TSV
- JSON/JSONL
- HTML/XML
```

#### 3. Session Management
```python
class RedisSessionManager:
    """
    Manages user sessions and conversation history:
    - Creates and tracks sessions
    - Stores conversation context
    - Manages document associations
    - Handles multi-tab conversations
    """
```

### Starting the Backend

#### Development Mode
```bash
cd backend

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Start with auto-reload
python api.py

# Alternative: Start with uvicorn directly
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

#### Production Mode
```bash
# Using gunicorn for production
gunicorn -w 4 -k uvicorn.workers.UvicornWorker api:app --bind 0.0.0.0:8000

# With custom configuration
gunicorn -c gunicorn.conf.py api:app
```

### API Endpoints Overview

#### Health & Status
- `GET /health` - System health check
- `GET /status` - Detailed system status

#### Session Management
- `POST /sessions` - Create new session
- `GET /sessions/{session_id}` - Get session details
- `DELETE /sessions/{session_id}` - Delete session

#### Document Management
- `POST /upload` - Upload documents
- `GET /documents` - List documents
- `DELETE /documents/{doc_id}` - Delete document

#### Chat & Query
- `POST /query` - Submit chat query
- `GET /sessions/{session_id}/history` - Get chat history

---

## 🎨 Frontend Architecture

### Project Structure
```
frontend/
├── src/
│   ├── shared/components/          # 🧩 Reusable components
│   │   ├── atoms/                  # Basic UI elements
│   │   │   ├── Button.tsx
│   │   │   ├── LoadingStates.tsx
│   │   │   └── ...
│   │   ├── molecules/              # Combined atoms
│   │   │   ├── ChatInput.tsx
│   │   │   ├── FileUpload.tsx
│   │   │   └── ...
│   │   └── organisms/              # Complex components
│   │       ├── ChatPanel.tsx
│   │       ├── SourcesPanel.tsx
│   │       └── NotebookLayout.tsx
│   ├── hooks/                      # 🎣 Custom React hooks
│   │   ├── useApi.ts              # API integration
│   │   ├── useChat.ts             # Chat functionality
│   │   └── useTranslation.ts      # Internationalization
│   ├── stores/                     # 🗄️ Global state management
│   │   ├── chatStore.ts           # Chat state
│   │   ├── documentStore.ts       # Document state
│   │   └── uiStore.ts             # UI state
│   ├── utils/                      # 🛠️ Utility functions
│   │   ├── cn.ts                  # Class name utility
│   │   ├── performance-core.ts    # Performance monitoring
│   │   └── ...
│   ├── design-system/              # 🎨 Design system
│   │   ├── tokens.ts              # Design tokens
│   │   └── utils.ts               # Design utilities
│   └── types/                      # 📝 TypeScript types
├── e2e/                           # 🎭 E2E tests
│   ├── chat-flow.spec.ts
│   └── fixtures/
├── .storybook/                    # 📚 Storybook configuration
└── public/                        # 📁 Static assets
```

### State Management Architecture

#### Zustand Stores
```typescript
// Chat Store - manages conversation state
interface ChatStore {
  messages: ChatMessage[];
  isLoading: boolean;
  currentSession: Session | null;
  addMessage: (message: ChatMessage) => void;
  clearMessages: () => void;
}

// Document Store - manages uploaded documents
interface DocumentStore {
  documents: Document[];
  selectedDocuments: string[];
  uploadProgress: number;
  addDocument: (doc: Document) => void;
  selectDocument: (id: string) => void;
}

// UI Store - manages UI state and settings
interface UIStore {
  language: string;
  theme: 'light' | 'dark';
  notifications: Notification[];
  setLanguage: (lang: string) => void;
  addNotification: (notification: Notification) => void;
}
```

#### React Query for Server State
```typescript
// API hooks using React Query
const useUploadDocuments = () => {
  return useMutation({
    mutationFn: uploadDocuments,
    onSuccess: (data) => {
      // Update document store
      data.documents.forEach(doc => addDocument(doc));
    },
    onError: (error) => {
      // Handle error
      addNotification({ type: 'error', message: error.message });
    }
  });
};
```

### Component Architecture (Atomic Design)

#### Atoms (Basic UI Elements)
```typescript
// Button component with variants
<Button variant="primary" size="md" isLoading={false}>
  Click me
</Button>

// Loading states
<Spinner size="md" color="primary" />
<ProgressBar value={75} showPercentage />
<Skeleton variant="text" width="100%" />
```

#### Molecules (Combined Atoms)
```typescript
// Chat input with send button
<ChatInput
  value={message}
  onChange={setMessage}
  onSend={handleSend}
  disabled={isLoading}
  maxLength={1000}
/>

// File upload with drag & drop
<FileUpload
  accept=".pdf,.docx,.txt"
  maxSize={10 * 1024 * 1024} // 10MB
  onUpload={handleUpload}
  multiple
/>
```

#### Organisms (Complex Components)
```typescript
// Main chat interface
<ChatPanel
  className="flex-1"
  autoFocus={true}
  maxMessageLength={1000}
  placeholder="Ask about your documents..."
/>

// Document management panel
<SourcesPanel
  className="w-80"
  maxDocuments={50}
  onDocumentsUploaded={handleDocumentsUploaded}
/>

// Complete layout
<NotebookLayout
  showSourcesPanel={true}
  sourcesPanelWidth="400px"
/>
```

### Starting the Frontend

#### Development Mode
```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
# Access: http://localhost:3000

# Start with specific port
npm run dev -- --port 3001
```

#### Production Build
```bash
# Build for production
npm run build

# Preview production build
npm run preview

# Serve built files
npx serve dist
```

### Design System

#### Design Tokens
```typescript
// Color tokens
const colors = {
  primary: {
    50: '#eff6ff',
    500: '#3b82f6',    // Default primary
    600: '#2563eb',
    900: '#1e3a8a',
  }
};

// Typography tokens
const typography = {
  fontSize: {
    sm: ['0.875rem', { lineHeight: '1.25rem' }],
    base: ['1rem', { lineHeight: '1.5rem' }],
    lg: ['1.125rem', { lineHeight: '1.75rem' }],
  }
};

// Usage in components
<Button className={cn(
  'bg-primary-600 text-white',
  'hover:bg-primary-700',
  'focus:ring-primary-500'
)}>
  Primary Button
</Button>
```

---

## 🧪 Testing Framework

### Frontend Testing Strategy

#### 1. Unit Tests (Jest + React Testing Library)
```bash
# Run all tests
npm test

# Run with coverage
npm run test:coverage

# Run specific test
npm test -- Button.test.tsx

# Watch mode
npm run test:watch
```

#### Test Structure Example
```typescript
// Component test example
describe('ChatPanel', () => {
  beforeEach(() => {
    render(
      <QueryClientProvider client={queryClient}>
        <ChatPanel />
      </QueryClientProvider>
    );
  });

  it('renders with proper accessibility attributes', () => {
    const input = screen.getByLabelText(/chat message input/i);
    expect(input).toHaveAttribute('aria-describedby');
    expect(input).toHaveAttribute('aria-invalid', 'false');
  });

  it('handles message sending correctly', async () => {
    const input = screen.getByLabelText(/chat message input/i);
    const sendButton = screen.getByRole('button', { name: /send/i });
    
    await user.type(input, 'Test message');
    await user.click(sendButton);
    
    expect(input).toHaveValue('');
  });
});
```

#### 2. E2E Tests (Playwright)
```bash
# Install Playwright
npx playwright install

# Run E2E tests
npm run test:e2e

# Run with UI
npx playwright test --ui

# Debug specific test
npx playwright test chat-flow.spec.ts --debug
```

#### E2E Test Example
```typescript
// Page Object Model
class ChatPage {
  constructor(private page: Page) {}
  
  get messageInput() { 
    return this.page.getByLabelText(/chat message input/i); 
  }
  
  async sendMessage(message: string) {
    await this.messageInput.fill(message);
    await this.page.getByRole('button', { name: /send/i }).click();
  }
}

// Test implementation
test('complete chat flow', async ({ page }) => {
  const chatPage = new ChatPage(page);
  
  await page.goto('http://localhost:3000');
  await chatPage.uploadDocument('test.pdf');
  await chatPage.sendMessage('What is this document about?');
  
  await expect(page.getByText('What is this document about?')).toBeVisible();
});
```

### Backend Testing

#### Unit Tests (pytest)
```bash
cd backend

# Run all tests
pytest tests/ -v

# Run with coverage
pytest --cov=document_chatbot tests/

# Run specific test
pytest tests/test_document_loader.py -v
```

#### Test Example
```python
# Backend test example
def test_enhanced_document_loader():
    loader = EnhancedDocumentLoader(chunk_size=500)
    
    # Test loading a text file
    documents, metadata = loader.load_document('test_files/sample.txt')
    
    assert len(documents) > 0
    assert metadata.filename == 'sample.txt'
    assert metadata.file_type == 'text'
    assert metadata.error_message is None

def test_session_management():
    session_mgr = RedisSessionManager()
    
    # Create session
    session = await session_mgr.create_session("test_domain")
    assert session.id is not None
    assert session.domain == "test_domain"
    
    # Retrieve session
    retrieved = await session_mgr.get_session(session.id)
    assert retrieved.id == session.id
```

---

## 🚀 Deployment & Production

### Docker Deployment

#### Production Docker Compose
```yaml
version: '3.8'
services:
  # Frontend
  frontend:
    build: ./frontend
    ports:
      - "3000:3000"
    environment:
      - NODE_ENV=production
      - NEXT_PUBLIC_API_URL=http://backend:8000
    depends_on:
      - backend

  # Backend
  backend:
    build: ./backend
    ports:
      - "8000:8000"
    environment:
      - ENVIRONMENT=production
      - MILVUS_HOST=milvus
      - REDIS_URL=redis://redis:6379
    depends_on:
      - milvus
      - redis
    volumes:
      - ./uploads:/app/uploads

  # Services (same as development)
  milvus:
    image: milvusdb/milvus:v2.3.9
    # ... same configuration

  redis:
    image: redis:alpine
    ports:
      - "6379:6379"
```

#### Production Environment Variables
```bash
# Production .env
NODE_ENV=production
ENVIRONMENT=production

# API URLs
NEXT_PUBLIC_API_URL=https://api.yourdomain.com
BACKEND_URL=https://api.yourdomain.com

# Database connections
MILVUS_HOST=milvus.yourdomain.com
REDIS_URL=redis://redis.yourdomain.com:6379

# Security
JWT_SECRET=your-super-secure-secret
CORS_ORIGINS=https://yourdomain.com,https://app.yourdomain.com

# Monitoring
LANGSMITH_PROJECT=production-chatbot
ENABLE_TRACING=false  # Only enable if needed
```

### Health Monitoring

#### Backend Health Checks
```python
@app.get("/health")
async def health_check():
    """Comprehensive health check endpoint."""
    checks = {
        "api": "healthy",
        "database": await check_milvus_connection(),
        "cache": await check_redis_connection(),
        "ai_service": await check_openai_connection(),
        "uptime": time.time() - app_start_time
    }
    
    all_healthy = all(
        status == "healthy" 
        for status in checks.values() 
        if isinstance(status, str)
    )
    
    return {
        "status": "healthy" if all_healthy else "unhealthy",
        "checks": checks,
        "timestamp": datetime.utcnow().isoformat()
    }
```

#### Frontend Performance Monitoring
```typescript
// Performance monitoring
import { performanceMonitor } from './utils/performance-core';

// Track component render times
export function useRenderPerformance(componentName: string) {
  useEffect(() => {
    const start = performance.now();
    return () => {
      const renderTime = performance.now() - start;
      performanceMonitor.recordMetric(
        `${componentName}.render`, 
        renderTime, 
        'render'
      );
    };
  });
}

// Track API call performance
const { trackAPI } = useAPIPerformance();

const fetchData = useCallback(async () => {
  return trackAPI('fetchDocuments', async () => {
    return await api.getDocuments();
  });
}, [trackAPI]);
```

---

## 🛠️ Development Workflow

### Daily Development Process

#### 1. Starting Development
```bash
# Terminal 1: Start infrastructure
docker-compose up -d

# Terminal 2: Start backend
cd backend
source venv/bin/activate  # or venv\Scripts\activate on Windows
python api.py

# Terminal 3: Start frontend
cd frontend
npm run dev

# Terminal 4: Start Storybook (optional)
cd frontend
npm run storybook
```

#### 2. Development URLs
- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **Storybook**: http://localhost:6006
- **Milvus Admin**: http://localhost:3000 (Attu)
- **MinIO Console**: http://localhost:9000

#### 3. Making Changes

##### Frontend Changes
```bash
# 1. Create component
touch src/shared/components/atoms/NewComponent.tsx

# 2. Write component with TypeScript
# 3. Add Storybook story
touch src/shared/components/atoms/NewComponent.stories.tsx

# 4. Write tests
touch src/shared/components/atoms/__tests__/NewComponent.test.tsx

# 5. Run tests
npm test -- NewComponent.test.tsx

# 6. Check Storybook
npm run storybook
```

##### Backend Changes
```bash
# 1. Make changes to Python files
# 2. Test imports
python -c "from your_module import YourClass; print('OK')"

# 3. Run tests
pytest tests/test_your_module.py -v

# 4. Check API docs
# Visit: http://localhost:8000/docs
```

#### 4. Pre-commit Checklist
```bash
# Frontend
cd frontend
npm run lint           # Check ESLint
npm run type-check     # Check TypeScript
npm test -- --watchAll=false  # Run tests
npm run build          # Test build

# Backend
cd backend
flake8 .              # Check Python style
mypy .                # Check types
pytest tests/ -v      # Run tests
```

### Git Workflow

#### Branch Strategy
```bash
# Create feature branch
git checkout -b feature/add-new-feature

# Make changes and commit
git add .
git commit -m "feat: add new feature with tests"

# Push and create PR
git push origin feature/add-new-feature
```

#### Commit Message Format
```
feat: add new document upload feature
fix: resolve memory leak in chat component
docs: update API documentation
test: add E2E tests for file upload
perf: optimize vector search performance
refactor: restructure component hierarchy
```

---

## 🔍 Troubleshooting Guide

### Common Issues & Solutions

#### 1. Milvus Connection Issues
```bash
# Problem: Cannot connect to Milvus
# Solution:
docker-compose ps  # Check if containers are running
docker-compose logs standalone  # Check Milvus logs

# If containers aren't running:
docker-compose down
docker-compose up -d

# If connection refused:
# Check if port 19530 is available
netstat -an | grep 19530
```

#### 2. Frontend Build Errors
```bash
# Problem: TypeScript compilation errors
# Solution:
npm run type-check  # See detailed errors

# Common fixes:
rm -rf node_modules .next
npm install

# Check for conflicting dependencies:
npm ls
```

#### 3. Backend Import Errors
```bash
# Problem: ModuleNotFoundError
# Solution:
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"  # Linux/Mac
set PYTHONPATH=%PYTHONPATH%;%cd%\src  # Windows

# Or verify virtual environment:
which python  # Should point to venv
pip list | grep document-chatbot
```

#### 4. Document Upload Failures
```bash
# Problem: Large file uploads fail
# Solution:
# 1. Check file size limits in backend/api.py
# 2. Verify disk space
# 3. Check network timeout settings

# Debug:
tail -f backend.log  # Watch backend logs
# Check browser network tab for request details
```

#### 5. Performance Issues
```bash
# Problem: Slow response times
# Solutions:

# Frontend:
npm run build -- --analyze  # Check bundle size
# Enable performance monitoring in browser DevTools

# Backend:
# Check Milvus performance:
docker stats milvus-standalone

# Check Redis performance:
redis-cli --latency-history

# Monitor Python memory:
python -m memory_profiler your_script.py
```

### Debug Commands

#### System Health Check
```bash
# Full system status
curl http://localhost:8000/health

# Milvus health
curl http://localhost:9091/health

# Redis health
redis-cli ping

# Check all ports
netstat -tulpn | grep -E "(3000|8000|19530|6379|9000)"
```

#### Log Analysis
```bash
# Backend logs
tail -f backend/app.log

# Docker logs
docker-compose logs -f standalone
docker-compose logs -f redis

# Frontend logs (in browser console)
# Enable verbose logging:
localStorage.setItem('debug', 'true')
```

---

## 📚 API Documentation

### Authentication
```typescript
// API calls include session management
const config = {
  baseURL: 'http://localhost:8000',
  headers: {
    'Content-Type': 'application/json',
    'X-Session-ID': sessionId,  // Optional session tracking
  }
};
```

### Core Endpoints

#### Session Management
```typescript
// Create new session
POST /sessions
{
  "domain": "technical",
  "name": "My Chat Session"
}
Response: {
  "id": "session_123",
  "domain": "technical",
  "name": "My Chat Session",
  "created_at": "2024-01-15T10:30:00Z"
}

// Get session details
GET /sessions/{session_id}
Response: {
  "id": "session_123",
  "tabs": [...],
  "documents": [...],
  "created_at": "2024-01-15T10:30:00Z"
}
```

#### Document Upload
```typescript
// Upload documents
POST /upload
Content-Type: multipart/form-data
{
  "files": [File, File, ...],
  "session_id": "session_123",
  "tab_id": "tab_001"
}
Response: {
  "documents": [
    {
      "id": "doc_123",
      "filename": "document.pdf",
      "status": "processed",
      "chunks": 15
    }
  ],
  "processing_time": 2.5
}
```

#### Chat Query
```typescript
// Submit chat query
POST /query
{
  "query": "What is the main topic of the document?",
  "session_id": "session_123",
  "tab_id": "tab_001",
  "domain": "technical"
}
Response: {
  "response": "The main topic is...",
  "sources": [
    {
      "content": "relevant text snippet",
      "source": "document.pdf",
      "page": 5,
      "confidence": 0.95
    }
  ],
  "processing_time": 1.2
}
```

### Error Handling
```typescript
// Standard error response format
{
  "error": {
    "code": "DOCUMENT_PROCESSING_ERROR",
    "message": "Failed to process PDF file",
    "details": {
      "filename": "document.pdf",
      "error_type": "OCR_FAILURE"
    }
  },
  "timestamp": "2024-01-15T10:30:00Z"
}

// HTTP Status Codes:
// 200 - Success
// 400 - Bad Request (invalid input)
// 404 - Not Found (session/document not found)
// 413 - Payload Too Large (file too big)
// 500 - Internal Server Error
```

---

## 🎯 Quick Start Checklist

### For New Developers

#### Day 1: Environment Setup
- [ ] Clone repository
- [ ] Install Node.js, Python, Docker
- [ ] Create .env file with API keys
- [ ] Start Milvus with `docker-compose up -d`
- [ ] Install frontend dependencies: `cd frontend && npm install`
- [ ] Install backend dependencies: `cd backend && pip install -r requirements.txt`
- [ ] Test frontend: `npm run dev`
- [ ] Test backend: `python api.py`

#### Day 2: Understanding the System
- [ ] Read this documentation completely
- [ ] Explore the codebase structure
- [ ] Run all tests: `npm test` and `pytest`
- [ ] Upload a test document and ask a question
- [ ] Check Milvus admin UI at http://localhost:3000
- [ ] Explore API docs at http://localhost:8000/docs

#### Day 3: First Contribution
- [ ] Pick a small feature or bug fix
- [ ] Create a feature branch
- [ ] Make changes with tests
- [ ] Run pre-commit checks
- [ ] Submit pull request

### Emergency Contacts & Resources

#### When Things Go Wrong
1. **Check this documentation first**
2. **Look at error logs** (backend logs, browser console)
3. **Search existing issues** in the repository
4. **Ask the team** in Slack/Discord
5. **Create detailed bug report** with reproduction steps

#### Useful Commands Reference
```bash
# Reset everything
docker-compose down -v && docker-compose up -d
rm -rf frontend/node_modules && cd frontend && npm install
rm -rf backend/venv && cd backend && python -m venv venv && pip install -r requirements.txt

# Quick health check
curl http://localhost:8000/health && echo "Backend OK"
curl http://localhost:3000 && echo "Frontend OK"
docker ps | grep milvus && echo "Milvus OK"
```

---

> **Remember**: This is a living document. Keep it updated as the system evolves! 🚀

**Happy coding!** 🎉
