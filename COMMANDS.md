# Docker & System Commands Reference

## 🐳 Docker Commands

### Redis Setup
```bash
# Start Redis container
docker run -d --name redis-chatbot -p 6380:6379 redis:latest

# Check Redis status
docker ps | grep redis

# Connect to Redis CLI
docker exec -it redis-chatbot redis-cli

# Stop Redis
docker stop redis-chatbot

# Remove Redis container
docker rm redis-chatbot
```

### Milvus Setup
```bash
# Download Milvus docker-compose
curl -sfL https://raw.githubusercontent.com/milvus-io/milvus/master/scripts/standalone_embed.sh -o standalone_embed.sh

# Start Milvus standalone
bash standalone_embed.sh start

# Or manual Docker run
docker run -d --name milvus-standalone -p 19530:19530 -p 9091:9091 \
  -v milvus_data:/var/lib/milvus \
  milvusdb/milvus:latest

# Check Milvus status
docker ps | grep milvus

# Stop Milvus
bash standalone_embed.sh stop
# Or: docker stop milvus-standalone

# View Milvus logs
docker logs milvus-standalone
```

### Combined Setup (Recommended)
```bash
# Start both services
docker run -d --name redis-chatbot -p 6380:6379 redis:latest
docker run -d --name milvus-standalone -p 19530:19530 -p 9091:9091 \
  -v milvus_data:/var/lib/milvus \
  milvusdb/milvus:latest

# Check both are running
docker ps | grep -E "(redis|milvus)"
```

## 🚀 Backend Commands

### Start Backend
```bash
# Navigate to backend directory
cd backend

# Start the API server
python api.py

# Or with specific port
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### Kill Running Processes
```bash
# Windows PowerShell
Get-Process | Where-Object {$_.ProcessName -eq "python"}
Stop-Process -Id <PROCESS_ID> -Force

# Kill all Python processes (use with caution)
taskkill /F /IM python.exe
```

## 🧪 Testing Commands

### Quick Backend Test
```bash
python test_quick_fix.py
```

### Health Check
```bash
curl http://localhost:8000/health
```

### Manual API Test
```bash
# Create session
curl -X POST http://localhost:8000/session/new \
  -H "Content-Type: application/json" \
  -d '{"domain": "default"}'

# Upload document
curl -X POST "http://localhost:8000/upload?session_id=SESSION_ID&tab_id=TAB_ID" \
  -F "files=@your_document.pdf"

# Query
curl -X POST "http://localhost:8000/query?session_id=SESSION_ID&tab_id=TAB_ID" \
  -H "Content-Type: application/json" \
  -d '{"query": "your question here"}'
```

## 🔧 Troubleshooting

### Check Services
```bash
# Check if ports are in use
netstat -an | findstr :8000    # Backend
netstat -an | findstr :6380    # Redis  
netstat -an | findstr :19530   # Milvus

# Test connections
telnet localhost 6380   # Redis
telnet localhost 19530  # Milvus
```

### Docker Cleanup
```bash
# Remove all containers
docker container prune -f

# Remove all volumes
docker volume prune -f

# Full cleanup (nuclear option)
docker system prune -a -f
```

## 📝 Configuration

### Environment Variables
```bash
# Set in your environment or .env file
REDIS_HOST=localhost
REDIS_PORT=6380
MILVUS_HOST=localhost  
MILVUS_PORT=19530
OPENAI_API_KEY=your_key_here
```

### Default Ports
- **Backend API**: 8000
- **Redis**: 6380 (mapped from 6379)
- **Milvus**: 19530
- **Milvus Admin**: 9091
- **Frontend**: 3000 or 5173 (Vite dev server)