#!/usr/bin/env python3
"""Run the Document Chatbot API server."""
import os
import sys
import uvicorn
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from document_chatbot.api.session_api import app

if __name__ == "__main__":
    # Configuration
    host = os.getenv("API_HOST", "127.0.0.1")
    port = int(os.getenv("API_PORT", "8000"))
    debug = os.getenv("DEBUG", "false").lower() == "true"
    
    print(f"🚀 Starting Document Chatbot API on {host}:{port}")
    print(f"📚 Debug mode: {debug}")
    print(f"🔗 API docs will be available at: http://{host}:{port}/docs")
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        reload=debug,
        log_level="info" if not debug else "debug"
    ) 