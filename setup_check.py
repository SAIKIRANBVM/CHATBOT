#!/usr/bin/env python3
"""Setup validation script for Document Chatbot."""

import os
import sys
from pathlib import Path
import warnings

def check_environment():
    """Check if the environment is properly configured."""
    print("🔍 Checking Document Chatbot Environment...\n")
    
    issues = []
    
    # Check Python version
    python_version = sys.version_info
    print(f"✓ Python Version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check .env file
    env_file = Path(".env")
    if env_file.exists():
        print("✓ .env file found")
    else:
        print("❌ .env file not found")
        issues.append("Create .env file from env.example")
    
    # Check critical environment variables
    critical_vars = {
        "OPENAI_API_KEY": "Your OpenAI API key",
        "MILVUS_HOST": "Milvus server host (default: localhost)",
        "MILVUS_PORT": "Milvus server port (default: 19530)"
    }
    
    print("\n📋 Environment Variables:")
    for var, description in critical_vars.items():
        value = os.getenv(var)
        if value:
            if var == "OPENAI_API_KEY":
                print(f"✓ {var}: {value[:8]}...")
            else:
                print(f"✓ {var}: {value}")
        else:
            print(f"❌ {var}: Not set ({description})")
            if var == "OPENAI_API_KEY":
                issues.append(f"Set {var} in .env file")
    
    # Check optional settings
    optional_vars = {
        "LANGSMITH_API_KEY": "For LangSmith tracing (optional)",
        "ENABLE_TRACING": "Enable/disable tracing (default: false)",
        "ENABLE_RERANKING": "Enable/disable reranking (default: true)",
        "CHUNK_SIZE": "Document chunk size (default: 1000)",
        "TESSERACT_PATH": "Path to Tesseract OCR executable"
    }
    
    print("\n⚙️ Optional Settings:")
    for var, description in optional_vars.items():
        value = os.getenv(var)
        if value:
            if var == "LANGSMITH_API_KEY":
                print(f"✓ {var}: {value[:8]}...")
            else:
                print(f"✓ {var}: {value}")
        else:
            print(f"  {var}: Not set ({description})")
    
    # Check imports
    print("\n📦 Package Dependencies:")
    packages = [
        ("streamlit", "Streamlit UI"),
        ("langchain", "LangChain framework"),
        ("openai", "OpenAI API"),
        ("pymilvus", "Milvus vector database"),
        ("sentence_transformers", "Sentence transformers for embeddings"),
        ("PyMuPDF", "PDF processing"),
        ("pytesseract", "OCR support"),
        ("pydantic", "Configuration management")
    ]
    
    for package, description in packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"✓ {package}: Available")
        except ImportError:
            print(f"❌ {package}: Missing ({description})")
            issues.append(f"Install {package}: pip install {package}")
    
    # Check Milvus connection (if configured)
    milvus_host = os.getenv("MILVUS_HOST", "localhost")
    milvus_port = os.getenv("MILVUS_PORT", "19530")
    
    print(f"\n🗄️ Milvus Database Connection:")
    try:
        from pymilvus import connections, utility
        connections.connect("test", host=milvus_host, port=milvus_port)
        print(f"✓ Connected to Milvus at {milvus_host}:{milvus_port}")
        connections.disconnect("test")
    except Exception as e:
        print(f"❌ Failed to connect to Milvus: {e}")
        issues.append("Start Milvus: docker-compose up -d")
    
    # Summary
    print("\n" + "="*50)
    if issues:
        print("❌ Issues found:")
        for i, issue in enumerate(issues, 1):
            print(f"{i}. {issue}")
        print("\n📋 Setup Instructions:")
        print("1. Copy env.example to .env: cp env.example .env")
        print("2. Edit .env file with your API keys and settings")
        print("3. Install missing packages: pip install -r requirements.txt")
        print("4. Start Milvus: docker-compose up -d")
    else:
        print("✅ Environment is properly configured!")
        print("🚀 Ready to run: streamlit run app.py")
    
    return len(issues) == 0

if __name__ == "__main__":
    # Load environment
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        print("❌ python-dotenv not installed. Run: pip install python-dotenv")
        sys.exit(1)
    
    success = check_environment()
    sys.exit(0 if success else 1) 