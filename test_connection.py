#!/usr/bin/env python3
"""Test script to verify both backend and frontend are running."""

import requests
import sys
from typing import Tuple

def test_backend() -> Tuple[bool, str]:
    """Test if backend is running on port 8000."""
    try:
        response = requests.get("http://localhost:8000/health", timeout=10)
        if response.status_code == 200:
            return True, "ONLINE"
        else:
            return False, f"HTTP {response.status_code}"
    except Exception as e:
        return False, f"OFFLINE - {str(e)}"

def test_frontend() -> Tuple[bool, str]:
    """Test if frontend is running on port 3000."""
    try:
        # Increase timeout for frontend as Next.js can be slower
        response = requests.get("http://localhost:3000", timeout=15)
        if response.status_code == 200:
            return True, "ONLINE"
        else:
            return False, f"HTTP {response.status_code}"
    except Exception as e:
        return False, f"OFFLINE - {str(e)}"

def main():
    """Test both services and provide status report."""
    print("🔍 Testing server connections...")
    print()
    
    # Test backend
    backend_ok, backend_status = test_backend()
    backend_icon = "✅" if backend_ok else "❌"
    print(f"{backend_icon} Backend (Port 8000): {backend_status}")
    
    # Test frontend
    frontend_ok, frontend_status = test_frontend()
    frontend_icon = "✅" if frontend_ok else "❌"
    print(f"{frontend_icon} Frontend (Port 3000): {frontend_status}")
    
    print("=" * 50)
    
    # Overall status
    if backend_ok and frontend_ok:
        print("🎉 Both services are running successfully!")
        print("   Frontend: http://localhost:3000")
        print("   Backend API: http://localhost:8000/docs")
        sys.exit(0)
    elif backend_ok and not frontend_ok:
        print("⚠️  Backend is running but frontend is not ready yet.")
        print("   Frontend may still be starting up...")
        sys.exit(1)
    elif not backend_ok and frontend_ok:
        print("⚠️  Frontend is running but backend is down.")
        print("   Please start the backend server.")
        sys.exit(1)
    else:
        print("🚨 Both services are down!")
        print("   Please start both servers:")
        print("   Backend: cd backend && uvicorn api:app --reload --port 8000")
        print("   Frontend: cd frontend && npm run dev")
        sys.exit(2)

if __name__ == "__main__":
    main() 