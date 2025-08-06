"""WebSocket connection manager with enhanced error handling and connection management."""
import json
import logging
import asyncio
from typing import Dict, Optional
from fastapi import WebSocket, WebSocketDisconnect, status
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

class ConnectionManager:
    """Manage active WebSocket connections with enhanced error handling."""
    
    def __init__(self):
        """Initialize connection manager with connection tracking."""
        self.active_connections: Dict[str, WebSocket] = {}
        self.connection_times: Dict[str, datetime] = {}
        self.connection_attempts: Dict[str, int] = {}
        logger.info("Initialized WebSocket connection manager")
    
    async def connect(self, websocket: WebSocket, client_id: str, max_attempts: int = 3):
        """
        Connect a new client with rate limiting and connection tracking.
        
        Args:
            websocket: The WebSocket connection
            client_id: Unique client identifier
            max_attempts: Maximum number of connection attempts before blocking
        """
        try:
            # Check if client has exceeded max attempts
            attempts = self.connection_attempts.get(client_id, 0) + 1
            self.connection_attempts[client_id] = attempts
            
            if attempts > max_attempts:
                error_msg = "Too many connection attempts. Please try again later."
                logger.warning(f"Blocking {client_id} - {error_msg}")
                await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=error_msg)
                return False
                
            # Accept the connection
            await websocket.accept()
            
            # Track the connection
            self.active_connections[client_id] = websocket
            self.connection_times[client_id] = datetime.now(timezone.utc)
            self.connection_attempts[client_id] = 0  # Reset attempts on successful connection
            
            logger.info(f"Client {client_id} connected successfully (attempt {attempts})")
            
            # Send welcome message
            await self.send_message(
                client_id,
                {
                    "type": "system",
                    "content": "Connected to server",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "client_id": client_id
                }
            )
            return True
            
        except Exception as e:
            logger.error(f"Error accepting connection from {client_id}: {str(e)}", exc_info=True)
            try:
                await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
            except Exception:
                pass
            return False
    
    def disconnect(self, client_id: str):
        """Disconnect a client and clean up resources."""
        try:
            if client_id in self.active_connections:
                del self.active_connections[client_id]
                del self.connection_times[client_id]
                if client_id in self.connection_attempts:
                    del self.connection_attempts[client_id]
                logger.info(f"Client {client_id} disconnected and cleaned up")
        except Exception as e:
            logger.error(f"Error disconnecting client {client_id}: {str(e)}", exc_info=True)
    
    async def send_message(self, client_id: str, message: dict):
        """
        Send a JSON message to a specific client.
        
        Args:
            client_id: The client ID to send the message to
            message: Dictionary containing the message data
        """
        try:
            if client_id in self.active_connections:
                websocket = self.active_connections[client_id]
                await websocket.send_json(message)
        except WebSocketDisconnect:
            logger.info(f"Client {client_id} disconnected during send")
            self.disconnect(client_id)
            raise
        except Exception as e:
            logger.error(f"Error sending message to {client_id}: {str(e)}", exc_info=True)
            self.disconnect(client_id)
    
    async def send_error(self, client_id: str, error_message: str, error_code: str = "error"):
        """Send an error message to a client."""
        error_data = {
            "type": "error",
            "code": error_code,
            "message": error_message,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        await self.send_message(client_id, error_data)
    
    async def send_ping(self, client_id: str):
        """Send a ping to check if client is still connected."""
        try:
            if client_id in self.active_connections:
                websocket = self.active_connections[client_id]
                await websocket.send_json({"type": "ping", "timestamp": datetime.now(timezone.utc).isoformat()})
        except Exception as e:
            logger.warning(f"Ping failed for {client_id}: {str(e)}")
            self.disconnect(client_id)
    
    def get_connection_info(self, client_id: str) -> Optional[dict]:
        """Get information about a connection."""
        if client_id not in self.active_connections:
            return None
            
        return {
            "client_id": client_id,
            "connected_since": self.connection_times.get(client_id),
            "is_active": client_id in self.active_connections,
            "connection_attempts": self.connection_attempts.get(client_id, 0)
        }

# Global connection manager instance
manager = ConnectionManager()