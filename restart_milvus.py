#!/usr/bin/env python3
"""
Quick script to restart Milvus connection and clear any stuck channels.
"""

import logging
from src.document_chatbot.core.connection_manager import connection_manager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def restart_milvus():
    """Restart Milvus connection to fix channel issues."""
    try:
        # Get current connection status
        status = connection_manager.get_health_summary()
        logger.info(f"Current status: {status}")
        
        # Disconnect from Milvus
        logger.info("Disconnecting from Milvus...")
        try:
            from pymilvus import connections
            connections.disconnect("default")
            logger.info("Disconnected from Milvus")
        except Exception as e:
            logger.info(f"Disconnect note: {e}")
        
        # Reconnect
        logger.info("Reconnecting to Milvus...")
        connection_manager.initialize_milvus()
        
        # Check new status
        new_status = connection_manager.get_health_summary()
        logger.info(f"New status: {new_status}")
        
        logger.info("✅ Milvus restart complete!")
        
    except Exception as e:
        logger.error(f"Error restarting Milvus: {e}")

if __name__ == "__main__":
    restart_milvus()
