"""Streaming module for OpenAI responses."""

import json
import logging
import asyncio
from typing import AsyncGenerator, List, Dict, Any
from openai import AsyncOpenAI
from fastapi import WebSocketDisconnect, status

from document_chatbot.config.settings import settings
from websocket_manager import manager

logger = logging.getLogger(__name__)

# Initialize OpenAI client
client = AsyncOpenAI(api_key=settings.openai_api_key)

async def stream_openai_response(
    client_id: str,
    messages: List[Dict[str, str]]
) -> AsyncGenerator[str, None]:
    """Stream OpenAI chat completion response."""
    try:
        # Call OpenAI API with streaming
        stream = await client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=messages,
            stream=True
        )

        full_response = ""
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                full_response += content

                # Send chunk to client
                try:
                    await manager.send_message(
                        client_id,
                        json.dumps({
                            "type": "chunk",
                            "content": content
                        })
                    )
                    yield content
                except WebSocketDisconnect:
                    logger.info(f"Client {client_id} disconnected during streaming")
                    manager.disconnect(client_id)
                    break

        # Send complete message if client is still connected
        if client_id in manager.active_connections:
            await manager.send_message(
                client_id,
                json.dumps({
                    "type": "complete",
                    "content": full_response
                })
            )
            yield full_response

    except WebSocketDisconnect:
        logger.info(f"Client {client_id} disconnected during streaming")
        manager.disconnect(client_id)
    except Exception as e:
        logger.error(f"Error streaming response: {e}")
        try:
            await manager.send_message(
                client_id,
                json.dumps({
                    "type": "error",
                    "content": str(e)
                })
            )
        except Exception:
            pass