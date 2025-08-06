"""Document Chatbot - A framework for document-based question answering."""

__version__ = "0.1.0"

# Initialize logging
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)

logger = logging.getLogger(__name__)
