"""Core configuration and shared utilities."""

from app.core.config import Settings, get_settings
from app.core.qa_engine import QAEngine, QAResult

__all__ = ["Settings", "get_settings", "QAEngine", "QAResult"]
