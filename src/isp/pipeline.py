"""Backward-compatible pipeline import path."""

from .core.pipeline import ISPipeline
from .core.trace import TraceEvent

__all__ = ["ISPipeline", "TraceEvent"]
