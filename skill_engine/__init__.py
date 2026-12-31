"""Skill engine for Evolve-LLM: web learning, safe tool execution, and auto-updates."""

from .web_scraper import WebScraper, chunk_text
from .tool_executor import SafeToolExecutor
from .auto_updater import AutoSkillUpdater, DEFAULT_TOPICS

__all__ = [
    "WebScraper",
    "chunk_text",
    "SafeToolExecutor",
    "AutoSkillUpdater",
    "DEFAULT_TOPICS",
]
