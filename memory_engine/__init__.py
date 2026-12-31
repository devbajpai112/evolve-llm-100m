"""Memory engine for Evolve-LLM: persistent vector memory, personality, and pruning."""

from .vector_store import LocalVectorStore, MemoryItem, multilingual_hash_embed
from .personality import PersonalityEngine
from .memory_pruning import MemoryPruner

__all__ = [
    "LocalVectorStore",
    "MemoryItem",
    "multilingual_hash_embed",
    "PersonalityEngine",
    "MemoryPruner",
]
