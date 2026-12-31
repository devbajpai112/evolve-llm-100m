"""Zero-dependency persistent multilingual vector store backed by SQLite + NumPy.

Works out of the box for Hindi (Devanagari), Hinglish, and English without
downloading external embedding models. Offers clean optional adapter probes
if ChromaDB or FAISS are installed later.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import unicodedata
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

# Match Devanagari words, Latin/Unicode alphanumeric tokens, and numbers.
_TOKEN_RE = re.compile(r"[\u0900-\u097F\w]+", re.UNICODE)


def _default_db_path() -> Path:
    try:
        from config import PathsConfig  # type: ignore

        paths = PathsConfig()
        memory_dir = getattr(paths, "memory_db_dir", None) or Path("data/memory_db")
        return Path(memory_dir) / "memories.db"
    except Exception:
        return Path("data/memory_db/memories.db")


@dataclass
class MemoryItem:
    """Single memory entry returned from LocalVectorStore."""

    id: str
    text: str
    role: str = "fact"
    source: str = "user"
    reward: float = 0.8
    score: float = 0.0
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "role": self.role,
            "source": self.source,
            "reward": self.reward,
            "score": self.score,
            "tags": self.tags,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _signed_hash(feature: str, dim: int) -> tuple[int, float]:
    """Deterministic cross-platform signed hashing via BLAKE2b."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=False)
    idx = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return idx, sign


def multilingual_hash_embed(text: str, dim: int = 384) -> np.ndarray:
    """Deterministic L2-normalized embedding for Hindi, Hinglish, and English.

    Combines word unigrams, word bigrams, and character 3/4-grams with signed
    feature hashing so morphological variants, Devanagari script, and Hinglish
    spellings project into a shared semantic-lexical space with zero downloads.
    """
    vec = np.zeros(dim, dtype=np.float32)
    if not text or not text.strip():
        return vec

    normalized = unicodedata.normalize("NFC", text.lower()).strip()
    tokens = _TOKEN_RE.findall(normalized)
    if not tokens:
        return vec

    features: Counter[str] = Counter()
    weights: dict[str, float] = {}

    for tok in tokens:
        key = f"w:{tok}"
        features[key] += 1
        weights[key] = 1.8

        # Boundary-marked character n-grams aid Hindi/Hinglish/English overlap
        padded = f"<{tok}>"
        n = len(padded)
        if n >= 3:
            for i in range(n - 2):
                cg3 = f"c3:{padded[i : i + 3]}"
                features[cg3] += 1
                weights[cg3] = 0.65
        if n >= 4:
            for i in range(n - 3):
                cg4 = f"c4:{padded[i : i + 4]}"
                features[cg4] += 1
                weights[cg4] = 0.55

    # Word bigrams capture short phrases and Hinglish idioms
    for i in range(len(tokens) - 1):
        bg = f"b:{tokens[i]}_{tokens[i + 1]}"
        features[bg] += 1
        weights[bg] = 1.1

    for feat, count in features.items():
        idx, sign = _signed_hash(feat, dim)
        tf = 1.0 + math.log(count)
        vec[idx] += sign * tf * weights[feat]

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def optional_backends_status() -> dict[str, bool]:
    """Report optional accelerated vector backends without requiring them."""
    status = {"sqlite_numpy": True, "chromadb": False, "faiss": False}
    for mod_name in ("chromadb", "faiss"):
        try:
            __import__(mod_name)
            status[mod_name] = True
        except Exception:
            status[mod_name] = False
    return status


class LocalVectorStore:
    """SQLite + NumPy cosine similarity vector store for Evolve-LLM.

    Optional hook: if `chromadb` or `faiss` are installed later, callers can
    inspect `optional_backends_status()` or pass a custom `embed_fn` (e.g.,
    sentence-transformers) directly into the constructor.
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        dim: int = 384,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else _default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.dim = int(dim)
        self._embed_fn = embed_fn
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    role TEXT NOT NULL,
                    source TEXT NOT NULL,
                    reward REAL NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_reward ON memories(reward);")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_source ON memories(source);")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);")
            self._conn.commit()

    def _embed(self, text: str) -> np.ndarray:
        if self._embed_fn is not None:
            vec = np.asarray(self._embed_fn(text), dtype=np.float32).reshape(-1)
            if vec.shape[0] != self.dim:
                raise ValueError(f"Custom embed_fn returned dim {vec.shape[0]}, expected {self.dim}")
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec = vec / norm
            return vec
        return multilingual_hash_embed(text, dim=self.dim)

    @staticmethod
    def _row_to_item(row: sqlite3.Row, score: float = 0.0) -> MemoryItem:
        try:
            tags = json.loads(row["tags_json"]) if row["tags_json"] else []
        except json.JSONDecodeError:
            tags = []
        try:
            metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        except json.JSONDecodeError:
            metadata = {}
        return MemoryItem(
            id=row["id"],
            text=row["text"],
            role=row["role"],
            source=row["source"],
            reward=float(row["reward"]),
            score=float(score),
            tags=tags if isinstance(tags, list) else [],
            metadata=metadata if isinstance(metadata, dict) else {},
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def add(
        self,
        text: str,
        role: str = "fact",
        source: str = "user",
        reward: float = 0.8,
        metadata: Optional[dict[str, Any]] = None,
        tags: Optional[Iterable[str]] = None,
        mem_id: Optional[str] = None,
    ) -> str:
        """Add a memory entry and return its unique ID."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Cannot add empty memory text.")

        item_id = mem_id or uuid.uuid4().hex[:16]
        now = time.time()
        reward_val = max(0.0, min(1.0, float(reward)))
        tags_list = [str(t).strip() for t in (tags or []) if str(t).strip()]
        meta_dict = dict(metadata) if metadata else {}
        vec = self._embed(cleaned)

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memories (
                    id, text, role, source, reward, tags_json, metadata_json,
                    embedding, dim, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    text=excluded.text,
                    role=excluded.role,
                    source=excluded.source,
                    reward=excluded.reward,
                    tags_json=excluded.tags_json,
                    metadata_json=excluded.metadata_json,
                    embedding=excluded.embedding,
                    dim=excluded.dim,
                    updated_at=excluded.updated_at
                """,
                (
                    item_id,
                    cleaned,
                    str(role),
                    str(source),
                    reward_val,
                    json.dumps(tags_list, ensure_ascii=False),
                    json.dumps(meta_dict, ensure_ascii=False),
                    vec.astype(np.float32).tobytes(),
                    self.dim,
                    now,
                    now,
                ),
            )
            self._conn.commit()
        return item_id

    def get(self, mem_id: str) -> Optional[MemoryItem]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, text, role, source, reward, tags_json, metadata_json, created_at, updated_at "
                "FROM memories WHERE id = ?",
                (mem_id,),
            ).fetchone()
        return self._row_to_item(row) if row else None

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.05,
        role: Optional[str] = None,
        source: Optional[str] = None,
        reward_boost: float = 0.0,
    ) -> list[MemoryItem]:
        """Search memories by cosine similarity to `query`."""
        if not query or not query.strip() or top_k <= 0:
            return []

        q_vec = self._embed(query)
        clauses: list[str] = ["dim = ?"]
        params: list[Any] = [self.dim]
        if role is not None:
            clauses.append("role = ?")
            params.append(role)
        if source is not None:
            clauses.append("source = ?")
            params.append(source)

        sql = (
            "SELECT id, text, role, source, reward, tags_json, metadata_json, embedding, created_at, updated_at "
            f"FROM memories WHERE {' AND '.join(clauses)}"
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        if not rows:
            return []

        matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        sims = matrix @ q_vec

        if reward_boost > 0.0:
            rewards = np.array([float(r["reward"]) for r in rows], dtype=np.float32)
            ranking_scores = sims + reward_boost * (rewards - 0.5)
        else:
            ranking_scores = sims

        scored: list[tuple[float, float, sqlite3.Row]] = []
        for idx, row in enumerate(rows):
            sim = float(sims[idx])
            if sim >= min_score:
                scored.append((float(ranking_scores[idx]), sim, row))

        scored.sort(key=lambda t: t[0], reverse=True)
        return [self._row_to_item(row, score=round(sim, 5)) for _, sim, row in scored[:top_k]]

    def get_high_reward(self, min_reward: float = 0.7, limit: int = 1000) -> list[MemoryItem]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, text, role, source, reward, tags_json, metadata_json, created_at, updated_at
                FROM memories
                WHERE reward >= ?
                ORDER BY reward DESC, updated_at DESC
                LIMIT ?
                """,
                (float(min_reward), int(limit)),
            ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def update_reward(self, mem_id: str, reward: float) -> bool:
        reward_val = max(0.0, min(1.0, float(reward)))
        with self._lock:
            cur = self._conn.execute(
                "UPDATE memories SET reward = ?, updated_at = ? WHERE id = ?",
                (reward_val, time.time(), mem_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def delete(self, mem_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def delete_many(self, mem_ids: Iterable[str]) -> int:
        ids = list(mem_ids)
        if not ids:
            return 0
        removed = 0
        chunk_size = 500
        with self._lock:
            for i in range(0, len(ids), chunk_size):
                batch = ids[i : i + chunk_size]
                placeholders = ",".join("?" for _ in batch)
                cur = self._conn.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", batch)
                removed += cur.rowcount
            self._conn.commit()
        return removed

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM memories").fetchone()
        return int(row["cnt"]) if row else 0

    def all_memories(self, limit: int = 5000) -> list[MemoryItem]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, text, role, source, reward, tags_json, metadata_json, created_at, updated_at
                FROM memories
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def get_all_with_vectors(self, limit: int = 20000) -> tuple[list[MemoryItem], np.ndarray]:
        """Return memories alongside their aligned float32 embedding matrix."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, text, role, source, reward, tags_json, metadata_json, embedding, created_at, updated_at
                FROM memories
                WHERE dim = ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (self.dim, int(limit)),
            ).fetchall()
        if not rows:
            return [], np.zeros((0, self.dim), dtype=np.float32)
        items = [self._row_to_item(r) for r in rows]
        matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        return items, matrix

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt, AVG(reward) AS avg_reward FROM memories"
            ).fetchone()
            role_rows = self._conn.execute(
                "SELECT role, COUNT(*) AS cnt FROM memories GROUP BY role ORDER BY cnt DESC"
            ).fetchall()
            source_rows = self._conn.execute(
                "SELECT source, COUNT(*) AS cnt FROM memories GROUP BY source ORDER BY cnt DESC"
            ).fetchall()

        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "total_memories": int(total_row["cnt"]) if total_row else 0,
            "avg_reward": round(float(total_row["avg_reward"] or 0.0), 4),
            "by_role": {r["role"]: int(r["cnt"]) for r in role_rows},
            "by_source": {r["source"]: int(r["cnt"]) for r in source_rows},
            "dim": self.dim,
            "db_path": str(self.db_path),
            "db_size_bytes": db_size,
            "backends": optional_backends_status(),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "LocalVectorStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
