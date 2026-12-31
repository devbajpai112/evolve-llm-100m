"""Memory pruning utilities to keep LocalVectorStore compact and high-signal."""

from __future__ import annotations

import re
import time
from typing import Any

import numpy as np

from .vector_store import LocalVectorStore

_ALPHA_NUM_DEV_RE = re.compile(r"[\u0900-\u097FA-Za-z0-9]")


def _is_garbage(text: str, min_chars: int = 12) -> bool:
    cleaned = " ".join((text or "").split())
    if len(cleaned) < min_chars:
        return True
    meaningful = _ALPHA_NUM_DEV_RE.findall(cleaned)
    if len(meaningful) < max(4, min_chars // 2):
        return True
    # Reject single repeated character/symbol spam
    if len(set(cleaned.lower())) <= 2:
        return True
    return False


def _canonical_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


class MemoryPruner:
    """Removes garbage entries, stale low-reward items, and near-duplicates."""

    def __init__(
        self,
        store: LocalVectorStore,
        dup_threshold: float = 0.92,
        min_chars: int = 12,
        max_age_days: float = 90.0,
        min_keep_reward: float = 0.45,
        protected_roles: tuple[str, ...] = ("core", "persona"),
        protected_sources: tuple[str, ...] = ("system",),
    ) -> None:
        self.store = store
        self.dup_threshold = float(dup_threshold)
        self.min_chars = int(min_chars)
        self.max_age_days = float(max_age_days)
        self.min_keep_reward = float(min_keep_reward)
        self.protected_roles = set(protected_roles)
        self.protected_sources = set(protected_sources)

    def _is_protected(self, role: str, source: str) -> bool:
        return role in self.protected_roles or source in self.protected_sources

    def prune(self, dry_run: bool = False) -> dict[str, Any]:
        """Run garbage, stale, and exact/near-duplicate pruning passes."""
        items, matrix = self.store.get_all_with_vectors(limit=50000)
        now = time.time()
        max_age_sec = self.max_age_days * 86400.0

        garbage_ids: set[str] = set()
        stale_ids: set[str] = set()
        duplicate_ids: set[str] = set()

        # Pass 1: garbage and stale checks
        for item in items:
            if self._is_protected(item.role, item.source):
                continue
            if _is_garbage(item.text, min_chars=self.min_chars):
                garbage_ids.add(item.id)
                continue
            age_sec = now - item.updated_at
            if age_sec > max_age_sec and item.reward < self.min_keep_reward:
                stale_ids.add(item.id)

        removed_so_far = garbage_ids | stale_ids
        keep_indices = [i for i, item in enumerate(items) if item.id not in removed_so_far]

        # Pass 2: exact duplicate check (prefer higher reward, then newer)
        canonical_best: dict[str, int] = {}
        active_indices: list[int] = []
        for idx in keep_indices:
            item = items[idx]
            canon = _canonical_text(item.text)
            if canon in canonical_best:
                prev_idx = canonical_best[canon]
                prev = items[prev_idx]
                prev_key = (prev.reward, prev.updated_at)
                curr_key = (item.reward, item.updated_at)
                if curr_key > prev_key and not self._is_protected(prev.role, prev.source):
                    duplicate_ids.add(prev.id)
                    canonical_best[canon] = idx
                elif not self._is_protected(item.role, item.source):
                    duplicate_ids.add(item.id)
                else:
                    active_indices.append(idx)
            else:
                canonical_best[canon] = idx

        active_indices = [
            idx for idx in keep_indices if items[idx].id not in duplicate_ids
        ]

        # Pass 3: near-duplicate cosine similarity check in chunks
        if len(active_indices) > 1 and matrix.shape[0] > 0:
            sub_mat = matrix[active_indices]
            n = len(active_indices)
            dropped_local: set[int] = set()
            chunk_size = 512

            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                sims = sub_mat[start:end] @ sub_mat.T
                for row_offset in range(end - start):
                    i = start + row_offset
                    if i in dropped_local:
                        continue
                    item_i = items[active_indices[i]]
                    # Inspect upper triangle only (j > i)
                    hits = np.where(sims[row_offset, i + 1 :] >= self.dup_threshold)[0]
                    for rel_j in hits:
                        j = i + 1 + int(rel_j)
                        if j in dropped_local:
                            continue
                        item_j = items[active_indices[j]]
                        # Keep higher reward, then newer entry
                        i_key = (
                            1 if self._is_protected(item_i.role, item_i.source) else 0,
                            item_i.reward,
                            item_i.updated_at,
                        )
                        j_key = (
                            1 if self._is_protected(item_j.role, item_j.source) else 0,
                            item_j.reward,
                            item_j.updated_at,
                        )
                        if j_key > i_key and not self._is_protected(item_i.role, item_i.source):
                            duplicate_ids.add(item_i.id)
                            dropped_local.add(i)
                            break
                        elif not self._is_protected(item_j.role, item_j.source):
                            duplicate_ids.add(item_j.id)
                            dropped_local.add(j)

        to_delete = garbage_ids | stale_ids | duplicate_ids
        if not dry_run and to_delete:
            self.store.delete_many(to_delete)

        remaining = self.store.count() if not dry_run else (len(items) - len(to_delete))
        return {
            "checked_count": len(items),
            "duplicates_removed": len(duplicate_ids),
            "garbage_removed": len(garbage_ids),
            "stale_removed": len(stale_ids),
            "total_removed": len(to_delete),
            "total_remaining": remaining,
            "dup_threshold": self.dup_threshold,
            "dry_run": dry_run,
        }
