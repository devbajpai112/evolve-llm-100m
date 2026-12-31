"""Autonomous background/scheduled topic learner & memory pruner."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from memory_engine.memory_pruning import MemoryPruner
from memory_engine.vector_store import LocalVectorStore
from skill_engine.web_scraper import WebScraper

DEFAULT_TOPICS: list[str] = [
    "Artificial intelligence",
    "Transformer (deep learning architecture)",
    "Science and technology in India",
    "Python (programming language)",
    "Quantum computing",
    "Cognitive science",
    "Indian philosophy",
    "Climate change",
    "Space exploration",
    "Data structure",
]


def _default_log_path() -> Path:
    try:
        from config import PathsConfig  # type: ignore

        paths = PathsConfig()
        memory_dir = getattr(paths, "memory_db_dir", None) or Path("data/memory_db")
        return Path(memory_dir) / "learning_log.json"
    except Exception:
        return Path("data/memory_db/learning_log.json")


class AutoSkillUpdater:
    """Fetches knowledge on curated topics, prunes memory, and logs JSON reports."""

    def __init__(
        self,
        vector_store: Optional[LocalVectorStore] = None,
        scraper: Optional[WebScraper] = None,
        log_path: str | Path | None = None,
        topics: Optional[Iterable[str]] = None,
    ) -> None:
        self.store = vector_store or LocalVectorStore()
        self.scraper = scraper or WebScraper()
        self.pruner = MemoryPruner(self.store)
        self.log_path = Path(log_path) if log_path is not None else _default_log_path()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.topics = list(topics) if topics is not None else list(DEFAULT_TOPICS)

    def _append_log(self, report: dict[str, Any]) -> None:
        history: list[dict[str, Any]] = []
        if self.log_path.exists():
            try:
                loaded = json.loads(self.log_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    history = loaded
            except Exception:
                history = []
        history.append(report)
        # Keep the latest 100 learning runs
        self.log_path.write_text(
            json.dumps(history[-100:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def run_once(
        self,
        topics: Optional[Iterable[str]] = None,
        langs: tuple[str, ...] = ("en", "hi"),
        limit_per_lang: int = 2,
        prune_only: bool = False,
    ) -> dict[str, Any]:
        """Execute one complete autonomous learning + pruning cycle."""
        started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        t0 = time.monotonic()
        chosen_topics = list(topics) if topics is not None else list(self.topics)

        topic_results: dict[str, Any] = {}
        total_added = 0

        if not prune_only:
            for topic in chosen_topics:
                try:
                    added = self.scraper.learn_topic(
                        topic,
                        self.store,
                        langs=langs,
                        limit_per_lang=limit_per_lang,
                    )
                    topic_results[topic] = {"added_chunks": added, "error": None}
                    total_added += added
                except Exception as exc:
                    topic_results[topic] = {"added_chunks": 0, "error": str(exc)}

        prune_report = self.pruner.prune()
        elapsed = round(time.monotonic() - t0, 2)

        report: dict[str, Any] = {
            "timestamp": started_at,
            "elapsed_sec": elapsed,
            "prune_only": prune_only,
            "langs": list(langs),
            "topics_processed": len(chosen_topics) if not prune_only else 0,
            "total_chunks_added": total_added,
            "topic_results": topic_results,
            "prune_report": prune_report,
            "total_memories_after": self.store.count(),
        }
        self._append_log(report)
        return report

    def run_daemon(
        self,
        interval_hours: float = 24.0,
        langs: tuple[str, ...] = ("en", "hi"),
    ) -> None:
        """Continuously run autonomous learning every `interval_hours`."""
        interval_sec = max(60.0, float(interval_hours) * 3600.0)
        while True:
            report = self.run_once(langs=langs)
            print(
                f"[AutoSkillUpdater] {report['timestamp']} | "
                f"+{report['total_chunks_added']} chunks | "
                f"remaining={report['total_memories_after']}",
                flush=True,
            )
            time.sleep(interval_sec)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evolve-LLM autonomous night skill updater")
    parser.add_argument("--once", action="store_true", help="Run a single update pass and exit")
    parser.add_argument("--prune-only", action="store_true", help="Only run memory pruning")
    parser.add_argument("--topics", nargs="*", help="Custom list of topics to learn")
    parser.add_argument("--langs", nargs="+", default=["en", "hi"], help="Wikipedia languages")
    parser.add_argument("--limit", type=int, default=2, help="Articles per language per topic")
    parser.add_argument("--interval-hours", type=float, default=24.0, help="Loop interval hours")
    parser.add_argument("--db-path", type=str, default=None, help="Override SQLite memory DB path")
    parser.add_argument("--log-path", type=str, default=None, help="Override learning log JSON path")
    args = parser.parse_args(argv)

    store = LocalVectorStore(db_path=args.db_path)
    updater = AutoSkillUpdater(vector_store=store, log_path=args.log_path)
    try:
        if args.once or args.prune_only:
            report = updater.run_once(
                topics=args.topics,
                langs=tuple(args.langs),
                limit_per_lang=args.limit,
                prune_only=args.prune_only,
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            updater.run_daemon(interval_hours=args.interval_hours, langs=tuple(args.langs))
    except KeyboardInterrupt:
        print("\n[AutoSkillUpdater] Stopped by user.", file=sys.stderr)
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
