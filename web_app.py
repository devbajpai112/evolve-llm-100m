#!/usr/bin/env python3
"""Zero-dependency local Web Server for Evolve-LLM (uses Python stdlib http.server).

Run:
    python web_app.py
Then open:
    http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

import torch

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PathsConfig, get_model_config
from core_engine.guardrail import SelfReflectionGuardrail
from core_engine.inference import GenerationConfig, TextGenerator
from core_engine.model import CustomLLM
from core_engine.tokenizer import CustomBPETokenizer
from memory_engine import LocalVectorStore, MemoryPruner, PersonalityEngine
from skill_engine import SafeToolExecutor, WebScraper


class EvolveState:
    """Thread-safe container holding the loaded model, memory, and tools."""

    def __init__(self, checkpoint: Optional[str] = None, device: Optional[str] = None) -> None:
        self.paths = PathsConfig()
        self.paths.ensure_dirs()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.gen_lock = threading.Lock()

        print(f"[web] Loading tokenizer from {self.paths.tokenizer_dir}...", flush=True)
        self.tokenizer = CustomBPETokenizer.load(self.paths.tokenizer_dir)

        ckpt_path = self._find_checkpoint(checkpoint)
        if ckpt_path is not None:
            print(f"[web] Loading model checkpoint: {ckpt_path} ({self.device})...", flush=True)
            self.model, meta = CustomLLM.from_checkpoint(ckpt_path, device=self.device)
            self.ckpt_name = ckpt_path.name
            self.ckpt_step = int(meta.get("step", 0))
            self.ckpt_extra = meta.get("extra", {}) or {}
        else:
            print("[web] No checkpoint found — initializing untrained evolve_100m preset.", flush=True)
            self.model = CustomLLM(get_model_config("evolve_100m")).to(self.device)
            self.ckpt_name = "untrained"
            self.ckpt_step = 0
            self.ckpt_extra = {}

        self.model.eval()
        self.params = self.model.count_parameters()
        self.stop_ids: list[int] = []
        if hasattr(self.tokenizer, "special_tokens") and isinstance(self.tokenizer.special_tokens, dict):
            end_id = self.tokenizer.special_tokens.get("<|end|>")
            if end_id is not None:
                self.stop_ids.append(int(end_id))
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.stop_ids.append(int(self.tokenizer.eos_token_id))

        self.store = LocalVectorStore()
        self.personality = PersonalityEngine()
        self.guardrail = SelfReflectionGuardrail()
        self.generator = TextGenerator(self.model, self.tokenizer, guardrail=self.guardrail)
        self.scraper = WebScraper()
        self.pruner = MemoryPruner(self.store)
        self.executor = SafeToolExecutor()
        print(
            f"[web] Ready! {self.params / 1e6:.2f}M params | ckpt={self.ckpt_name} "
            f"| memories={self.store.count()} | device={self.device}",
            flush=True,
        )

    def _find_checkpoint(self, explicit: Optional[str]) -> Optional[Path]:
        if explicit:
            p = Path(explicit)
            return p if p.exists() else None
        best = self.paths.checkpoints_dir / "evolve_100m_best.pt"
        if best.exists():
            return best
        cands = [p for p in self.paths.checkpoints_dir.glob("*.pt") if "lora_adapter" not in p.name]
        if not cands:
            return None
        cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return cands[0]

    def get_status(self) -> dict[str, Any]:
        return {
            "name": self.personality.name,
            "checkpoint": self.ckpt_name,
            "step": self.ckpt_step,
            "stage": self.ckpt_extra.get("stage", "base"),
            "sft_val_loss": self.ckpt_extra.get("sft_val_loss") or self.ckpt_extra.get("best_val_loss"),
            "params": self.params,
            "params_m": round(self.params / 1e6, 2),
            "device": self.device,
            "vocab_size": self.tokenizer.vocab_size,
            "memory_count": self.store.count(),
            "traits": self.personality.traits,
            "interactions": int(self.personality.state.get("interaction_stats", {}).get("total_interactions", 0)),
        }


_STOPWORDS_SEARCH = {
    "kya", "hai", "hain", "ki", "ka", "ke", "ko", "mein", "me", "se", "par", "aur",
    "btao", "batao", "bata", "sahi", "simple", "kon", "kaun", "kaise", "kyun", "kyu",
    "hota", "hoti", "hote", "what", "is", "are", "the", "of", "in", "who", "tell",
    "explain", "about", "please", "bhai", "yaar", "dost", "a", "an", "and", "or",
}
_HINGLISH_TO_EN_TERMS = {
    "rajdhani": "capital",
    "pradhanmantri": "prime minister",
    "rashtrapati": "president",
    "bharat": "India",
    "surya": "Sun",
    "prithvi": "Earth",
    "chand": "Moon",
    "paani": "water",
    "bhasha": "language",
    "jankari": "information",
    "itihaas": "history",
    "vigyan": "science",
}
_SMALLTALK_RE = re.compile(
    r"^\s*(hi|hello|hey|namaste|namaskar|good\s+(morning|afternoon|evening)|"
    r"how\s+are\s+you|hello\s+how\s+are\s+you|kaise\s+ho|kya\s+haal\s+hai|"
    r"who\s+are\s+you|tum\s+(kon|kaun)\s+ho|thanks?|thank\s+you|shukriya|bye|ok|okay)\b[\s!?.]*$",
    re.IGNORECASE,
)


def _clean_search_query(message: str) -> str:
    """Convert a Hindi/Hinglish/English question into a crisp Wikipedia search query."""
    words = re.findall(r"[\w\u0900-\u097F]+", message.lower())
    mapped: list[str] = []
    for w in words:
        if w in _STOPWORDS_SEARCH:
            continue
        mapped.append(_HINGLISH_TO_EN_TERMS.get(w, w))
    return " ".join(mapped).strip()


def _needs_web_search(message: str) -> bool:
    if len(message.strip()) < 4:
        return False
    if _SMALLTALK_RE.match(message.strip()):
        return False
    if re.search(r"\b(def |python function|write a python|code to )\b", message, re.IGNORECASE):
        return False
    return bool(_clean_search_query(message))


def _live_wiki_fact(scraper: WebScraper, store: LocalVectorStore, message: str) -> Optional[str]:
    """Fetch a crisp factual snippet from Wikipedia (EN/HI) and cache it in Vector DB."""
    raw_query = _clean_search_query(message)
    if not raw_query:
        return None
    is_capital_q = "capital" in raw_query.lower().split()
    # For "<place> capital", search the exact place article ("India", "Uttar Pradesh") so Wikipedia returns the lead summary
    search_q = " ".join(w for w in raw_query.split() if w.lower() != "capital").strip() if is_capital_q else raw_query
    if not search_q:
        search_q = raw_query
    has_deva = bool(re.search(r"[\u0900-\u097F]", message))
    langs = ("hi", "en") if has_deva else ("en", "hi")
    bad_titles = ("punishment", "penalty", "legislative assembly", "district", "constituency", "election")
    for lang in langs:
        try:
            hits = scraper.search_wikipedia(search_q, lang=lang, limit=4)
        except Exception:
            continue
        if not hits:
            continue
        sq_low = search_q.lower()
        def _score_hit(h: dict) -> tuple[int, int, int]:
            t = str(h.get("title", "")).lower().strip()
            body = str(h.get("text", "") or h.get("extract", "")).lower()
            not_bad = 0 if any(bt in t for bt in bad_titles) else 1
            exact_title = 2 if t == sq_low else (1 if sq_low in t else 0)
            has_cap = 1 if (is_capital_q and ("is the capital" in body[:450] or "capital city" in body[:450] or "capital and" in body[:450] or "राजधानी" in body[:450])) else 0
            return (not_bad, exact_title + has_cap, -len(t))
        hit = max(hits, key=_score_hit)
        title = str(hit.get("title", "")).strip()
        text = " ".join(str(hit.get("text", "") or hit.get("extract", "") or hit.get("snippet", "")).split())
        if not text:
            continue
        sents = re.split(r"(?<=[.।!?])\s+", text)
        # For capital questions, pick sentences mentioning "capital" / "राजधानी"
        if is_capital_q:
            cap_sents = [s for s in sents if ("capital" in s.lower() or "राजधानी" in s)]
            concise = " ".join((cap_sents[:2] if cap_sents else sents[:2]))[:340].strip()
        else:
            concise = " ".join(sents[:2])[:340].strip()
        if not concise:
            continue
        fact = f"Fact ({title}): {concise}"
        try:
            store.add(
                text=f"{raw_query} | {fact}",
                role="fact",
                source="web_skill",
                reward=0.95,
                tags=["web", lang, title],
            )
        except Exception:
            pass
        return fact
    return None


STATE: Optional[EvolveState] = None
WEB_DIR = ROOT_DIR / "web"


class EvolveHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Clean concise request logging
        sys.stderr.write(f"[http] {self.address_string()} - {format % args}\n")

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            obj = json.loads(raw.decode("utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def _serve_static(self, rel_path: str) -> None:
        if rel_path in ("", "/"):
            rel_path = "index.html"
        else:
            rel_path = rel_path.lstrip("/")
        target = (WEB_DIR / rel_path).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            self._send_json({"error": "Not found"}, status=404)
            return
        mime, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        assert STATE is not None
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/status":
            self._send_json(STATE.get_status())
            return

        if path == "/api/memories":
            q = (qs.get("q", [""])[0] or "").strip()
            limit = max(1, min(50, int((qs.get("limit", ["20"])[0] or "20"))))
            if q:
                hits = STATE.store.search(q, top_k=limit, min_score=0.05)
                items = [
                    {
                        "id": m.id,
                        "text": m.text,
                        "role": m.role,
                        "source": m.source,
                        "reward": round(float(m.reward), 2),
                        "score": round(float(getattr(m, "score", 0.0)), 3),
                    }
                    for m in hits
                ]
            else:
                all_m = STATE.store.all_memories(limit=limit)
                items = [
                    {
                        "id": m.id,
                        "text": m.text,
                        "role": m.role,
                        "source": m.source,
                        "reward": round(float(m.reward), 2),
                    }
                    for m in all_m
                ]
            self._send_json({"count": STATE.store.count(), "items": items})
            return

        self._serve_static(path)

    def do_POST(self) -> None:
        assert STATE is not None
        path = urlparse(self.path).path
        body = self._read_json()

        if path == "/api/chat":
            self._handle_chat(body)
            return

        if path == "/api/learn":
            topic = str(body.get("topic", "")).strip()
            if not topic:
                self._send_json({"ok": False, "error": "Please enter a topic."}, status=400)
                return
            try:
                added = STATE.scraper.learn_topic(topic, STATE.store, langs=("en", "hi"))
                self._send_json({"ok": True, "topic": topic, "added": added, "total": STATE.store.count()})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if path == "/api/run":
            code = str(body.get("code", "")).strip()
            if not code:
                self._send_json({"ok": False, "error": "Empty code snippet."}, status=400)
                return
            res = STATE.executor.execute(code)
            self._send_json(res)
            return

        if path == "/api/prune":
            report = STATE.pruner.prune()
            self._send_json({"ok": True, "report": report, "total": STATE.store.count()})
            return

        if path == "/api/memory/clear":
            all_m = STATE.store.all_memories(limit=10000)
            for m in all_m:
                STATE.store.delete(m.id)
            self._send_json({"ok": True, "deleted": len(all_m), "total": STATE.store.count()})
            return

        self._send_json({"error": "Not found"}, status=404)

    def _handle_chat(self, body: dict[str, Any]) -> None:
        assert STATE is not None
        message = str(body.get("message", "")).strip()
        if not message:
            self._send_json({"error": "Empty message"}, status=400)
            return

        max_tokens = max(16, min(320, int(body.get("max_tokens", 140))))
        temperature = max(0.0, min(1.5, float(body.get("temperature", 0.6))))
        top_k = max(1, min(100, int(body.get("top_k", 40))))
        rep_penalty = max(1.0, min(1.5, float(body.get("repetition_penalty", 1.15))))
        use_memory = bool(body.get("use_memory", True))
        use_web = bool(body.get("use_web", True))

        gen_cfg = GenerationConfig(
            max_new_tokens=max_tokens,
            temperature=temperature if temperature > 0 else 0.01,
            top_k=1 if temperature == 0 else top_k,
            top_p=0.9,
            repetition_penalty=rep_penalty,
            stop_token_ids=STATE.stop_ids or None,
        )

        # SSE streaming response
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(event: str, payload: dict[str, Any]) -> bool:
            chunk = f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return False

        with STATE.gen_lock:
            # 1. Strict high-threshold memory lookup using cleaned query (works offline across Hinglish/EN!)
            memories = []
            if use_memory and not _SMALLTALK_RE.match(message.strip()):
                mem_q = _clean_search_query(message) or message
                raw_hits = STATE.store.search(mem_q, top_k=3, min_score=0.25)
                memories = [m for m in raw_hits if m.source in ("web_skill", "fact") or float(getattr(m, "score", 0.0)) >= 0.45][:2]

            # 2. Live Internet (Wikipedia EN/HI) auto-lookup when local factual memory doesn't match strongly
            web_source = None
            if use_web and _needs_web_search(message) and not any(m.source == "web_skill" for m in memories):
                live_fact = _live_wiki_fact(STATE.scraper, STATE.store, message)
                if live_fact:
                    memories = [live_fact] + memories[:1]
                    web_source = live_fact[:240]

            prompt = STATE.personality.build_context(message, memories=memories)

            emit("meta", {"memories_used": len(memories), "web_used": bool(web_source), "web_snippet": web_source})

            t0 = time.perf_counter()
            chunks: list[str] = []
            tok_count = 0
            try:
                for piece in STATE.generator.generate_stream(prompt, config=gen_cfg):
                    chunks.append(piece)
                    tok_count += 1
                    if not emit("token", {"text": piece}):
                        return
            except Exception as exc:
                emit("error", {"error": str(exc)})
                return

            elapsed = max(1e-4, time.perf_counter() - t0)
            full_text = "".join(chunks).strip()
            guard = STATE.guardrail.evaluate(message, full_text)
            final_text = guard.sanitized_text if guard.sanitized_text else full_text
            reward = float(guard.score)

            # Save only useful non-smalltalk dialogue exchanges to avoid polluting memory with "tum kon ho"
            if use_memory and not _SMALLTALK_RE.match(message.strip()) and len(message) >= 8 and len(final_text) >= 12 and not web_source:
                STATE.store.add(
                    text=f"User: {message}\nAssistant: {final_text}",
                    role="dialogue",
                    source="web_chat",
                    reward=reward,
                    tags=["web_chat", "episodic"],
                )
            STATE.personality.update_from_interaction(message, final_text, reward=reward)

            emit(
                "done",
                {
                    "text": final_text,
                    "tokens": tok_count,
                    "elapsed_sec": round(elapsed, 2),
                    "tok_s": round(tok_count / elapsed, 1),
                    "web_used": bool(web_source),
                    "guardrail": {
                        "passed": guard.passed,
                        "score": round(guard.score, 2),
                        "issues": guard.issues,
                    },
                    "memory_count": STATE.store.count(),
                    "traits": STATE.personality.traits,
                },
            )


def main() -> None:
    global STATE
    parser = argparse.ArgumentParser(description="Evolve-LLM Local Web Server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    STATE = EvolveState(checkpoint=args.checkpoint, device=args.device)
    server = ThreadingHTTPServer((args.host, args.port), EvolveHandler)
    print(f"\n🚀 Evolve-LLM Web UI running at: http://{args.host}:{args.port}\nPress Ctrl+C to stop.\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] Shutting down gracefully...")
    finally:
        server.server_close()
        STATE.store.close()


if __name__ == "__main__":
    main()
