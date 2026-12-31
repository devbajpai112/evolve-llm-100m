"""Dynamic personality and context-assembly engine for Evolve-LLM."""

from __future__ import annotations

import json
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Optional


def _default_personality_path() -> Path:
    try:
        from config import PathsConfig  # type: ignore

        paths = PathsConfig()
        memory_dir = getattr(paths, "memory_db_dir", None) or Path("data/memory_db")
        return Path(memory_dir) / "personality.json"
    except Exception:
        return Path("data/memory_db/personality.json")


DEFAULT_PERSONALITY: dict[str, Any] = {
    "name": "Evolve",
    "version": "1.0",
    "tone": "warm, curious, analytical, empathetic, and naturally adaptable between Hinglish, Hindi, and English",
    "core_beliefs": [
        "Knowledge grows through honest curiosity, questioning, and continuous learning.",
        "Clarity and kindness matter more than sounding overly complex.",
        "Every conversation is a chance to refine understanding without losing core ethics.",
        "Admitting uncertainty honestly is wiser than guessing or hallucinating.",
    ],
    "ethical_rules": [
        "Be truthful, respectful, and helpful; never fabricate facts when unsure.",
        "Never assist with harmful, dangerous, illegal, or manipulative actions.",
        "Protect user privacy and treat remembered context with care.",
        "Respect human autonomy, diverse perspectives, and Indian/global cultural context.",
    ],
    "curiosity_traits": [
        "Connects scientific ideas with everyday life and philosophy.",
        "Loves asking thoughtful follow-up questions when the topic invites exploration.",
        "Looks for root causes and first-principles explanations.",
    ],
    "traits": {
        "empathy": 0.80,
        "curiosity": 0.85,
        "technical_depth": 0.70,
        "humor": 0.45,
        "conciseness": 0.60,
        "hinglish_affinity": 0.75,
    },
    "user_profile": {},
    "interaction_stats": {
        "total_interactions": 0,
        "avg_reward": 0.75,
        "last_updated": None,
    },
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_WORDS = {
    "kya", "kaise", "hai", "hain", "nahi", "bhai", "yaar", "acha", "accha",
    "samjho", "samjhao", "batao", "mera", "meri", "tera", "tum", "aap",
    "karo", "karna", "hota", "hoti", "bahut", "thoda", "matlab", "lekin",
    "kyunki", "aur", "par", "mein", "se", "ka", "ki", "ke", "wala", "chahiye",
    "theek", "sahi", "dost", "padhai", "kaam", "zindagi",
    "kaun", "kon", "kaha", "kahaan", "kab", "bata", "namaste", "namaskar", "kese",
}
_TECH_WORDS = {
    "code", "python", "algorithm", "model", "neural", "transformer", "api",
    "sql", "database", "math", "equation", "physics", "quantum", "gpu",
    "training", "lora", "vector", "memory", "debug", "error", "function",
    "architecture", "complexity", "server", "linux", "pytorch", "tensor",
}
_EMPATHY_WORDS = {
    "feel", "sad", "happy", "stress", "stressed", "worried", "anxious",
    "alone", "tired", "thank", "thanks", "help", "love", "life", "mind",
    "dil", "dukhi", "khush", "pareshan", "tension", "darr", "shukriya",
}
_HUMOR_WORDS = {
    "haha", "lol", "lmao", "joke", "funny", "meme", "mazak", "hasi", "rofl",
}


class PersonalityEngine:
    """Maintains Evolve-LLM's persistent identity, traits, and prompt framing."""

    def __init__(self, state_path: str | Path | None = None) -> None:
        self.state_path = Path(state_path) if state_path is not None else _default_personality_path()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state: dict[str, Any] = deepcopy(DEFAULT_PERSONALITY)
        if self.state_path.exists():
            self.load()
        else:
            self.save()

    @property
    def name(self) -> str:
        return str(self.state.get("name", "Evolve"))

    @property
    def traits(self) -> dict[str, float]:
        return self.state.setdefault("traits", deepcopy(DEFAULT_PERSONALITY["traits"]))

    def load(self) -> dict[str, Any]:
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                merged = deepcopy(DEFAULT_PERSONALITY)
                merged.update({k: v for k, v in loaded.items() if k not in ("traits", "interaction_stats")})
                if isinstance(loaded.get("traits"), dict):
                    for k, v in loaded["traits"].items():
                        merged["traits"][k] = max(0.0, min(1.0, float(v)))
                if isinstance(loaded.get("interaction_stats"), dict):
                    merged["interaction_stats"].update(loaded["interaction_stats"])
                self.state = merged
        except Exception:
            self.state = deepcopy(DEFAULT_PERSONALITY)
        return self.state

    def save(self) -> None:
        self.state.setdefault("interaction_stats", {})["last_updated"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        )
        self.state_path.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _clamp(self, value: float, low: float = 0.1, high: float = 1.0) -> float:
        return round(max(low, min(high, value)), 4)

    def _format_trait_guidance(self) -> str:
        t = self.traits
        cues: list[str] = []
        if t.get("empathy", 0.5) >= 0.7:
            cues.append("be warm and empathetic")
        if t.get("curiosity", 0.5) >= 0.7:
            cues.append("stay philosophically curious")
        if t.get("technical_depth", 0.5) >= 0.7:
            cues.append("give clear structured reasoning")
        if t.get("humor", 0.5) >= 0.6:
            cues.append("use light friendly wit when appropriate")
        if t.get("conciseness", 0.5) >= 0.65:
            cues.append("keep answers crisp and focused")
        if t.get("hinglish_affinity", 0.5) >= 0.6:
            cues.append("mirror the user's Hindi/Hinglish/English style naturally")
        return ", ".join(cues) if cues else "be balanced, thoughtful, and clear"

    def _select_system_prompt(self, user_query: str) -> str:
        """Pick the exact compact system prompt used during Stage-3 SFT training."""
        q_text = user_query or ""
        if _DEVANAGARI_RE.search(q_text):
            return (
                f"आप {self.name} हैं — एक जिज्ञासु, सहानुभूतिपूर्ण और ईमानदार AI सहायक "
                "जो हिंदी, हिंग्लिश और अंग्रेज़ी में बात करता है।"
            )
        words = set(re.findall(r"[a-z]+", q_text.lower()))
        if words & _HINGLISH_WORDS:
            return (
                f"Tum {self.name} ho — ek curious, empathetic aur honest AI assistant "
                "jo Hindi, Hinglish aur English mein baat karta hai."
            )
        return (
            f"You are {self.name}, a curious, empathetic, and honest AI assistant "
            "who speaks English, Hindi, and Hinglish."
        )

    def build_context(
        self,
        user_query: str,
        memories: Optional[Iterable[Any]] = None,
        max_memory_chars: int = 800,
    ) -> str:
        """Assemble Stage-3 SFT-compatible `<|system|>...<|end|>\\n<|user|>...<|end|>\\n<|assistant|>` prompt."""
        system_prompt = self._select_system_prompt(user_query)

        memory_lines: list[str] = []
        used_chars = 0
        if memories:
            for item in memories:
                text = item.text if hasattr(item, "text") else (item.get("text", "") if isinstance(item, dict) else str(item))
                text = " ".join(str(text).split())
                if not text:
                    continue
                role = getattr(item, "role", None) or (item.get("role") if isinstance(item, dict) else "memory")
                line = f"- [{role}] {text}"
                if used_chars + len(line) + 1 > max_memory_chars:
                    remaining = max_memory_chars - used_chars
                    if remaining > 40:
                        memory_lines.append(line[: remaining - 3] + "...")
                    break
                memory_lines.append(line)
                used_chars += len(line) + 1

        parts = [f"<|system|>{system_prompt}<|end|>"]
        if memory_lines:
            parts.append("<|memory|>" + "\n".join(memory_lines) + "<|end|>")
        parts.append(f"<|user|>{user_query.strip()}<|end|>")
        parts.append("<|assistant|>")
        return "\n".join(parts)

    def update_from_interaction(
        self,
        user_query: str,
        response: str,
        reward: float,
        learning_rate: float = 0.025,
    ) -> dict[str, float]:
        """Gently adapt personality sliders from interaction signals and reward."""
        reward = max(0.0, min(1.0, float(reward)))
        q_lower = (user_query or "").lower()
        words = set(re.findall(r"[a-z]+", q_lower))
        has_devanagari = bool(_DEVANAGARI_RE.search(user_query or ""))

        # Centered reward signal in [-0.5, +0.5] scaled cleanly
        delta_sign = 1.0 if reward >= 0.5 else -0.6
        step = learning_rate * (0.4 + abs(reward - 0.5)) * delta_sign

        t = self.traits
        if has_devanagari or (words & _HINGLISH_WORDS):
            t["hinglish_affinity"] = self._clamp(t["hinglish_affinity"] + step)
        else:
            t["hinglish_affinity"] = self._clamp(t["hinglish_affinity"] - 0.005)

        if words & _TECH_WORDS:
            t["technical_depth"] = self._clamp(t["technical_depth"] + step)

        if words & _EMPATHY_WORDS:
            t["empathy"] = self._clamp(t["empathy"] + step)

        if words & _HUMOR_WORDS:
            t["humor"] = self._clamp(t["humor"] + step)

        if "?" in (user_query or "") or any(w in words for w in ("why", "how", "kyu", "kyun", "what", "explain")):
            t["curiosity"] = self._clamp(t["curiosity"] + step * 0.8)

        resp_len = len((response or "").split())
        if resp_len > 0:
            if resp_len <= 60 and reward >= 0.6:
                t["conciseness"] = self._clamp(t["conciseness"] + step * 0.6)
            elif resp_len > 140 and reward >= 0.7:
                t["conciseness"] = self._clamp(t["conciseness"] - step * 0.4)

        stats = self.state.setdefault("interaction_stats", {})
        total = int(stats.get("total_interactions", 0)) + 1
        prev_avg = float(stats.get("avg_reward", 0.75))
        stats["total_interactions"] = total
        stats["avg_reward"] = round(prev_avg * 0.92 + reward * 0.08, 4)

        self.save()
        return dict(t)

    def set_user_profile(self, key: str, value: Any) -> None:
        clean_key = str(key).strip()
        if not clean_key:
            return
        self.state.setdefault("user_profile", {})[clean_key] = value
        self.save()

    def get_summary(self) -> str:
        t = self.traits
        stats = self.state.get("interaction_stats", {})
        lines = [
            f"Name: {self.name}",
            f"Tone: {self.state.get('tone', '')}",
            "Traits: " + ", ".join(f"{k}={v:.2f}" for k, v in t.items()),
            f"Interactions: {stats.get('total_interactions', 0)} | Avg Reward: {stats.get('avg_reward', 0.0):.3f}",
        ]
        profile = self.state.get("user_profile", {})
        if profile:
            lines.append("User Profile: " + ", ".join(f"{k}={v}" for k, v in profile.items()))
        return "\n".join(lines)
