"""Autoregressive text generation with KV-cache, sampling controls, streaming, and guardrails."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Generator, List, Optional, Protocol, Set

import torch
import torch.nn.functional as F

from core_engine.guardrail import GuardrailResult, SelfReflectionGuardrail
from core_engine.model import CustomLLM, KVCache


class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface required by TextGenerator."""

    def encode(self, text: str) -> List[int]: ...
    def decode(self, ids: List[int]) -> str: ...


@dataclass
class GenerationConfig:
    """Sampling and stopping controls for autoregressive text generation."""

    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    stop_token_ids: Optional[List[int]] = None
    use_cache: bool = True


class TextGenerator:
    """Runs autoregressive decoding on CustomLLM with optional KV-cache and guardrails."""

    def __init__(
        self,
        model: CustomLLM,
        tokenizer: TokenizerProtocol,
        guardrail: Optional[SelfReflectionGuardrail] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.guardrail = guardrail

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _build_stop_ids(self, config: GenerationConfig) -> Set[int]:
        stop_ids: Set[int] = set(config.stop_token_ids or [])
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None:
            stop_ids.add(int(eos_id))
        return stop_ids

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor, generated_ids: List[int], penalty: float
    ) -> torch.Tensor:
        if penalty == 1.0 or not generated_ids:
            return logits
        out = logits.clone()
        unique_ids = set(generated_ids)
        for token_id in unique_ids:
            if 0 <= token_id < out.shape[-1]:
                val = out[token_id]
                out[token_id] = val / penalty if val > 0 else val * penalty
        return out

    @staticmethod
    def _sample_next_token(logits: torch.Tensor, config: GenerationConfig) -> int:
        if config.temperature <= 0.0:
            return int(torch.argmax(logits).item())

        scaled = logits / config.temperature

        if config.top_k is not None and config.top_k > 0:
            top_k = min(config.top_k, scaled.shape[-1])
            threshold = torch.topk(scaled, top_k).values[-1]
            scaled = scaled.masked_fill(scaled < threshold, float("-inf"))

        if config.top_p is not None and 0.0 < config.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_mask = cumulative_probs > config.top_p
            # Keep the first token that pushes cumulative prob over top_p.
            sorted_mask[1:] = sorted_mask[:-1].clone()
            sorted_mask[0] = False
            indices_to_remove = sorted_indices[sorted_mask]
            scaled = scaled.masked_fill(
                torch.zeros_like(scaled, dtype=torch.bool).scatter_(0, indices_to_remove, True),
                float("-inf"),
            )

        probs = F.softmax(scaled, dim=-1)
        if not torch.isfinite(probs).all() or probs.sum().item() <= 0.0:
            return int(torch.argmax(logits).item())
        return int(torch.multinomial(probs, num_samples=1).item())

    def _encode_prompt(self, prompt: str) -> List[int]:
        ids = list(self.tokenizer.encode(prompt))
        max_len = self.model.config.max_seq_len
        if not ids:
            bos = getattr(self.tokenizer, "bos_token_id", None)
            ids = [int(bos)] if bos is not None else [0]
        if len(ids) >= max_len:
            ids = ids[-(max_len - 1) :]
        return ids

    @torch.no_grad()
    def _iter_token_ids(
        self, prompt_ids: List[int], config: GenerationConfig
    ) -> Generator[int, None, None]:
        was_training = self.model.training
        self.model.eval()
        try:
            device = self.device
            max_seq_len = self.model.config.max_seq_len
            stop_ids = self._build_stop_ids(config)
            generated: List[int] = []
            seen_for_penalty: List[int] = list(prompt_ids)

            allowed_new = min(config.max_new_tokens, max(0, max_seq_len - len(prompt_ids)))
            if allowed_new == 0:
                return

            past_kvs: Optional[List[KVCache]] = None
            input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            for step in range(allowed_new):
                if config.use_cache:
                    output = self.model(input_tensor, past_kvs=past_kvs, use_cache=True)
                    past_kvs = output.past_kvs
                else:
                    output = self.model(input_tensor, use_cache=False)

                next_logits = output.logits[0, -1, :]
                next_logits = self._apply_repetition_penalty(
                    next_logits, seen_for_penalty, config.repetition_penalty
                )
                next_id = self._sample_next_token(next_logits, config)

                if next_id in stop_ids:
                    break

                generated.append(next_id)
                seen_for_penalty.append(next_id)
                yield next_id

                if config.use_cache:
                    input_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
                else:
                    combined = (prompt_ids + generated)[-max_seq_len:]
                    input_tensor = torch.tensor([combined], dtype=torch.long, device=device)
        finally:
            if was_training:
                self.model.train()

    def generate(
        self, prompt: str, config: Optional[GenerationConfig] = None
    ) -> Dict[str, object]:
        """Generate a completion for ``prompt`` and return text, timing, and guardrail stats."""
        cfg = config or GenerationConfig()
        prompt_ids = self._encode_prompt(prompt)

        t0 = time.perf_counter()
        generated_ids = list(self._iter_token_ids(prompt_ids, cfg))
        elapsed = time.perf_counter() - t0

        text = self.tokenizer.decode(generated_ids)
        guardrail_result: Optional[GuardrailResult] = None
        if self.guardrail is not None:
            guardrail_result = self.guardrail.evaluate(query=prompt, response=text)

        n_tok = len(generated_ids)
        tps = n_tok / elapsed if elapsed > 0 else 0.0
        return {
            "text": text,
            "tokens_generated": n_tok,
            "elapsed_sec": elapsed,
            "tokens_per_sec": tps,
            "guardrail": guardrail_result,
        }

    def generate_stream(
        self, prompt: str, config: Optional[GenerationConfig] = None
    ) -> Generator[str, None, None]:
        """Yield generated text deltas incrementally as tokens are decoded."""
        cfg = config or GenerationConfig()
        prompt_ids = self._encode_prompt(prompt)
        generated_ids: List[int] = []
        emitted = ""

        for token_id in self._iter_token_ids(prompt_ids, cfg):
            generated_ids.append(token_id)
            decoded = self.tokenizer.decode(generated_ids)
            if len(decoded) > len(emitted):
                delta = decoded[len(emitted) :]
                emitted = decoded
                yield delta
            elif decoded and decoded != emitted:
                emitted = decoded
                yield decoded
