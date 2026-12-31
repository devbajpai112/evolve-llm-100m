"""Pure PyTorch decoder-only Transformer LLM with GQA, RoPE, SwiGLU, KV-cache, and LoRA."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import ModelConfig

KVCache = Tuple[torch.Tensor, torch.Tensor]


@dataclass
class ModelOutput:
    """Output container returned by CustomLLM.forward().

    Attributes:
        logits: Unnormalized next-token logits of shape (batch, seq_len, vocab_size).
        loss: Optional scalar cross-entropy loss when ``targets`` is provided.
        past_kvs: Optional list of (key, value) cache tuples per layer when ``use_cache=True``.
    """

    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    past_kvs: Optional[List[KVCache]] = None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self._norm(x.float()).type_as(x)
        return normed * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) with cached cosine/sine tables."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        positions = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(positions, self.inv_freq)  # (seq_len, head_dim // 2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, head_dim)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self.max_seq_len = seq_len

    def forward(
        self, seq_len: int, offset: int = 0, dtype: torch.dtype = torch.float32
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        required = offset + seq_len
        if required > self.cos_cached.shape[0]:
            self._build_cache(required)
        cos = self.cos_cached[offset:required].to(dtype=dtype)
        sin = self.sin_cached[offset:required].to(dtype=dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors.

    Args:
        q: Shape (batch, num_heads, seq_len, head_dim)
        k: Shape (batch, num_kv_heads, seq_len, head_dim)
        cos: Shape (seq_len, head_dim)
        sin: Shape (seq_len, head_dim)
    """
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat key/value heads along the head dimension for Grouped-Query Attention."""
    if n_rep == 1:
        return x
    bsz, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)
    )


class MultiHeadAttention(nn.Module):
    """Grouped-Query Causal Self-Attention with RoPE and optional KV-cache."""

    def __init__(self, config: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_heads // config.num_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.use_qk_norm = bool(getattr(config, "use_qk_norm", False))
        nope_every = int(getattr(config, "nope_every", 0))
        self.skip_rope = nope_every > 0 and ((layer_idx + 1) % nope_every == 0)

        self.q_proj = nn.Linear(config.embed_dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.embed_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.embed_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.embed_dim, bias=False)
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        past_len = past_kv[0].shape[2] if past_kv is not None else 0
        if not self.skip_rope:
            cos, sin = rope(seq_len=seq_len, offset=past_len, dtype=q.dtype)
            q, k = apply_rotary_emb(q, k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        new_kv: Optional[KVCache] = (k, v) if use_cache else None

        k_exp = repeat_kv(k, self.num_kv_groups)
        v_exp = repeat_kv(v, self.num_kv_groups)

        kv_len = k_exp.shape[2]
        attn_drop = self.dropout if self.training else 0.0

        if past_len == 0 and seq_len == kv_len:
            attn_out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=None, dropout_p=attn_drop, is_causal=True
            )
        elif seq_len == 1:
            # Single-token autoregressive decode attends to all cached + current tokens.
            attn_out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=None, dropout_p=attn_drop, is_causal=False
            )
        else:
            # Chunked prefill with cache: query at global pos (past_len + i) sees keys <= global pos.
            q_pos = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=x.device).unsqueeze(0)
            causal_mask = k_pos <= q_pos  # bool mask, True = allowed to attend
            attn_out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=causal_mask, dropout_p=attn_drop, is_causal=False
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        out = self.resid_dropout(self.o_proj(attn_out))
        return out, new_kv


class SwiGLUFeedForward(nn.Module):
    """SwiGLU gated feed-forward network."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.embed_dim, config.ffn_dim, bias=False)
        self.w_up = nn.Linear(config.embed_dim, config.ffn_dim, bias=False)
        self.w_down = nn.Linear(config.ffn_dim, config.embed_dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer decoder block with RMSNorm, GQA, and SwiGLU."""

    def __init__(self, config: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.embed_dim, eps=config.rms_norm_eps)
        self.attn = MultiHeadAttention(config, layer_idx=layer_idx)
        self.ffn_norm = RMSNorm(config.embed_dim, eps=config.rms_norm_eps)
        self.ffn = SwiGLUFeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        attn_out, new_kv = self.attn(self.attn_norm(x), rope=rope, past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_kv


class CustomLLM(nn.Module):
    """Pure PyTorch Decoder-Only Language Model (GQA + RoPE + SwiGLU + RMSNorm)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing: bool = False

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.embed_dim)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.layers = nn.ModuleList([TransformerBlock(config, layer_idx=i) for i in range(config.num_layers)])
        self.norm = RMSNorm(config.embed_dim, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Apply residual output projection scaling (GPT-2 / LLaMA style stability init).
        resid_std = 0.02 / math.sqrt(2 * config.num_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.ffn.w_down.weight, mean=0.0, std=resid_std)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _run_block(self, block: TransformerBlock, x: torch.Tensor) -> torch.Tensor:
        out, _ = block(x, rope=self.rope, past_kv=None, use_cache=False)
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[List[KVCache]] = None,
        use_cache: bool = False,
    ) -> ModelOutput:
        """Run a forward pass through the decoder stack.

        Args:
            input_ids: Token ID tensor of shape (batch, seq_len).
            targets: Optional target token IDs of shape (batch, seq_len), aligned with logits.
                Positions equal to -100 are ignored in the cross-entropy loss.
            past_kvs: Optional list of (k, v) cache tuples for each layer.
            use_cache: If True, return updated KV caches in ``ModelOutput.past_kvs``.

        Returns:
            ModelOutput dataclass with ``logits``, ``loss``, and ``past_kvs``.
        """
        x = self.emb_dropout(self.tok_embeddings(input_ids))
        new_kvs: Optional[List[KVCache]] = [] if use_cache else None

        use_ckpt = self.gradient_checkpointing and self.training and not use_cache and past_kvs is None
        for idx, layer in enumerate(self.layers):
            layer_past = past_kvs[idx] if past_kvs is not None else None
            if use_ckpt:
                x = checkpoint(self._run_block, layer, x, use_reentrant=False)
            else:
                x, layer_kv = layer(x, rope=self.rope, past_kv=layer_past, use_cache=use_cache)
                if new_kvs is not None and layer_kv is not None:
                    new_kvs.append(layer_kv)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return ModelOutput(logits=logits, loss=loss, past_kvs=new_kvs)

    def count_parameters(self, trainable_only: bool = False) -> int:
        """Count unique model parameters (tied weights are counted once)."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return parameter counts grouped by architectural component."""
        tok_emb = self.tok_embeddings.weight.numel()
        attn_params = sum(p.numel() for layer in self.layers for p in layer.attn.parameters())
        ffn_params = sum(p.numel() for layer in self.layers for p in layer.ffn.parameters())
        norm_params = sum(
            p.numel()
            for layer in self.layers
            for p in (*layer.attn_norm.parameters(), *layer.ffn_norm.parameters())
        ) + sum(p.numel() for p in self.norm.parameters())
        lm_head = 0 if self.config.tie_word_embeddings else self.lm_head.weight.numel()
        total = self.count_parameters(trainable_only=False)
        return {
            "tok_embeddings": tok_emb,
            "attention": attn_params,
            "ffn": ffn_params,
            "norms": norm_params,
            "lm_head_untied": lm_head,
            "total": total,
            "trainable": self.count_parameters(trainable_only=True),
        }

    def configure_optimizers(
        self,
        weight_decay: float,
        lr: float,
        betas: Tuple[float, float] = (0.9, 0.95),
        device_type: str = "cpu",
    ) -> torch.optim.AdamW:
        """Create an AdamW optimizer with weight decay applied only to 2D+ trainable tensors."""
        seen_ids: set[int] = set()
        decay_params: List[torch.nn.Parameter] = []
        nodecay_params: List[torch.nn.Parameter] = []

        for _, param in self.named_parameters():
            if not param.requires_grad or id(param) in seen_ids:
                continue
            seen_ids.add(id(param))
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)

        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        use_fused = device_type == "cuda"
        try:
            return torch.optim.AdamW(optim_groups, lr=lr, betas=betas, fused=use_fused)
        except TypeError:
            return torch.optim.AdamW(optim_groups, lr=lr, betas=betas)

    def save_checkpoint(
        self,
        path: Union[str, Path],
        optimizer: Optional[torch.optim.Optimizer] = None,
        step: int = 0,
        extra: Optional[Dict] = None,
    ) -> Path:
        """Save model config, weights, and optional optimizer/training metadata."""
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config.to_dict(),
            "model_state_dict": self.state_dict(),
            "step": step,
        }
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        if extra is not None:
            payload["extra"] = extra
        torch.save(payload, ckpt_path)
        return ckpt_path

    @classmethod
    def from_checkpoint(
        cls,
        path: Union[str, Path],
        device: str = "cpu",
    ) -> Tuple["CustomLLM", Dict]:
        """Instantiate CustomLLM from a checkpoint file, returning (model, metadata)."""
        ckpt_path = Path(path)
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg_dict = payload.get("config") or payload.get("model_config")
        if cfg_dict is None:
            raise KeyError("Checkpoint missing 'config' or 'model_config' entry")
        config = ModelConfig.from_dict(cfg_dict)
        model = cls(config)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        if config.tie_word_embeddings:
            model.lm_head.weight = model.tok_embeddings.weight
        model.to(device)
        metadata = {
            "step": payload.get("step", 0),
            "extra": payload.get("extra", {}),
            "has_optimizer": "optimizer_state_dict" in payload,
            "optimizer_state_dict": payload.get("optimizer_state_dict"),
        }
        return model, metadata


class LoRALinear(nn.Module):
    """Pure-PyTorch Low-Rank Adaptation wrapper for nn.Linear layers."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for p in self.base_layer.parameters():
            p.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        self.lora_A = nn.Parameter(torch.empty((rank, in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_x = self.dropout(x)
        delta = F.linear(F.linear(lora_x, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        """Fold the LoRA delta directly into the wrapped base nn.Linear and return it."""
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        self.base_layer.weight.data.add_(delta_w.to(dtype=self.base_layer.weight.dtype))
        return self.base_layer


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_names: Iterable[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "w_gate",
        "w_up",
        "w_down",
    ),
    dropout: float = 0.05,
) -> int:
    """Freeze base weights and inject LoRALinear adapters into matching nn.Linear modules.

    Returns:
        Number of layers wrapped with LoRALinear.
    """
    target_set = set(target_names)
    for param in model.parameters():
        param.requires_grad = False

    replaced = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                setattr(
                    module,
                    child_name,
                    LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
                )
                replaced += 1
    return replaced


def merge_lora(model: nn.Module) -> int:
    """Merge all LoRALinear adapters back into standard nn.Linear layers.

    Returns:
        Number of LoRA layers merged.
    """
    merged = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                base_linear = child.merge_into_base()
                setattr(module, child_name, base_linear)
                merged += 1
    return merged


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only LoRA adapter parameter tensors from a model."""
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }
