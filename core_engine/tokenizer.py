"""Custom Hindi-English-Hinglish BPE tokenizer built on HuggingFace ``tokenizers``.

Uses NFKC normalization with ByteLevel pre-tokenization and decoding so
Devanagari Hindi, Latin English, Hinglish, source code, numbers, punctuation,
and emojis all round-trip cleanly with zero ``<unk>`` token loss.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SPECIAL_TOKENS: list[str] = [
    "<|pad|>",        # 0
    "<|bos|>",        # 1
    "<|eos|>",        # 2
    "<|unk|>",        # 3
    "<|system|>",     # 4
    "<|user|>",       # 5
    "<|assistant|>",  # 6
    "<|memory|>",     # 7
    "<|end|>",        # 8
]

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
MEMORY_TOKEN = "<|memory|>"
END_TOKEN = "<|end|>"

SPECIAL_TOKEN_IDS: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}


def _build_base_tokenizer() -> Tokenizer:
    """Create an untrained ByteLevel BPE tokenizer with NFKC normalization."""
    tokenizer = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    tokenizer.normalizer = normalizers.NFKC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


class CustomBPETokenizer:
    """Wrapper around a custom ByteLevel BPE tokenizer for Hindi/English/Hinglish."""

    FORMAT_VERSION = 1

    def __init__(self, tokenizer: Tokenizer | None = None, metadata: dict | None = None) -> None:
        self._tokenizer: Tokenizer = tokenizer if tokenizer is not None else _build_base_tokenizer()
        self._metadata: dict = dict(metadata) if metadata is not None else {}

        # Ensure special tokens exist if a fresh untrained tokenizer was created.
        if tokenizer is None:
            special_added = [
                AddedToken(tok, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
                for tok in SPECIAL_TOKENS
            ]
            self._tokenizer.add_special_tokens(special_added)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return int(self._tokenizer.get_vocab_size(with_added_tokens=True))

    @property
    def pad_token_id(self) -> int:
        return self._special_id(PAD_TOKEN)

    @property
    def bos_token_id(self) -> int:
        return self._special_id(BOS_TOKEN)

    @property
    def eos_token_id(self) -> int:
        return self._special_id(EOS_TOKEN)

    @property
    def unk_token_id(self) -> int:
        return self._special_id(UNK_TOKEN)

    @property
    def system_token_id(self) -> int:
        return self._special_id(SYSTEM_TOKEN)

    @property
    def user_token_id(self) -> int:
        return self._special_id(USER_TOKEN)

    @property
    def assistant_token_id(self) -> int:
        return self._special_id(ASSISTANT_TOKEN)

    @property
    def memory_token_id(self) -> int:
        return self._special_id(MEMORY_TOKEN)

    @property
    def end_token_id(self) -> int:
        return self._special_id(END_TOKEN)

    @property
    def special_tokens(self) -> dict[str, int]:
        return {tok: self._special_id(tok) for tok in SPECIAL_TOKENS}

    @property
    def metadata(self) -> dict:
        return dict(self._metadata)

    @property
    def backend(self) -> Tokenizer:
        return self._tokenizer

    def __len__(self) -> int:
        return self.vocab_size

    def _special_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            return SPECIAL_TOKEN_IDS[token]
        return int(token_id)

    def token_to_id(self, token: str) -> int | None:
        return self._tokenizer.token_to_id(token)

    def id_to_token(self, token_id: int) -> str | None:
        return self._tokenizer.id_to_token(token_id)

    def get_vocab(self, with_added_tokens: bool = True) -> dict[str, int]:
        return self._tokenizer.get_vocab(with_added_tokens=with_added_tokens)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        files: list[str | Path],
        vocab_size: int = 16384,
        min_frequency: int = 2,
        save_dir: str | Path | None = None,
    ) -> "CustomBPETokenizer":
        """Train the BPE tokenizer from scratch on plain-text corpus files.

        Parameters
        ----------
        files:
            List of UTF-8 text file paths to train on.
        vocab_size:
            Target vocabulary size (must be at least ``len(SPECIAL_TOKENS) + 256``).
        min_frequency:
            Minimum pair frequency required to perform a BPE merge.
        save_dir:
            If provided, saves ``tokenizer.json`` and ``metadata.json`` there.
        """
        file_paths = [Path(f) for f in files]
        if not file_paths:
            raise ValueError("No training files provided.")

        missing = [str(p) for p in file_paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Training files not found: {missing}")

        min_vocab = len(SPECIAL_TOKENS) + 256
        if vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size={vocab_size} is too small for ByteLevel BPE with "
                f"{len(SPECIAL_TOKENS)} special tokens (minimum is {min_vocab})."
            )

        tokenizer = _build_base_tokenizer()
        special_added = [
            AddedToken(tok, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
            for tok in SPECIAL_TOKENS
        ]

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_added,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )

        tokenizer.train(files=[str(p) for p in file_paths], trainer=trainer)
        self._tokenizer = tokenizer

        # Sanity-check exact IDs for all special tokens.
        for expected_id, tok in enumerate(SPECIAL_TOKENS):
            actual_id = self._tokenizer.token_to_id(tok)
            if actual_id != expected_id:
                raise RuntimeError(
                    f"Special token {tok!r} got id {actual_id}, expected {expected_id}."
                )

        self._metadata = {
            "format_version": self.FORMAT_VERSION,
            "type": "CustomBPETokenizer",
            "model": "BPE",
            "normalizer": "NFKC",
            "pre_tokenizer": "ByteLevel(add_prefix_space=False)",
            "decoder": "ByteLevel",
            "target_vocab_size": int(vocab_size),
            "vocab_size": int(self.vocab_size),
            "min_frequency": int(min_frequency),
            "special_tokens": self.special_tokens,
            "trained_files": [p.name for p in file_paths],
            "num_trained_files": len(file_paths),
        }

        if save_dir is not None:
            self.save(save_dir)

        return self

    # ------------------------------------------------------------------
    # Encoding / Decoding
    # ------------------------------------------------------------------
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Encode a string into token IDs."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}")
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        ids = list(encoding.ids)
        if add_bos:
            ids.insert(0, self.bos_token_id)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: Sequence[int] | Iterable[int], skip_special_tokens: bool = True) -> str:
        """Decode a sequence of token IDs back into a string."""
        int_ids = [int(i) for i in ids]
        return self._tokenizer.decode(int_ids, skip_special_tokens=skip_special_tokens)

    def encode_batch(
        self,
        texts: list[str],
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[list[int]]:
        """Encode a batch of strings in parallel using the Rust tokenizer engine."""
        if not texts:
            return []
        encodings = self._tokenizer.encode_batch(texts, add_special_tokens=False)
        results: list[list[int]] = []
        bos_id = self.bos_token_id
        eos_id = self.eos_token_id
        for enc in encodings:
            ids = list(enc.ids)
            if add_bos:
                ids.insert(0, bos_id)
            if add_eos:
                ids.append(eos_id)
            results.append(ids)
        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, save_dir: str | Path) -> Path:
        """Save ``tokenizer.json`` and ``metadata.json`` into ``save_dir``."""
        target = Path(save_dir)
        target.mkdir(parents=True, exist_ok=True)

        tokenizer_path = target / "tokenizer.json"
        self._tokenizer.save(str(tokenizer_path))

        metadata = dict(self._metadata)
        metadata.update(
            {
                "format_version": self.FORMAT_VERSION,
                "type": "CustomBPETokenizer",
                "vocab_size": int(self.vocab_size),
                "special_tokens": self.special_tokens,
            }
        )
        metadata_path = target / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._metadata = metadata
        return target

    @classmethod
    def load(cls, save_dir: str | Path) -> "CustomBPETokenizer":
        """Load a saved ``CustomBPETokenizer`` from a directory (or ``tokenizer.json`` path)."""
        path = Path(save_dir)
        if path.is_file():
            tokenizer_path = path
            metadata_path = path.parent / "metadata.json"
        else:
            tokenizer_path = path / "tokenizer.json"
            metadata_path = path / "metadata.json"

        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        metadata: dict = {}
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        return cls(tokenizer=tokenizer, metadata=metadata)
