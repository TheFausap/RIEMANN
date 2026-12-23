#!/usr/bin/env python3
"""
Standalone Tokenix tokenizer-graph smoothness penalty for RIEMANN (zero SciPy dep).

Adapted faithfully from https://github.com/TheFausap/Tokenix:
  - Loads a Hugging Face BPE ``tokenizer.json`` (including our from-scratch BabyLM BPE).
  - Builds a tokenizer-intrinsic graph (``prefix`` trie + space variants, ``merge`` DAG,
    or ``contain`` substring Hasse diagram) strictly from the tokenizer itself — no
    external data or pretrained weights (100% BabyLM Strict-Small compliant).
  - Computes the row-normalised ``mode="cosine"`` (default) or ``mode="rayleigh"``
    normalised-Laplacian smoothness penalty on ``model.encoder.embed.weight``.

Keeping this module outside ``model`` guarantees zero inference overhead and zero
changes to ``model.state_dict()`` or ``hf_riemann.py`` exports.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class TokenizerSpec:
    tokens: List[bytes]
    merges: List[Tuple[int, int, int]] = field(default_factory=list)
    aliases: dict = field(default_factory=dict)
    synthetic: set = field(default_factory=set)

    def __post_init__(self) -> None:
        self.index = {t: i for i, t in enumerate(self.tokens)}
        if len(self.index) != len(self.tokens):
            raise ValueError("duplicate tokens in vocabulary")

    def __len__(self) -> int:
        return len(self.tokens)


def _byte_decoder() -> dict:
    """Inverse of GPT-2's ``bytes_to_unicode`` table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def load_hf_tokenizer_json(path: str | Path) -> TokenizerSpec:
    """Read a Hugging Face ``tokenizer.json`` BPE model."""
    p = Path(path)
    if p.is_dir():
        p = p / "tokenizer.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    model = data["model"]
    if model.get("type", "BPE") != "BPE":
        raise ValueError(f"unsupported tokenizer model: {model.get('type')}")
    vocab: dict = model["vocab"]

    decoder = _byte_decoder()
    byte_level = all(ch in decoder for tok in vocab for ch in tok)

    def to_bytes(tok: str) -> bytes:
        return bytes(decoder[ch] for ch in tok) if byte_level else tok.encode("utf-8")

    vocab_ids = set(vocab.values())
    added = {
        t["id"]: t["content"].encode("utf-8")
        for t in data.get("added_tokens", [])
        if t["id"] not in vocab_ids
    }
    size = max([*vocab_ids, *added]) + 1
    tokens: List[Optional[bytes]] = [None] * size
    for tok, i in vocab.items():
        tokens[i] = to_bytes(tok)

    first = {t: i for i, t in enumerate(tokens) if t is not None}
    aliases: dict = {}
    synthetic: set = set()
    # Mark special added tokens (e.g. <pad>, <s>, </s>, <unk>) as synthetic so they
    # don't receive string-based graph edges.
    for t in data.get("added_tokens", []):
        if t.get("special", False):
            synthetic.add(t["id"])
    for i, b in sorted(added.items()):
        if b in first:
            aliases[i] = first[b]
            tokens[i] = b"<alias:" + b + b">"
            synthetic.add(i)
        else:
            tokens[i] = first[b] = b
    for i, t in enumerate(tokens):
        if t is None:
            tokens[i] = f"<unused_{i}>".encode()
            synthetic.add(i)

    merges = []
    for m in model.get("merges", []):
        a, b = m.split(" ", 1) if isinstance(m, str) else m
        c = a + b
        if a in vocab and b in vocab and c in vocab:
            merges.append((vocab[a], vocab[b], vocab[c]))

    return TokenizerSpec(tokens, merges, aliases, synthetic)  # type: ignore[arg-type]


def _dedup_edges(pairs: Iterable[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
    undirected = set()
    for u, v in pairs:
        if u == v:
            continue
        undirected.add((u, v) if u < v else (v, u))
    if not undirected:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    arr = np.array(sorted(undirected), dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def _substrings(s: bytes) -> Iterable[bytes]:
    n = len(s)
    for i in range(n):
        for j in range(i + 1, n + 1):
            if j - i < n:
                yield s[i:j]


def build_edges(
    spec: TokenizerSpec,
    graph: str = "prefix",
    space_variants: bool = True,
    max_len: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build deduplicated undirected edge list ``(rows, cols)`` with ``rows < cols``."""
    pairs: List[Tuple[int, int]] = []
    index = spec.index
    synth = spec.synthetic

    if graph == "prefix":
        for u, s in enumerate(spec.tokens):
            if u in synth:
                continue
            for k in range(len(s) - 1, 0, -1):
                t = index.get(s[:k])
                if t is not None and t not in synth:
                    pairs.append((u, t))
                    break
            if space_variants and s[:1] == b" " and len(s) > 1:
                t = index.get(s[1:])
                if t is not None and t not in synth:
                    pairs.append((u, t))
    elif graph == "merge":
        for a, b, c in spec.merges:
            if a in synth or b in synth or c in synth:
                continue
            pairs.append((c, a))
            pairs.append((c, b))
    elif graph == "contain":
        for u, s in enumerate(spec.tokens):
            if u in synth:
                continue
            below = {index[x] for x in _substrings(s[:max_len] if len(s) > max_len else s) if x in index}
            if len(s) > max_len:
                below |= {index[x] for x in _substrings(s[-max_len:]) if x in index}
            below.discard(u)
            below -= synth
            for t in below:
                ts = spec.tokens[t]
                if not any(v != t and ts in spec.tokens[v] for v in below):
                    pairs.append((u, t))
    else:
        raise ValueError(f"unknown tokenix graph {graph!r}; choose prefix | merge | contain")

    return _dedup_edges(pairs)


class TokenixGraphPenalty(nn.Module):
    """Normalised-Laplacian smoothness penalty on an embedding matrix.

    ``mode="cosine"`` (default): energy on unit-normalised rows,
    ``sum_ij a_ij ||u_i - u_j||^2`` with ``a_ij = w_ij / sqrt(d_i d_j)`` normalised
    to sum to 1. Row norms receive zero gradient, preventing unseen-token inflation.

    ``mode="rayleigh"``: ``tr(E^T L E) / ||E_in_graph||_F^2``.
    """

    def __init__(
        self,
        n_vocab: int,
        rows: np.ndarray,
        cols: np.ndarray,
        mode: str = "cosine",
        perm: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        if mode not in ("cosine", "rayleigh"):
            raise ValueError(f"unknown mode {mode!r}; choose cosine | rayleigh")
        if len(rows) == 0:
            raise ValueError("Tokenix graph has zero edges")
        if perm is not None:
            rows = perm[rows]
            cols = perm[cols]
        w = np.ones(len(rows), dtype=np.float64)
        deg = np.bincount(rows, weights=w, minlength=n_vocab) + np.bincount(cols, weights=w, minlength=n_vocab)
        scale = np.zeros(n_vocab, dtype=np.float64)
        scale[deg > 0] = deg[deg > 0] ** -0.5
        if mode == "cosine":
            w = w * scale[rows] * scale[cols]
            w = w / w.sum()

        self.register_buffer("rows", torch.as_tensor(rows, dtype=torch.long))
        self.register_buffer("cols", torch.as_tensor(cols, dtype=torch.long))
        self.register_buffer("w", torch.as_tensor(w, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("in_graph", torch.as_tensor(deg > 0, dtype=torch.bool))
        self.n_vocab = n_vocab
        self.mode = mode
        self.n_edges = int(len(rows))
        self.n_active = int((deg > 0).sum())

    def forward(self, E: torch.Tensor) -> torch.Tensor:
        E = E[: self.n_vocab].float()
        if self.mode == "cosine":
            X = E / E.norm(dim=1, keepdim=True).clamp_min(1e-8)
            return (self.w * (X[self.rows] - X[self.cols]).pow(2).sum(dim=1)).sum()
        X = E * self.scale[:, None]
        diff = X[self.rows] - X[self.cols]
        return (self.w * diff.pow(2).sum(dim=1)).sum() / E[self.in_graph].pow(2).sum().clamp_min(1e-12)

    @torch.no_grad()
    def edge_cosine(self, E: torch.Tensor) -> float:
        """Mean cosine similarity of mean-centred embeddings across graph edges."""
        E = E[: self.n_vocab].float()
        mu = E[self.in_graph].mean(dim=0, keepdim=True)
        X = E - mu
        X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return float((X[self.rows] * X[self.cols]).sum(dim=1).mean().item())


def build_tokenix_penalty(
    tokenizer_path: str | Path,
    graph: str = "prefix",
    mode: str = "cosine",
    shuffle: bool = False,
    seed: int = 42,
    space_variants: bool = True,
) -> TokenixGraphPenalty:
    spec = load_hf_tokenizer_json(tokenizer_path)
    rows, cols = build_edges(spec, graph=graph, space_variants=space_variants)
    perm = None
    if shuffle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(spec))
    return TokenixGraphPenalty(n_vocab=len(spec), rows=rows, cols=cols, mode=mode, perm=perm)
