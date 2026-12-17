"""BPE-Safe Tokenizer & `<tool_call>` SpanPolicy Tagger.

Implements:
1. `DeterministicTokenizer`: zero-dependency deterministic word/subword tokenizer with
   exact character offsets.
2. `SimulatedBPETokenizer`: configurable BPE-like tokenizer supporting explicit split
   and straddling merges around `<tool_call>` / `</tool_call>` boundaries (used both
   for adversarial boundary testing and BPE-safety verification).
3. `try_load_hf_tokenizer`: optional HuggingFace Llama-3.1 tokenizer loader if
   `transformers` is installed, with automatic fallback to `DeterministicTokenizer`.
4. `tag_tool_call_spans`: strict BPE-boundary-safe `PolicySpan` tagger matching
   `KVProve/Policy.lean` (`SpanPolicy.exact` vs `SpanPolicy.clippedGap`).

BPE Boundary Safety Invariant:
    Every token whose character span `[char_start, char_end)` overlaps ANY character of:
      - a `<tool_call> ... </tool_call>` block (including both delimiters),
      - an unclosed `<tool_call> ...` suffix through end-of-text,
      - a stray `</tool_call>` delimiter, or
      - any partial delimiter fragment (`<tool_call`, `tool_call>`, `</tool_call`, etc.)
    is conservatively tagged `"exact"` (`cap = 0`), with zero escape hatch into
    `"clippedGap"` prose.
"""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

OPEN_TAG = "<tool_call>"
CLOSE_TAG = "</tool_call>"

# FlashProve reference clipped-gap parameters (`KVProve/Policy.lean`: `SpanPolicy.flashProveGap`)
DEFAULT_CLIP_C = 25856
DEFAULT_THETA = 512
DEFAULT_CAP = 1


@dataclass(frozen=True)
class PolicySpan:
    """Contiguous token span `[start, end)` governed by `policy`.

    Matches `KVProve/Policy.lean`'s `PolicySpan` (`start`, `len = end - start`, `policy`).
    """

    start: int
    end: int
    policy: Literal["clippedGap", "exact"]
    C: int = DEFAULT_CLIP_C
    theta: int = DEFAULT_THETA
    cap: int = DEFAULT_CAP

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Invalid PolicySpan bounds: [{self.start}, {self.end})")
        if self.policy not in ("clippedGap", "exact"):
            raise ValueError(f"Unknown span policy: {self.policy!r}")

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def effective_cap(self) -> int:
        return 0 if self.policy == "exact" else self.cap

    def to_dict(self) -> dict:
        d: dict = {
            "start": self.start,
            "end": self.end,
            "len": self.length,
            "policy": self.policy,
            "cap": self.effective_cap,
        }
        if self.policy == "clippedGap":
            d["C"] = self.C
            d["theta"] = self.theta
        return d


@dataclass(frozen=True)
class TokenWithOffset:
    """A single token with its ID, surface text, and `[char_start, char_end)` offsets."""

    token_id: int
    text: str
    char_start: int
    char_end: int


def is_valid_partition(spans: Sequence[PolicySpan], total_len: int) -> bool:
    """Check that `spans` forms a contiguous, non-overlapping partition of `[0, total_len)`.

    Mirrors `KVProve/Policy.lean`'s `isValidPartition`.
    """
    pos = 0
    for sp in spans:
        if sp.start != pos or sp.end < sp.start:
            return False
        pos = sp.end
    return pos == total_len


class TokenizerBase(ABC):
    """Abstract tokenizer interface providing exact character offsets."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        ...

    @abstractmethod
    def encode_with_offsets(self, text: str) -> list[TokenWithOffset]:
        ...

    def encode(self, text: str) -> list[int]:
        return [tok.token_id for tok in self.encode_with_offsets(text)]

    def decode(self, tokens: Sequence[TokenWithOffset]) -> str:
        return "".join(tok.text for tok in tokens)


class DeterministicTokenizer(TokenizerBase):
    """Zero-dependency deterministic word/punctuation/subword tokenizer.

    Splits text into contiguous pieces (whitespace, alphanumeric words, punctuation)
    while intentionally NOT hardcoding `<tool_call>` as an atomic special token so
    that BPE-like subword splitting across delimiters is genuinely exercised.
    Token IDs are deterministically derived via BLAKE2b into `[0, vocab_size)`.
    """

    # Splits into runs of letters/digits, whitespace, or individual symbols/punctuation.
    _PIECE_RE = re.compile(r"\s+|[A-Za-z0-9]+|[^\sA-Za-z0-9]")

    def __init__(self, vocab_size: int = 128_256) -> None:
        if vocab_size < 16:
            raise ValueError("vocab_size must be >= 16")
        self._vocab_size = vocab_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def _piece_to_id(self, piece: str) -> int:
        digest = hashlib.blake2b(
            piece.encode("utf-8"), digest_size=8, person=b"KVProve/TokV1"
        ).digest()
        return int.from_bytes(digest, "little") % self._vocab_size

    def encode_with_offsets(self, text: str) -> list[TokenWithOffset]:
        out: list[TokenWithOffset] = []
        for match in self._PIECE_RE.finditer(text):
            piece = match.group(0)
            out.append(
                TokenWithOffset(
                    token_id=self._piece_to_id(piece),
                    text=piece,
                    char_start=match.start(),
                    char_end=match.end(),
                )
            )
        return out


class SimulatedBPETokenizer(TokenizerBase):
    """Deterministic tokenizer that applies explicit subword/straddling token splits.

    Useful for verifying BPE-boundary safety when a BPE vocabulary splits `<tool_call>`
    into arbitrary fragments (`<to`, `ol_`, `call>`) or merges delimiter characters with
    adjacent prose (`Run<tool`, `call>done`).
    """

    def __init__(
        self,
        forced_pieces: Sequence[str] = (),
        vocab_size: int = 128_256,
    ) -> None:
        self._vocab_size = vocab_size
        # Longest-match-first so straddling merges take priority when present.
        self._forced = sorted(set(forced_pieces), key=len, reverse=True)
        self._fallback = DeterministicTokenizer(vocab_size=vocab_size)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def _piece_to_id(self, piece: str) -> int:
        digest = hashlib.blake2b(
            piece.encode("utf-8"), digest_size=8, person=b"KVProve/BPEv1"
        ).digest()
        return int.from_bytes(digest, "little") % self._vocab_size

    def encode_with_offsets(self, text: str) -> list[TokenWithOffset]:
        out: list[TokenWithOffset] = []
        i = 0
        n = len(text)
        while i < n:
            matched: Optional[str] = None
            for piece in self._forced:
                if piece and text.startswith(piece, i):
                    matched = piece
                    break
            if matched is not None:
                end = i + len(matched)
                out.append(
                    TokenWithOffset(
                        token_id=self._piece_to_id(matched),
                        text=matched,
                        char_start=i,
                        char_end=end,
                    )
                )
                i = end
            else:
                # Emit one character or fallback piece up to the next forced match
                next_forced = n
                for piece in self._forced:
                    if not piece:
                        continue
                    pos = text.find(piece, i + 1)
                    if pos != -1 and pos < next_forced:
                        next_forced = pos
                chunk = text[i:next_forced]
                for sub in self._fallback.encode_with_offsets(chunk):
                    out.append(
                        TokenWithOffset(
                            token_id=sub.token_id,
                            text=sub.text,
                            char_start=i + sub.char_start,
                            char_end=i + sub.char_end,
                        )
                    )
                i = next_forced
        return out


class _HFTokenizerAdapter(TokenizerBase):
    """Adapter wrapping a HuggingFace `PreTrainedTokenizerFast` with exact offsets."""

    def __init__(self, hf_tok) -> None:
        self._tok = hf_tok

    @property
    def vocab_size(self) -> int:
        return int(len(self._tok))

    def encode_with_offsets(self, text: str) -> list[TokenWithOffset]:
        enc = self._tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        out: list[TokenWithOffset] = []
        for tid, (s, e) in zip(ids, offsets):
            out.append(
                TokenWithOffset(
                    token_id=int(tid),
                    text=text[s:e],
                    char_start=int(s),
                    char_end=int(e),
                )
            )
        return out


def try_load_hf_tokenizer(
    model_name: str = "meta-llama/Llama-3.1-8B-Instruct",
    local_files_only: bool = True,
) -> TokenizerBase:
    """Attempt to load a HuggingFace fast tokenizer; fall back to `DeterministicTokenizer`."""
    try:
        from transformers import AutoTokenizer  # type: ignore

        hf_tok = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only, use_fast=True
        )
        return _HFTokenizerAdapter(hf_tok)
    except Exception:
        return DeterministicTokenizer()


def _find_exact_char_regions(text: str) -> list[tuple[int, int]]:
    """Find all character intervals `[start, end)` that MUST be tagged `.exact`.

    Covers:
    1. Every `<tool_call> ... </tool_call>` block (inclusive of both delimiters).
    2. Any unclosed `<tool_call>` through `len(text)` (prevents truncation bypass).
    3. Any stray `</tool_call>` without a preceding open tag.
    4. Any partial delimiter prefix/suffix (`<tool_call`, `</tool_call`, `tool_call>`).
    """
    regions: list[tuple[int, int]] = []
    pos = 0
    n = len(text)

    while pos < n:
        open_idx = text.find(OPEN_TAG, pos)
        close_idx = text.find(CLOSE_TAG, pos)

        if open_idx == -1 and close_idx == -1:
            break

        # Stray closing tag appearing before any opening tag
        if close_idx != -1 and (open_idx == -1 or close_idx < open_idx):
            regions.append((close_idx, close_idx + len(CLOSE_TAG)))
            pos = close_idx + len(CLOSE_TAG)
            continue

        # Matched or unclosed `<tool_call>`
        matching_close = text.find(CLOSE_TAG, open_idx + len(OPEN_TAG))
        if matching_close == -1:
            # Unclosed tool call: lock everything from `<tool_call>` to end of output!
            regions.append((open_idx, n))
            break
        else:
            end_pos = matching_close + len(CLOSE_TAG)
            regions.append((open_idx, end_pos))
            pos = end_pos

    # Catch partial delimiter fragments (e.g. `<tool_call` missing `>` or `tool_call>`).
    for match in re.finditer(r"</?tool_call>?|tool_call>", text):
        regions.append((match.start(), match.end()))

    if not regions:
        return []

    # Merge overlapping or adjacent character intervals
    regions.sort()
    merged: list[tuple[int, int]] = [regions[0]]
    for s, e in regions[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _overlaps_any(start: int, end: int, regions: Sequence[tuple[int, int]]) -> bool:
    for r_start, r_end in regions:
        if start < r_end and end > r_start:
            return True
    return False


def tag_tool_call_spans(
    text: str,
    tokens: Sequence[TokenWithOffset],
    *,
    prose_policy: Literal["clippedGap", "exact"] = "clippedGap",
    pad_boundary_tokens: int = 0,
    C: int = DEFAULT_CLIP_C,
    theta: int = DEFAULT_THETA,
    cap: int = DEFAULT_CAP,
) -> list[PolicySpan]:
    """Tag tokenized model output with BPE-boundary-safe `PolicySpan`s.

    Every token overlapping any `<tool_call>...</tool_call>` region (including split or
    straddling BPE boundary tokens) is conservatively tagged `"exact"` (`cap = 0`).
    Optionally, `pad_boundary_tokens > 0` also promotes adjacent tokens on either side
    of an exact region to `"exact"`.

    Returns a valid contiguous partition of `[0, len(tokens))` matching
    `KVProve/Policy.lean`'s `isValidPartition`.
    """
    n = len(tokens)
    if n == 0:
        return []

    exact_regions = _find_exact_char_regions(text)
    is_exact = [False] * n

    for idx, tok in enumerate(tokens):
        if _overlaps_any(tok.char_start, tok.char_end, exact_regions):
            is_exact[idx] = True

    if pad_boundary_tokens > 0 and any(is_exact):
        padded = list(is_exact)
        for idx, flag in enumerate(is_exact):
            if flag:
                lo = max(0, idx - pad_boundary_tokens)
                hi = min(n, idx + pad_boundary_tokens + 1)
                for j in range(lo, hi):
                    padded[j] = True
        is_exact = padded

    # Coalesce contiguous runs into PolicySpan objects
    spans: list[PolicySpan] = []
    run_start = 0
    cur_policy: Literal["clippedGap", "exact"] = (
        "exact" if is_exact[0] else prose_policy
    )

    for idx in range(1, n):
        pol: Literal["clippedGap", "exact"] = (
            "exact" if is_exact[idx] else prose_policy
        )
        if pol != cur_policy:
            spans.append(
                PolicySpan(
                    start=run_start,
                    end=idx,
                    policy=cur_policy,
                    C=C,
                    theta=theta,
                    cap=0 if cur_policy == "exact" else cap,
                )
            )
            run_start = idx
            cur_policy = pol

    spans.append(
        PolicySpan(
            start=run_start,
            end=n,
            policy=cur_policy,
            C=C,
            theta=theta,
            cap=0 if cur_policy == "exact" else cap,
        )
    )

    assert is_valid_partition(spans, n), "Internal error: PolicySpan partition invalid"
    return spans


def extract_tool_calls(text: str) -> list[dict]:
    """Parse all well-formed `<tool_call>{...}</tool_call>` JSON blocks from `text`."""
    calls: list[dict] = []
    pattern = re.compile(re.escape(OPEN_TAG) + r"(.*?)" + re.escape(CLOSE_TAG), re.DOTALL)
    for match in pattern.finditer(text):
        raw_payload = match.group(1).strip()
        parsed = json.loads(raw_payload)
        if not isinstance(parsed, dict) or "tool" not in parsed:
            raise ValueError(f"Malformed <tool_call> payload: {raw_payload!r}")
        calls.append(
            {
                "tool": str(parsed["tool"]),
                "args": parsed.get("args", {}),
                "raw": raw_payload,
                "char_start": match.start(),
                "char_end": match.end(),
            }
        )
    return calls


def project_tokens_to_vocab(token_ids: Sequence[int], vocab_size: int) -> list[int]:
    """Deterministically project arbitrary token IDs into `[0, vocab_size)`."""
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    return [int(tid) % vocab_size for tid in token_ids]
