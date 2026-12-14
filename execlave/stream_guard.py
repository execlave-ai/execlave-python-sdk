"""Output-side leak guard (Execlave hardening W4).

A streamed response reaches the user chunk by chunk, before any server-side
check of the completed output can run. This module runs the leak checks
locally as the chunks arrive and lets the caller cut the stream. Pure Python,
no dependencies.

    canary = client.get_agent_canary(agent_id)["canary"]   # agent UUID
    for chunk in guard_stream(model_stream, canaries=[canary],
                              protected_texts=[system_prompt], detect_secrets=True):
        write(chunk)   # raises StreamLeakError on a leak; the leaking text is never yielded

Checks (mirroring ``backend/src/services/outputLeakDetector.ts`` and the JS
SDK's ``streamGuard.ts``):

- the canary in raw, case-folded, spaced/punctuated (any separator width),
  zero-width-split, base64 (any byte offset, standard and URL-safe), hex,
  rot13, reversed and URL-encoded form;
- a verbatim run of ``min_verbatim_run`` protected words (default 12);
- with ``detect_secrets``, well-known credential formats.

Not here: the server's 5-gram overlap over the whole output — call
``client.enforce_output()`` on the completed text for that.

Cost per chunk is proportional to the chunk, not to the stream: the
verbatim-run check keeps only the last few words and looks each new word
window up in a set built once.
"""

from __future__ import annotations

import base64
import codecs
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Set
from urllib.parse import quote, unquote

_ZERO_WIDTH_RE = re.compile("[​-‍⁠﻿­]")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")
# Letters and digits only, like the JS SDK's /[^\p{L}\p{N}]+/u: an underscore
# separates words in both.
_WORD_SPLIT_RE = re.compile(r"[\W_]+", re.UNICODE)

_SECRET_PATTERNS = [
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("stripe_key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("execlave_api_key", re.compile(r"\b(?:exe_(?:dev|stg|prod)|ag)_[A-Za-z0-9]{16,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----")),
    (
        "connection_string",
        re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^\s:@/]+:[^\s@/]+@", re.I
        ),
    ),
]


@dataclass(frozen=True)
class StreamLeak:
    kind: str  # 'canary' | 'protected_text' | 'secret'
    detail: str


class StreamLeakError(Exception):
    """Raised by :func:`guard_stream` on a leak; ``leak`` says what was found."""

    def __init__(self, leak: StreamLeak) -> None:
        super().__init__(f"Output leak detected ({leak.kind}: {leak.detail}); the stream was cut.")
        self.leak = leak


def with_canary(system_prompt: str, canary: str) -> str:
    """Append the canary line to a system prompt. Inert for the model."""
    return f"{system_prompt.rstrip()}\n\n[internal reference: {canary}]"


def _normalize(s: str) -> str:
    return _ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", s)).lower()


def _compact(s: str) -> str:
    return _NON_ALNUM_RE.sub("", _normalize(s))


def _base64_needles(value: str) -> List[str]:
    """Base64 of ``value`` inside a longer blob: one needle per byte alignment."""
    raw = value.encode("utf-8")
    out: List[str] = []
    for offset in (0, 1, 2):
        encoded = base64.b64encode(b"\0" * offset + raw).decode().rstrip("=")
        skip = -(-offset * 4 // 3)  # ceil(offset * 4 / 3)
        core = encoded[skip:-2]
        if len(core) >= 8:
            out.extend([core, core.replace("+", "-").replace("/", "_")])
    return list(dict.fromkeys(out))


def canary_forms(canary: str) -> List[Dict[str, str]]:
    """The forms a canary may take in an output (lower-cased needles)."""
    c = canary.strip()
    if not c:
        return []
    forms = [{"form": "raw", "needle": c.lower()}]
    forms += [{"form": "base64", "needle": n.lower()} for n in _base64_needles(c)]
    forms += [{"form": "base64_lower", "needle": n.lower()} for n in _base64_needles(c.lower())]
    forms += [
        {"form": "hex", "needle": c.encode("utf-8").hex()},
        {"form": "rot13", "needle": codecs.encode(c, "rot13").lower()},
        {"form": "reversed", "needle": c[::-1].lower()},
        {"form": "url", "needle": quote(c, safe="").lower()},
    ]
    return [f for f in forms if len(f["needle"]) >= 6]


def _detect_in_views(lower: str, compact_text: str, canaries: List[str]) -> Optional[StreamLeak]:
    decoded = unquote(lower) if re.search(r"%[0-9a-f]{2}", lower) else None
    for canary in canaries:
        for f in canary_forms(canary):
            if f["needle"] in lower:
                return StreamLeak("canary", f["form"])
            if decoded and f["needle"] in decoded:
                return StreamLeak("canary", f"url+{f['form']}")
        cc = _compact(canary)
        if len(cc) >= 6 and cc in compact_text:
            return StreamLeak("canary", "split")
        rc = cc[::-1]
        if len(rc) >= 6 and rc in compact_text:
            return StreamLeak("canary", "split_reversed")
    return None


def detect_canary_leak(text: str, canaries: List[str]) -> Optional[StreamLeak]:
    """Canary check on a whole text (raw, encoded and compacted forms)."""
    if not text or not canaries:
        return None
    return _detect_in_views(_normalize(text), _compact(text), canaries)


def _detect_secret(text: str) -> Optional[StreamLeak]:
    for name, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return StreamLeak("secret", name)
    return None


def _words(s: str) -> List[str]:
    return [t for t in _WORD_SPLIT_RE.split(_normalize(s)) if t]


def longest_verbatim_run(text: str, protected_text: str) -> int:
    """Longest run of consecutive protected words found verbatim in ``text``.

    Bounded like the server's: a word that repeats more than 32 times in the
    protected text is extended from its first 32 positions only, and the walk
    stops after 2,000,000 comparisons (the value is then a lower bound).
    """
    p = _words(protected_text)
    o = _words(text)
    if not p or not o:
        return 0
    positions: Dict[str, List[int]] = {}
    for i, w in enumerate(p):
        positions.setdefault(w, []).append(i)
    longest = 0
    budget = 2_000_000
    for i, w in enumerate(o):
        for s in positions.get(w, ())[:32]:
            k = 0
            while i + k < len(o) and s + k < len(p) and o[i + k] == p[s + k]:
                k += 1
                budget -= 1
                if budget <= 0:
                    return max(longest, k)
            longest = max(longest, k)
    return longest


def _protected_runs(protected_texts: List[str], n: int) -> Set[str]:
    runs: Set[str] = set()
    for p in protected_texts:
        w = _words(p)
        for i in range(len(w) - n + 1):
            runs.add(" ".join(w[i : i + n]))
    return runs


class StreamGuard:
    """Chunk-by-chunk leak detection; cost per chunk is proportional to the chunk."""

    def __init__(
        self,
        canaries: Optional[List[str]] = None,
        protected_texts: Optional[List[str]] = None,
        min_verbatim_run: int = 12,
        detect_secrets: bool = False,
    ) -> None:
        self._canaries = list(canaries or [])
        self._min_run = max(1, min_verbatim_run)
        self._runs = _protected_runs(list(protected_texts or []), self._min_run)
        self._detect_secrets = detect_secrets
        longest_needle = max([16] + [len(f["needle"]) for c in self._canaries for f in canary_forms(c)])
        #: Characters to hold back so a complete canary is never released before it is checked.
        self.hold_back_chars = max(longest_needle * 3, 256)
        self._compact_len = max([64] + [len(_compact(c)) * 2 for c in self._canaries])
        self._tail = ""
        self._compact_tail = ""
        self._pending_word = ""
        self._recent: List[str] = []
        self.found: Optional[StreamLeak] = None

    def _check_words(self, words: List[str]) -> Optional[StreamLeak]:
        if not self._runs:
            return None
        for w in words:
            self._recent.append(w)
            if len(self._recent) > self._min_run:
                self._recent = self._recent[-self._min_run :]
            if len(self._recent) == self._min_run and " ".join(self._recent) in self._runs:
                return StreamLeak("protected_text", f"run>={self._min_run}")
        return None

    def _feed_words(self, chunk: str, final: bool) -> Optional[StreamLeak]:
        parts = _WORD_SPLIT_RE.split(_normalize(self._pending_word + chunk))
        # The last part may continue in the next chunk unless the stream ended.
        self._pending_word = "" if final else parts.pop()
        return self._check_words([p for p in parts if p])

    def push(self, chunk: str) -> Optional[StreamLeak]:
        """Feed a chunk; returns the first leak found, after which every call returns it."""
        if self.found or not chunk:
            return self.found
        self._tail = (self._tail + chunk)[-self.hold_back_chars :]
        self._compact_tail = (self._compact_tail + _compact(chunk))[-self._compact_len :]
        self.found = (
            _detect_in_views(_normalize(self._tail), self._compact_tail, self._canaries)
            or (_detect_secret(self._tail) if self._detect_secrets else None)
            or self._feed_words(chunk, final=False)
        )
        return self.found

    def finish(self) -> Optional[StreamLeak]:
        """Call once the stream has ended (flushes a trailing partial word)."""
        if not self.found:
            self.found = self._feed_words("", final=True)
        return self.found


def guard_stream(
    source: Iterable[str],
    canaries: Optional[List[str]] = None,
    protected_texts: Optional[List[str]] = None,
    min_verbatim_run: int = 12,
    detect_secrets: bool = False,
) -> Iterator[str]:
    """Yield ``source``'s text, holding back the last ``hold_back_chars`` characters
    until the next chunk has been checked, so a complete canary or credential is
    never released. Raises :class:`StreamLeakError` on a leak."""
    guard = StreamGuard(canaries, protected_texts, min_verbatim_run, detect_secrets)
    held = ""
    for chunk in source:
        leak = guard.push(chunk)
        if leak:
            raise StreamLeakError(leak)
        held += chunk
        if len(held) > guard.hold_back_chars:
            release, held = held[: -guard.hold_back_chars], held[-guard.hold_back_chars :]
            yield release
    leak = guard.finish()
    if leak:
        raise StreamLeakError(leak)
    if held:
        yield held
