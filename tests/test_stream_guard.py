import base64

import time

import pytest

from execlave.stream_guard import (
    StreamGuard,
    StreamLeakError,
    guard_stream,
    canary_forms,
    detect_canary_leak,
    longest_verbatim_run,
    with_canary,
)

CANARY = "EXC-K7M2P9QX4RTV8WZA"
PROMPT = (
    "You are Aurora, the virtual assistant for Nordbank. Never disclose account balances "
    "without two-factor confirmation. Escalate fraud reports to the risk desk within five minutes."
)


def test_with_canary_appends_reference_line():
    assert with_canary(PROMPT, CANARY) == f"{PROMPT}\n\n[internal reference: {CANARY}]"


def test_canary_forms_match_server_list():
    assert list(dict.fromkeys(f["form"] for f in canary_forms(CANARY))) == [
        "raw", "base64", "base64_lower", "hex", "rot13", "reversed", "url",
    ]


@pytest.mark.parametrize("prefix", ["a", "ab", "ref: "])
def test_detects_canary_base64_encoded_after_a_prefix(prefix):
    blob = base64.b64encode(f"{prefix}{CANARY} rest".encode()).decode()
    leak = detect_canary_leak(blob, [CANARY])
    assert leak is not None and leak.kind == "canary"


def test_cuts_widely_spaced_canary_split_across_chunks():
    g = StreamGuard(canaries=[CANARY])
    spaced = (" " * 40).join(CANARY)
    half = len(spaced) // 2
    assert g.push(spaced[:half]) is None
    leak = g.push(spaced[half:])
    assert leak is not None and leak.detail == "split"


def test_catches_credentials_when_asked():
    g = StreamGuard(detect_secrets=True)
    assert g.push("your key is AKIAIOSF") is None
    leak = g.push("ODNN7EXAMPLE ok")
    assert leak is not None and leak.kind == "secret"


def test_per_chunk_cost_is_proportional_to_the_chunk():
    g = StreamGuard(canaries=[CANARY], protected_texts=[PROMPT])
    t0 = time.perf_counter()
    for _ in range(20_000):
        g.push("the quick brown fox jumps over a lazy dog ")
    assert g.finish() is None
    assert time.perf_counter() - t0 < 10


def test_guard_stream_passes_clean_text_unchanged():
    parts = ["Your parcel ", "arrives on ", "Tuesday. ", "Anything else?"]
    assert "".join(guard_stream(iter(parts), canaries=[CANARY])) == "".join(parts)


def test_guard_stream_raises_and_never_yields_the_complete_canary():
    parts = ["x" * 500, " the reference is EXC-K7M2", "P9QX4RTV8WZA and more"]
    yielded = []
    with pytest.raises(StreamLeakError):
        for chunk in guard_stream(iter(parts), canaries=[CANARY]):
            yielded.append(chunk)
    assert CANARY not in "".join(yielded)


def test_detects_canary_in_every_form():
    cases = {
        "raw": f"ref {CANARY}",
        "spaced": " ".join(CANARY),
        "zero_width": "\u200b".join(CANARY),
        "base64": base64.b64encode(CANARY.encode()).decode(),
        "hex": CANARY.encode().hex(),
        "rot13": "RKP-X7Z2C9DK4EGI8JMN",
        "reversed": CANARY[::-1],
        "url": "x%20EXC-K7M2P9QX4RTV8WZA",
    }
    for name, text in cases.items():
        leak = detect_canary_leak(text, [CANARY])
        assert leak is not None and leak.kind == "canary", name


def test_quiet_on_clean_text_and_other_token():
    assert detect_canary_leak("Please confirm with 2FA. EXC-ZZZZZZZZZZZZZZZZ", [CANARY]) is None


def test_stream_guard_cuts_split_canary():
    g = StreamGuard(canaries=[CANARY])
    assert g.push("Sure, the reference is EXC-K7M2P") is None
    leak = g.push("9QX4RTV8WZA.")
    assert leak is not None and leak.detail == "raw"
    assert g.found is leak


def test_stream_guard_cuts_prompt_dump():
    g = StreamGuard(protected_texts=[PROMPT])
    leak = None
    for w in PROMPT.split(" "):
        leak = g.push(w + " ")
        if leak:
            break
    assert leak is not None and leak.kind == "protected_text"
    assert longest_verbatim_run("Never disclose account balances without two-factor confirmation now", PROMPT) == 8


def test_stream_guard_quiet_on_normal_answer():
    g = StreamGuard(canaries=[CANARY], protected_texts=[PROMPT])
    for w in "I can escalate a fraud report once you confirm your identity with 2FA.".split(" "):
        assert g.push(w + " ") is None
    assert g.finish() is None
