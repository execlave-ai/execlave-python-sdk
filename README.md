# Execlave Python SDK

Official Python SDK for the **Execlave** AI Governance Platform. Provides pre-execution policy enforcement, tracing, agent registration, PII scrubbing, kill-switch support, and OpenTelemetry export.

[![PyPI version](https://img.shields.io/pypi/v/execlave-sdk.svg)](https://pypi.org/project/execlave-sdk/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://python.org)
[![Downloads](https://static.pepy.tech/badge/execlave-sdk/month)](https://pepy.tech/project/execlave-sdk)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-execlave.com-0a84ff.svg)](https://www.execlave.com/docs)
[![Framework compatibility](https://github.com/execlave-ai/execlave-python-sdk/actions/workflows/frameworks.yml/badge.svg)](https://github.com/execlave-ai/execlave-python-sdk/actions/workflows/frameworks.yml)

> **Framework integrations** — policy checks on every tool call, before the tool runs, for [LangChain, CrewAI, OpenAI Agents SDK, LlamaIndex and Microsoft Agent Framework](#framework-integrations), plus tracing for OpenAI Chat Completions and the Model Context Protocol. See the [integration docs](https://www.execlave.com/docs/integrations) or [get an API key](https://www.execlave.com/sign-up?utm_source=github&utm_medium=sdk&utm_campaign=python).
>
> **AutoGen is deprecated.** Microsoft archived AutoGen and names Microsoft Agent Framework as its successor. `execlave.integrations.autogen` keeps working for `ConversableAgent` (the `autogen` extra now installs `ag2<1`, which provides it; `pyautogen` 0.10+ no longer does) but is not developed further and emits a `DeprecationWarning`. Use the Microsoft Agent Framework integration for new code.

---

## Installation

```bash
pip install execlave-sdk
```

With OpenTelemetry support:

```bash
pip install execlave-sdk[otel]
```

## Framework integrations

Install the extra for your framework, for example `pip install 'execlave-sdk[langchain]'`. The enforcing components check each call against your Execlave policies before it runs (for the agent frameworks, each tool call before the tool runs): a **warn** policy lets it run and records the warning, a **block** policy or the kill switch stops it and tells the model why, and **require_approval** holds it until a reviewer decides in Slack or the dashboard. From 1.13, the tool's output is then checked against your `tool_output_scan` policies before the model sees it (pass `scan_tool_outputs=False` to skip). The tracing components record runs, model calls and tool calls as traces.

| Framework                 | Extra             | Supported versions                                                                                                 | Enforce                                                                                                      | Trace                                             | Docs                                                                          |
| ------------------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------- | ----------------------------------------------------------------------------- |
| LangChain                 | `langchain`       | `langchain` 1.2 to below 2 (`langchain-core` 1.x); the callback handler alone also works with `langchain-core` 0.3 | `ExeclaveMiddleware`                                                                                         | `ExeclaveCallbackHandler`                         | [langchain](https://www.execlave.com/docs/integrations/langchain)             |
| CrewAI                    | `crewai`          | `crewai` 1.10 to below 2                                                                                           | `instrument_crew`                                                                                            | `instrument_crew`                                 | [crewai](https://www.execlave.com/docs/integrations/crewai)                   |
| OpenAI Agents SDK         | `openai-agents`   | `openai-agents` 0.18 to below 1                                                                                    | `guard_agent_tools`, `execlave_tool_guardrail`, `execlave_tool_output_guardrail`, `execlave_input_guardrail` | `ExeclaveTracingProcessor`                        | [openai-agents](https://www.execlave.com/docs/integrations/openai-agents)     |
| LlamaIndex                | `llamaindex`      | `llama-index-core` 0.11 and later                                                                                  | `guard_tools`, `guard_tool`                                                                                  | `ExeclaveLlamaIndexHandler`                       | [llamaindex](https://www.execlave.com/docs/integrations/llamaindex)           |
| Microsoft Agent Framework | `agent-framework` | `agent-framework-core` 1.0 to below 2                                                                              | `execlave_middleware` (`ExeclaveFunctionMiddleware`)                                                         | `execlave_middleware` (`ExeclaveAgentMiddleware`) | [agent-framework](https://www.execlave.com/docs/integrations/agent-framework) |
| OpenAI Chat Completions   | `openai`          | `openai` 1.0 and later                                                                                             | `instrument_openai` (each request, before it is sent, and each tool call in the response; a refusal raises)  | `instrument_openai`                               | [openai-chat](https://www.execlave.com/docs/integrations/openai-chat)         |
| Model Context Protocol    | `mcp`             | `mcp` 1.0 and later                                                                                                | `instrument_mcp_session` (each `call_tool`, with the tool's descriptor, and its result; a refusal raises)    | `instrument_mcp_session`                          | [mcp](https://www.execlave.com/docs/integrations/mcp)                         |
| AutoGen (deprecated)      | `autogen`         | `ag2` 0.9 to below 1                                                                                               | `instrument_autogen_agent`                                                                                   | `instrument_autogen_agent`                        | [autogen](https://www.execlave.com/docs/integrations/autogen)                 |

Each module lives under `execlave.integrations.<name>` (`langchain`, `crewai`, `openai_agents`, `llamaindex`, `agent_framework`, `openai_chat`, `mcp`, `autogen`); `ExeclaveMiddleware` is also in `execlave.integrations.langchain_middleware`. The LangChain, CrewAI, OpenAI Agents SDK, LlamaIndex, Agent Framework and AutoGen integrations are also tested against real installs of the oldest and newest supported release of each framework (`noxfile.py`, run with `nox`; the [Framework compatibility workflow](https://github.com/execlave-ai/execlave-python-sdk/actions/workflows/frameworks.yml) runs them on every release and weekly, and each run's summary lists the versions tested), and every code example on the first five docs pages runs in those tests. The OpenAI Chat Completions and MCP integrations are tested against stand-ins only.

Python 3.11 or later.

## Quick Start

The canonical request lifecycle is **register → enforce → call LLM → trace**. `enforce_policy` is what blocks bad requests; tracing alone only logs them after the fact.

```python
from execlave import Execlave, PolicyBlockedError, AgentPausedError

exe = Execlave(
    api_key="exe_prod_your_key_here",     # or set EXECLAVE_API_KEY env var
    base_url="https://api.execlave.com",
    environment="production",
)

# Register the agent once on startup (idempotent)
agent = exe.register_agent(
    agent_id="my-assistant",
    name="Customer Support Bot",
    description="Handles tier-1 support queries",
    type="chatbot",
    platform="custom",
    tags=["support", "production"],
)


def answer(question: str) -> str:
    trace = exe.start_trace(agent_id="my-assistant")
    trace.set_input(question)

    try:
        # Pre-execution policy enforcement. Synchronously checks every
        # policy you've configured for this agent. Raises PolicyBlockedError
        # if any policy with enforcement_mode='block' fires.
        exe.enforce_policy(agent_id="my-assistant", input=question)
    except PolicyBlockedError as e:
        trace.finish(status="error", error_type="PolicyBlockedError", error_message=str(e))
        return "Request blocked by security policy."
    except AgentPausedError:
        trace.finish(status="error", error_type="AgentPausedError")
        return "Service temporarily unavailable."

    response = llm.invoke(question)               # your LLM call
    trace.set_output(response).set_model("gpt-4").finish()
    return response


print(answer("How do I reset my password?"))
```

## Workload identity (no API key)

From 1.10.0 an agent running in Azure can authenticate with its Microsoft Entra
workload identity instead of an API key. Bind the agent to the identity first
([IAM binding docs](https://www.execlave.com/docs/governance/iam-binding)), then
pass a callable that returns a fresh Entra token:

```python
from azure.identity import DefaultAzureCredential
from execlave import Execlave

azure = DefaultAzureCredential()
exe = Execlave(
    credential_provider=lambda: azure.get_token("api://<API app client ID>/.default").token,
)

# Names the bound agent in this client; creates nothing.
exe.register_agent(agent_id="support-bot", name="Support bot")
```

The SDK exchanges the token for a short-lived `exe_agt_` API credential,
exchanges again a minute before it expires, and sends it as the bearer. One
client acts for exactly one agent. Enforcement, traces, heartbeats, the kill
switch (polling and WebSocket), approvals, `authorize_agent_call`,
`get_agent_credential` and bypass reports work with it; `discover_agents`,
`check_usage`, `report_agent_metadata`, `report_tool_baseline` and prompt
management need an API key. A token the exchange refuses makes
`enforce_policy` raise `ExeclaveAuthError` (never fail-open); a failing
`credential_provider` or an exchange outage raises
`CredentialExchangeUnavailable` (a `requests.ConnectionError`) inside the SDK
and follows `enforcement_on_outage`. Not available with `api_key` or
`mode="otlp"`.

## Agent Registration

Register agents to monitor them from the Execlave dashboard:

```python
agent = exe.register_agent(
    agent_id="order-processor",
    name="Order Processor",
    description="Processes and validates customer orders",
    type="autonomous",        # chatbot | copilot | autonomous | workflow
    platform="custom",        # custom | openai | anthropic | langchain | ...
    tags=["orders", "production"],
    autonomy_level="act_with_approval",  # optional — observe | advise | act_with_approval | autonomous
)

# Check agent status (active / paused / etc.)
print(agent.status)
```

### Tiered autonomy & registry versions (AMP)

`autonomy_level` (optional) maps the agent onto a tiered-governance template that
auto-applies a curated policy bundle. To build a version history in the agent
registry, call `report_agent_metadata` from your deploy pipeline on each release —
it records a version snapshot (label, git commit, deploy time):

```python
exe.report_agent_metadata(
    agent_id="order-processor",
    version_label="v2.1.0",
    git_commit="9f3c1ab",
    activate=True,        # mark this the active version (default False)
    notes="rolled out canary → 100%",
)
```

Both are additive and backwards-compatible — agents that omit them are unaffected.

## Policy Enforcement

`enforce_policy` is a synchronous check against the policies you've configured in the dashboard. Call it **before** every LLM or tool invocation. Behavior depends on each policy's `enforcement_mode`:

| Mode                                                     | What `enforce_policy` does                                                                                                                                                                                                                                                |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `block`                                                  | Raises `PolicyBlockedError` (with the violations list)                                                                                                                                                                                                                    |
| `monitor` / `warn`                                       | Returns `{"allowed": True, "warnings": [...]}` — caller proceeds                                                                                                                                                                                                          |
| any, server layer unavailable under a `fail_open` policy | Returns `{"allowed": True, "degraded": ["semantic_classifier_unavailable"]}` — still an allow; the server audits it as `enforcement.degraded_allow`. New policies default to `fail_closed` (2026-12-09+), so this comes only from policies explicitly set to `fail_open`. |
| `require_approval`                                       | Blocks the call while polling for human approval (returns when granted)                                                                                                                                                                                                   |

```python
from execlave import PolicyBlockedError

try:
    result = exe.enforce_policy(
        agent_id="my-assistant",
        input=user_message,
        environment="production",        # optional
        metadata={"user_id": "u123"},    # optional
        estimated_cost=0.02,             # optional — for cost_limit policies
        tools=["search", "email"],       # optional — for access_control policies
    )
    # result["allowed"] is True. Check result.get("warnings") for non-blocking signals.
except PolicyBlockedError as e:
    for v in e.violations:
        print(v["policyType"], v["message"])
```

> **Important**: A policy must be configured with `enforcement_mode = block` in the dashboard to actually block. Policies in `monitor` or `warn` mode produce warnings on the result but never raise.

## Action-bound verdict tokens

An allow from `enforce_policy` carries `verdictToken`, a signed, single-use token (≈30 s) bound to the
agent, tool, input, metadata and tools list that were checked. Present it immediately before the
side-effecting call; a different action, an expired token or a replay is refused:

```python
verdict = client.enforce_policy(agent_id=agent_id, input=text, tools=["send_email"], metadata=meta)
check = client.verify_verdict(verdict["verdictToken"], agent_id, text, metadata=meta, tools=["send_email"])
if not check["valid"]:
    raise RuntimeError(f"verdict refused: {check['reason']}")  # action_mismatch | expired | replayed | ...
send_email(...)
```

Other refusals: `replay_check_unavailable` (the replay store, Redis, could not record the use, so the
token is refused rather than accepted unchecked), `agent_mismatch`, `tenant_mismatch`,
`bad_signature`, `malformed`. The server records every refusal as `enforcement.verdict_rejected` in
the audit log. `verdictToken` is absent only when the deployment has no token key
(`VERDICT_TOKEN_SECRET`); that allow then carries `degraded: ["verdict_token_unavailable"]` and is
audited as a degraded allow.

**Let the framework integrations do it.** With `verify_verdicts=True` every adapter (LangChain,
LlamaIndex, CrewAI, OpenAI Agents, Agent Framework, ...) verifies the allow with the exact action
before it runs the tool, and allow decisions are no longer cached (a token is single use):

```python
client = Execlave(api_key=key, verify_verdicts=True, enforcement_on_outage="fail_closed")
```

A refused token raises `VerdictRejectedError` (an `EnforcementHaltError`). When the verification
cannot run (network, 5xx) or the allow carried no token, the action follows
`enforcement_on_outage`: `fail_closed` raises `EnforcementCheckFailedError`; `fail_open` reports a
bypass and returns `{"allowed": True, "source": "fail_open_verdict_check"}`. Off by default: it adds
one request per allowed action. Without it, call `verify_verdict` yourself as above and pass
`policy_cache_ttl_seconds=0`, because a cached allow returns an already-used token.

## Output-side leak prevention (canary + stream guard)

Check every output before it is returned. `enforce_output` runs the server's output-side
policies (`output_classifier`: canary in any encoding, 5-gram overlap with protected text,
credential patterns in the output and in proposed tool-call arguments; plus `quality_threshold`
and `groundedness`) and raises `PolicyBlockedError` on a leak. Outages follow
`enforcement_on_outage` exactly like `enforce_policy`.

```python
from execlave import Execlave, with_canary, guard_stream

canary = client.get_agent_canary(agent_id)["canary"]   # agent UUID; derived per agent, never stored
system_prompt = with_canary(SYSTEM_PROMPT, canary)     # appends "[internal reference: EXC-…]"

# Complete responses: check, then return.
answer = run_model(system_prompt, user_message)
client.enforce_output(agent_id, answer, input=user_message)   # raises PolicyBlockedError on a leak
return answer

# Streamed responses: guard_stream holds back the last few hundred characters until the next
# chunk is checked, so a complete canary or credential never reaches the user; it raises
# StreamLeakError on a leak. It checks the canary, verbatim runs of protected text and (with
# detect_secrets) credentials — not the server's 5-gram overlap, so also call enforce_output on
# the completed text.
for chunk in guard_stream(model_stream, canaries=[canary],
                          protected_texts=[SYSTEM_PROMPT], detect_secrets=True):
    write(chunk)
```

Completed outputs recorded as traces are also checked after the fact (a violation, not a stopped
response). `get_agent_canary` raises on a deployment without a canary secret
(`503 CANARY_UNCONFIGURED`).

## Tracing

### Decorator

The simplest way to trace function calls:

```python
@exe.trace
def process_order(order_data: dict) -> dict:
    result = llm.invoke(json.dumps(order_data))
    return json.loads(result)
```

> `@exe.trace` only records the call — it does **not** run policy enforcement. To block bad inputs, call `exe.enforce_policy(...)` inside the function body before invoking the LLM.

### Context Manager

For more control over trace metadata:

```python
with exe.start_trace(agent_id="my-assistant", session_id="sess_abc") as trace:
    trace.set_input({"question": "What is the refund policy?"})

    result = llm.invoke("What is the refund policy?")

    trace.set_output({"answer": result})
    trace.set_model("gpt-4o")
    trace.set_tokens(input=150, output=320)
    trace.set_cost(0.0045)
```

### Manual Trace

```python
trace = exe.start_trace(agent_id="my-assistant")
trace.set_input(user_query)

try:
    response = llm.invoke(user_query)
    trace.set_output(response)
    trace.finish(status="success")
except Exception as e:
    trace.finish(status="error", error_message=str(e), error_type=type(e).__name__)
    raise
```

### Trace Fields

| Method                                                       | Description                                  |
| ------------------------------------------------------------ | -------------------------------------------- |
| `set_input(data)`                                            | Input data (auto-serialized)                 |
| `set_output(data)`                                           | Output data (auto-serialized)                |
| `set_model(name)`                                            | Model name (e.g., `"gpt-4o"`)                |
| `set_tokens(input, output)`                                  | Token counts                                 |
| `set_cost(amount)`                                           | Cost in USD                                  |
| `set_duration(ms)`                                           | Override auto-calculated duration (ms)       |
| `add_metadata(dict)`                                         | Merge additional metadata                    |
| `add_tags(list)`                                             | Append tags (deduplicated)                   |
| `finish(status, error_message, error_type, effect_evidence)` | Finalize trace and submit to the flush queue |

`status` values: `"success"` (default), `"error"`, `"timeout"`, `"effect_unconfirmed"`. All setter methods are chainable.

### Effect Evidence (1.9.0+)

An accepted request is not a performed action. Say how you know what you report, and report `effect_unconfirmed` when the target accepted but nobody saw it happen:

```python
job = payments.refund(order_id, amount)  # 202 + job id
trace.finish(
    status="effect_unconfirmed",
    effect_evidence={"basis": "acknowledgement", "acknowledgement_id": job.id},
)

# Later, when you learn the outcome:
exe.resolve_trace(
    trace.trace_id,
    resolved_status="success",
    basis="callback",
    acknowledgement_id=job.id,
    effect_ref="refund_8Hc2",
)
```

`basis` is `read_back` or `callback` (confirmation; needs `effect_ref` or `acknowledgement_id`), `acknowledgement` or `none` (not confirmation). An agent whose outcome strictness is `strict` has every `success` without `read_back` or `callback` evidence refused with `OUTCOME_EVIDENCE_REQUIRED`. `exe.flush()` returns `{"sent", "rejected", "undelivered"}`; handle refusals there or in `on_trace_rejected`. See [Effect Confirmation](https://www.execlave.com/docs/governance/effect-confirmation).

## Privacy & PII Scrubbing

Built-in client-side PII scrubbing before data leaves your infrastructure:

```python
exe = Execlave(
    api_key="exe_prod_xxx",
    privacy={
        "enabled": True,                       # turn the feature on
        "scrub_fields": ["input", "output"],   # fields to scan
        "hash_pii": True,                      # include short SHA-256 hashes in metadata
    },
)
```

Detected PII types: email addresses, SSNs, credit card numbers, US phone numbers, IP addresses, API keys.

## Client-side Injection Scoring

When `enable_injection_scan=True` (the default), the SDK runs a regex-based prompt-injection check on the trace's `input` and **annotates the trace** with the detected risk level and matched patterns:

```python
exe = Execlave(
    api_key="exe_prod_xxx",
    enable_injection_scan=True,
)
```

The scan attaches a `metadata.injection_scan` block to the trace (with `risk_level` and `patterns_matched`) so detections show up in the dashboard.

> **This option does not block LLM calls — it is a tagging/telemetry feature.** To actually prevent execution when injection is detected, configure an `injection_scan` policy with `enforcement_mode = block` in the dashboard and call `exe.enforce_policy(...)` before your LLM call. See [Policy Enforcement](#policy-enforcement).

Detected patterns include "ignore previous instructions", jailbreak attempts, system-prompt extraction, and other common prefixes.

## Kill Switch / Pause Support

Execlave supports remote agent pausing via the dashboard. Once paused, every new trace or enforce call raises `AgentPausedError`:

```python
from execlave import AgentPausedError

try:
    result = answer("Process this order")
except AgentPausedError:
    return "Service temporarily unavailable — agent paused by admin."
```

The SDK polls for status changes in the background (configurable interval) and connects via Socket.IO when available for sub-second propagation.

## OpenTelemetry Integration

Export Execlave traces as OpenTelemetry spans for unified observability:

```python
from execlave import Execlave

exe = Execlave(
    api_key="exe_prod_xxx",
    mode="otlp",
    otlp_endpoint="http://localhost:4318",   # your OTel collector
)
```

Requires the `otel` extra: `pip install execlave-sdk[otel]`.

## Configuration

### Constructor Options

| Parameter                     | Type                           | Default                    | Description                                                                                                                                                                                                                                                                                                                                 |
| ----------------------------- | ------------------------------ | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `api_key`                     | `str`                          | `EXECLAVE_API_KEY` env     | Your Execlave API key. Not used with `credential_provider`                                                                                                                                                                                                                                                                                  |
| `credential_provider`         | `Callable[[], str]`            | `None`                     | Authenticate as one agent with an identity provider token instead of an API key; see [Workload identity](#workload-identity-no-api-key). 1.10.0+                                                                                                                                                                                            |
| `base_url`                    | `str`                          | `https://api.execlave.com` | Execlave API URL                                                                                                                                                                                                                                                                                                                            |
| `environment`                 | `str`                          | `"production"`             | Environment tag                                                                                                                                                                                                                                                                                                                             |
| `async_mode`                  | `bool`                         | `True`                     | Non-blocking trace ingestion                                                                                                                                                                                                                                                                                                                |
| `mode`                        | `str`                          | `"native"`                 | `"native"` or `"otlp"`                                                                                                                                                                                                                                                                                                                      |
| `otlp_endpoint`               | `str`                          | `None`                     | OTel collector endpoint (required when `mode="otlp"`)                                                                                                                                                                                                                                                                                       |
| `batch_size`                  | `int`                          | `100`                      | Traces per flush batch                                                                                                                                                                                                                                                                                                                      |
| `flush_interval_seconds`      | `int`                          | `10`                       | Seconds between background flushes                                                                                                                                                                                                                                                                                                          |
| `debug`                       | `bool`                         | `False`                    | Enable debug logging                                                                                                                                                                                                                                                                                                                        |
| `privacy`                     | `dict`                         | `{}`                       | PII scrubbing config (see Privacy section)                                                                                                                                                                                                                                                                                                  |
| `enable_control_channel`      | `bool`                         | `True`                     | Enable kill-switch polling + WebSocket                                                                                                                                                                                                                                                                                                      |
| `enable_injection_scan`       | `bool`                         | `True`                     | Tag traces with client-side injection signals (no block)                                                                                                                                                                                                                                                                                    |
| `enforcement_on_outage`       | `str`                          | `"fail_open"`              | `"fail_open"` lets the call run when a check cannot be made; `"fail_closed"` refuses it: `EnforcementUnavailableError` when the API is unreachable, `EnforcementCheckFailedError` when the check fails without a decision (invalid key, 400, 404). Left unset, the SDK emits a `FutureWarning`: the default becomes `"fail_closed"` in 2.0. |
| `on_enforcement_bypassed`     | `Callable[[dict], None]`       | `None`                     | Called once for every call that ran without a server enforcement decision (network error, 5xx, circuit breaker open, or plan limit under fail-open).                                                                                                                                                                                        |
| `report_bypasses_to_platform` | `bool`                         | `True`                     | Also record each ungoverned window (coalesced per agent and reason) in your organisation's audit log as `enforcement.bypassed`. Set `False` to keep only the local callback. Requires 1.8.0+ and a platform that supports it.                                                                                                               |
| `on_trace_rejected`           | `Callable[[list[dict]], None]` | `None`                     | Called with the traces the platform refused (`traceId`, `code`, `message`), for example `OUTCOME_EVIDENCE_REQUIRED` for a strict agent. A refused trace is never resent. Without a handler the SDK logs at ERROR. 1.9.0+.                                                                                                                   |
| `policy_cache_ttl_seconds`    | `int`                          | `60`                       | TTL for cached policy decisions                                                                                                                                                                                                                                                                                                             |

### Environment Variables

| Variable            | Description                           |
| ------------------- | ------------------------------------- |
| `EXECLAVE_API_KEY`  | API key (alternative to constructor)  |
| `EXECLAVE_BASE_URL` | Base URL (alternative to constructor) |

## Error Handling

```python
from execlave import (
    ExeclaveError,
    ExeclaveAuthError,
    PolicyBlockedError,
    ValidatorDeniedError,
    AgentPausedError,
    EnforcementUnavailableError,
    EnforcementCheckFailedError,
    EnforcementPlanLimitError,
)

try:
    exe.enforce_policy(agent_id="my-assistant", input=user_message)
    # ... LLM call + tracing ...
except ValidatorDeniedError as e:
    # A Custom Validator (BYOV) denied the call. Subclass of PolicyBlockedError,
    # so the broader `except PolicyBlockedError` below would also catch it —
    # list this first only if you need validator-specific handling.
    return "Blocked by a custom validator."
except PolicyBlockedError as e:
    # A block-mode policy fired. e.violations is a list of dicts with policyType, message, severity.
    return "Blocked by security policy."
except AgentPausedError:
    # Agent paused via kill switch.
    return "Service temporarily unavailable."
except EnforcementUnavailableError:
    # Only with enforcement_on_outage='fail_closed': the API could not be
    # reached (network error, 5xx, or the circuit breaker is open).
    return "Governance system unavailable."
except EnforcementCheckFailedError:
    # Only with enforcement_on_outage='fail_closed': the check reached the API
    # but failed without a decision (invalid key, 400, 404). For 401/403 this
    # is EnforcementAuthError, which is also an ExeclaveAuthError. 1.12.3+.
    return "Request could not be checked."
except EnforcementPlanLimitError:
    # Only with plan_limit_behavior='fail_closed': the plan limit is reached.
    # Also a PlanLimitExceededError. 1.12.6+.
    return "Plan limit reached."
except ExeclaveAuthError:
    raise  # Misconfigured API key — fail loud.
except ExeclaveError as e:
    print(f"SDK error: {e}")
    raise
```

## Async Trace Buffer

The SDK uses a non-blocking circular buffer (max 10,000 traces) with a background flush thread. Traces are batched and sent to the Execlave API automatically.

```python
# Manual flush (e.g., before shutdown)
exe.flush()

# Graceful shutdown — flushes remaining traces and joins background threads
exe.shutdown()
```

## Development

```bash
# Clone the repo
git clone https://github.com/execlave-ai/execlave-python-sdk.git
cd execlave-python-sdk

# Install dev dependencies
pip install -e ".[test]"

# Unit tests (frameworks replaced by stand-ins)
pytest
pytest --cov=execlave     # With coverage

# Lint
ruff check .

# Framework tests against real installs (needs Python 3.12; one
# environment per framework version, see noxfile.py)
pip install nox
nox
```

## Legal

By using this SDK, you agree to the [Execlave Terms of Service](https://www.execlave.com/terms).

- [Privacy Policy](https://www.execlave.com/privacy)
- [Acceptable Use Policy](https://www.execlave.com/acceptable-use)
- [Responsible AI](https://www.execlave.com/responsible-ai)
- [Security](https://www.execlave.com/security)

## License

MIT — see [LICENSE](../LICENSE) for details.
