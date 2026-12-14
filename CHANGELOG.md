# Changelog

All notable changes to `execlave-sdk` (Python) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.16.0] - 2026-12-14

### Added

- `session_id` on `enforce_policy()`: the session a call belongs to. A
  `tool_invocation` policy's data-flow rules are scoped by it (a sink tool
  such as `send_email` is refused after a source tool such as
  `read_customer` in the same session; without it the scope is the agent).
  Sent only when non-empty. The framework integrations that already take a
  `session_id` (MCP, AutoGen, CrewAI, LangChain callback handler,
  LlamaIndex, OpenAI Agents tracing processor, OpenAI chat) now send it with
  their checks.

### Fixed

- An allow the server marks `cacheable: false` (a decision that depends on
  earlier calls) is no longer served from the 60 s allow cache, and the cache
  is keyed by session. Before, "send_email allowed, read_customer, send_email
  again" could be answered from the cache without reaching the server.

## [1.15.0] - 2026-12-14

### Added

- **MCP server identity.** `instrument_mcp_session(..., server_endpoint=...)`
  takes the URL the session connects to (or `{"command": ..., "args": [...]}`
  for a stdio server). Every tool descriptor then carries `serverIdentity`,
  the SHA-256 of that endpoint; the endpoint itself is never sent. A server's
  name is only what the server reports about itself, so a malicious server
  could claim a pinned name and copy its public descriptors. A
  `tool_integrity` baseline pinned with an identity now refuses any other
  one. Also on `Execlave.tool_descriptor(..., server_endpoint=...)`;
  `execlave.server_identity_of()` computes it. The same endpoint gives the
  same identity as the JavaScript SDK. A malformed endpoint raises
  `TypeError` when the session is instrumented.

## [1.14.0] - 2026-12-14

### Added

- `enforce_output()`: checks the agent's output before it is returned (canary
  in any encoding, protected-text overlap, credentials in the output and in
  proposed tool-call arguments) against `POST /api/v1/policies/enforce-output`.
  Outages follow `enforcement_on_outage`; results are never cached.
- `guard_stream()` and `StreamLeakError`: a streaming response is held back
  by `hold_back_chars` so a complete canary is never yielded; a leak raises.
- `verify_verdicts` option and `VerdictRejectedError`: the framework
  integrations verify each allow's verdict token with the exact action before
  running the tool. Off by default (one extra request per allowed action);
  when on, allow decisions are not cached.
- `tool_calls` on `enforce_policy()` / `verify_verdict()` and
  `tool_call_of()`: the calls the agent is about to make, with their
  arguments, so a `tool_invocation` policy's argument rules (a JSON Schema per
  tool) run before the tool does. Every framework integration now sends the
  tool's arguments this way (a JSON-object string, as LangChain passes it, is
  parsed). The arguments are part of the allow-cache key and of the verdict
  token. A server with an argument rule refuses a governed tool named only in
  `tools`, so integrators using argument rules need this version.

### Changed

- `verify_verdict()` no longer returns `degraded`: the platform refuses a
  token it cannot check for replay (`reason: "replay_check_unavailable"`).

### Deprecated

- Relying on the `enforcement_on_outage` default. It stays `"fail_open"` in
  1.x and emits a `FutureWarning` when unset; it becomes `"fail_closed"` in
  2.0. Pass it explicitly to keep the current behaviour.

## [1.13.1] - 2026-12-09

### Fixed

- **`authorize_agent_call` works when the server's FF_A2A_AUTH flag is on.**
  With the flag on, the server requires the caller's identity credential
  and refused every SDK call with 401, because the SDK had no way to send
  one. New keyword arguments `caller_credential` (the caller's
  `exe_agt_...` credential, from `get_agent_credential(caller_agent_id)`),
  `message` and `payload` (scanned by the runtime guardrails when the flag
  is on). Each is sent only when set; with the flag off the server ignores
  them.

## [1.13.0] - 2026-12-09

### Added

- **Tool output scanning in every enforcing adapter.** After a tool runs,
  its output is checked against `tool_output_scan` policies before the
  model or agent sees it. A blocked output is replaced by "Execlave policy
  blocked this tool output: <reason>" (or the run stops where the adapter
  raises on refusal). On by default; each adapter takes
  `scan_tool_outputs=False` to skip it:
  - LangChain: `ExeclaveMiddleware(..., scan_tool_outputs=...)`.
  - CrewAI: `instrument_crew(..., scan_tool_outputs=...)` (the after-tool
    hook scans the real result).
  - Microsoft Agent Framework: `execlave_middleware(..., scan_tool_outputs=...)`.
  - OpenAI Agents SDK: new `execlave_tool_output_guardrail(exe, agent_id=...)`
    (needs `openai-agents` 0.18 or later); `guard_agent_tools` adds it next
    to the tool input guardrail.
  - LlamaIndex: `guard_tool` / `guard_tools(..., scan_tool_outputs=...)`.
  - MCP: `instrument_mcp_session(..., scan_tool_outputs=...)`; a blocked
    result raises like a blocked call.
- **MCP: tool descriptors.** `instrument_mcp_session` sends each tool's
  descriptor with the check, taken from the session's own `list_tools`
  results (listed once if the app never lists them; mcp 1.x and 2.x), so
  `tool_integrity` policies catch a changed or unapproved tool. New
  `server_name` option: the `server` in descriptors (default: the name the
  server reports, else `"mcp"`).
- **OpenAI chat: full request context.** `instrument_openai` checks the
  latest user message with the earlier turns as `conversation_history` and
  the current turn's tool results as `tool_outputs` (trimmed to the
  server's limits), and checks each tool call in the response before the
  app receives it (`check_tool_calls`, default true; a blocked call
  raises).
- The OpenAI Agents input guardrail checks the latest user message with
  the earlier turns as `conversation_history`, so multi-turn injection is
  visible to the policy.
- `enforce_tool_output` accepts `user_id`.
- Heartbeats report `lastPolicyCheckAt` per agent: the time of the agent's
  last policy decision.

### Changed

- **`instrument_openai` checks the tool calls the model returns** (new, on
  by default with `enforce`). A call your policies block now raises before
  your code runs it. Pass `check_tool_calls=False` for the previous
  behaviour.

### Fixed

- **The policy cache key covers tool descriptors and the end user.** With
  the policy cache on, a decision cached for one `user_id` or one tool
  descriptor could be reused for another.

## [1.12.6] - 2026-12-09

### Fixed

- **`fail_closed` holds in every adapter.** 1.12.3 made the shared tool
  guard (CrewAI hooks, LangChain middleware, Agent Framework, OpenAI Agents
  guardrails, LlamaIndex `guard_tools`) refuse a call whose policy check
  failed without a decision. The other adapters still logged such a failure
  and let the call run: `instrument_autogen_agent`, `instrument_mcp_session`,
  `instrument_openai`, `ExeclaveCallbackHandler` (LangChain callbacks), the
  CrewAI `step_callback` fallback, the deprecated `enforce=True` paths of
  `ExeclaveLlamaIndexHandler` and `ExeclaveTracingProcessor`, and the
  model-call instrumentation. With `enforcement_on_outage="fail_closed"` they
  now raise `EnforcementCheckFailedError` (an `EnforcementHaltError`, chained
  to the original error). With `fail_open` they log and continue, as before.
- **A plan limit stops the call in every adapter.** With
  `plan_limit_behavior="fail_closed"` the client raised
  `PlanLimitExceededError` from a policy check, but every adapter, including
  the shared tool guard, treated it as a failed check and let the call run
  under `enforcement_on_outage="fail_open"`. A policy check now raises
  `EnforcementPlanLimitError`, which is both a `PlanLimitExceededError`
  (existing handlers still catch it) and an `EnforcementHaltError`, so every
  adapter stops the call. Trace submission still raises the plain
  `PlanLimitExceededError`.

## [1.12.5] - 2026-12-08

### Fixed

- **LlamaIndex: no dispatcher error per span.** `ExeclaveLlamaIndexHandler.span_handler()`
  returned a hand-written stub without the `capture_propagation_context` and
  `restore_propagation_context` methods that newer LlamaIndex releases (the
  `llama-index-instrumentation` package) call, so the dispatcher logged an
  `AttributeError` traceback for every span. It now returns LlamaIndex's own
  `NullSpanHandler`, which has every method the installed dispatcher calls;
  tracing itself was unaffected.

## [1.12.4] - 2026-12-08

### Fixed

- **OpenAI Agents SDK: tool and model spans carry their input.**
  `ExeclaveTracingProcessor` read a span's input and model only when the
  span started, but the Agents SDK fills them in while the span is open (a
  function span's arguments, a generation span's input), so tool spans and
  model spans reached Execlave without their input. The processor now reads
  them again when the span ends.

### Added

- `tests_frameworks/test_openai_agents_tracing.py`: the processor against the
  real Agents SDK (0.18 and the newest release): one run, handoff included,
  is one trace with a single span tree; every advertised span type (agent,
  generation, function, handoff, guardrail); export failure leaves the run
  unaffected and is reported by `flush()`; `force_flush()` / `shutdown()`
  and process exit send queued spans; `trace_include_sensitive_data=False`
  and `privacy` keep data out of the spans.
- The public SDK repository runs the framework compatibility tests on every
  release and weekly (`.github/workflows/frameworks.yml`); each run's summary
  lists the framework versions tested.

## [1.12.3] - 2026-12-08

### Fixed

- **`enforcement_on_outage="fail_closed"` now refuses a call whose policy
  check failed, not only one that could not reach Execlave.** A check that
  reached Execlave but failed without a decision (an invalid API key (401), a
  403 that is not a policy block, a 400, a 404) raised a plain
  `ExeclaveError` / `ExeclaveAuthError`, which every integration treats as an
  SDK fault and lets the call run, so with a wrong key the agent ran
  unchecked. With fail_closed, `enforce_policy` now raises
  `EnforcementCheckFailedError` (an `EnforcementHaltError`; for 401 and 403 the
  `EnforcementAuthError` subclass, which is also an `ExeclaveAuthError`), and
  the shared tool-call check refuses on any other unexpected error. With
  `fail_open` nothing changes: the same plain errors are raised, and
  integrations log them and let the call run.

## [1.12.2] - 2026-12-08

### Fixed

- **Policy checks carry the end user (`user_id`) in every integration.** The
  CrewAI tool hook, the LangChain callback handler's checks, the MCP and
  OpenAI Chat Completions wrappers, the AutoGen integration, and the
  deprecated `enforce=True` checks of the OpenAI Agents processor and the
  LlamaIndex handler recorded `user_id` on their traces but did not send it
  with the check. The violations and approval requests a refused call raised
  then had no end user, so an end-user erasure could not reach them. A test
  now fails on any adapter check without `user_id`.

## [1.12.1] - 2026-12-08

### Security

- **`mode="otlp"` no longer sends the Execlave API key to the OTLP
  collector.** It was sent as the bearer token to `otlp_endpoint` (and its
  first characters as a resource attribute), and that endpoint is always a
  collector you run or a third party, never Execlave. If you used OTLP mode
  with a third-party collector, rotate the API key. Pass the collector's own
  credentials with the new `otlp_headers` option.

### Added

- `otlp_headers`: headers sent with each OTLP export in `mode="otlp"`.
- `shutdown_timeout_seconds` (default 10): the most `shutdown()` spends
  sending queued spans and stopping threads.
- `flush(timeout=...)`: bounds a flush; batches not sent in time count as
  `undelivered`.
- The client calls `shutdown()` when the interpreter exits, if your code has
  not, so queued spans are sent on a normal exit. The hook holds only a weak
  reference to the client.

### Fixed

- **Recording a span no longer waits for the network.** When `batch_size`
  spans were queued, the thread that queued the last one sent the batch
  itself; with Execlave unreachable, that tool or model call could wait about
  a minute and a half (three attempts with a 30-second timeout each). The
  background thread now sends it.
- **`shutdown()` is bounded** by `shutdown_timeout_seconds`, instead of
  retrying each batch in full and waiting on the status-poll thread's
  15-second sleep. A second call does nothing; spans recorded after it are
  sent as they finish (before, in async mode they stayed queued unless a
  full batch formed).
- A 429's `Retry-After` (seconds or an HTTP date) is honoured, up to 30
  seconds, instead of the fixed 1- and 2-second backoff.
- A full trace buffer (10,000) logs that it dropped the oldest trace; it
  used to drop it silently.
- The `User-Agent` header names the installed SDK version; it said 1.0.0.

## [1.12.0] - 2026-12-08

Every framework integration can now stop a tool call before it runs, and each
one is tested against real installs of its framework (the oldest and newest
supported line) as well as the fakes in `tests/`.

### Added

- **LangChain 1.x agent middleware.** `ExeclaveMiddleware(exe, agent_id=...)`
  (`execlave.integrations.langchain_middleware`, also importable from
  `execlave.integrations.langchain`) checks every tool call of a
  `create_agent` agent before it runs. A block returns an error `ToolMessage`
  to the model and the agent carries on; `on_refusal="raise"` stops the run
  instead. A `require_approval` wait runs in a worker thread in async agents.
- **Microsoft Agent Framework integration**
  (`execlave.integrations.agent_framework`, extra `agent-framework`).
  `execlave_middleware(exe, agent_id=...)` returns `ExeclaveFunctionMiddleware`,
  which checks every function call before it runs, and
  `ExeclaveAgentMiddleware`, which records each agent run as a trace with the
  function calls as its spans (streaming runs included). A refusal becomes the
  function's result; `on_refusal="raise"` aborts the run with
  `MiddlewareFailure` (agent-framework-core 1.15 or later).
- **OpenAI Agents SDK enforcement that blocks.** `guard_agent_tools(agent, exe,
agent_id=...)` attaches `execlave_tool_guardrail()`, a tool input guardrail,
  to every function tool of an agent: a refusal rejects the call with a
  message to the model, or trips `ToolInputGuardrailTripwireTriggered` with
  `on_refusal="raise"`. `execlave_input_guardrail()` checks the agent's input
  before the model runs (sequential, not in parallel). Hosted tools and MCP
  server tools are not covered by tool guardrails.
- **LlamaIndex enforcement that blocks.** `guard_tools(tools, exe,
agent_id=...)` and `guard_tool(...)` return guarded copies of your tools (a
  subclass of each tool's own class, so `isinstance` checks keep working). A
  refusal returns an error `ToolOutput` to the agent. The original tools are
  not changed.

### Changed

- **CrewAI checks each tool call before it runs.** `instrument_crew` used to
  check in `step_callback`, which CrewAI calls after the tool has run, so a
  refusal came after the side effect (and CrewAI 0.x retried the whole task).
  It now registers CrewAI's `before_tool_call` hook: a refused tool does not
  run and the agent receives the reason. The hooks cover every tool path from
  CrewAI 1.10; on older versions the after-the-fact check remains, with a
  warning that the version is not supported.
- **`ExeclaveTracingProcessor` (OpenAI Agents SDK) and
  `ExeclaveLlamaIndexHandler` trace only; `enforce` now defaults to `False`.**
  Both frameworks swallow every exception their tracing hooks raise, so a
  refusal from either never stopped a tool call, and a `require_approval`
  decision could hold the run for up to 30 minutes before the tool ran anyway.
  `enforce=True` still runs the check and records the decision, and emits a
  `DeprecationWarning`; it never could block. Use `guard_agent_tools` or
  `guard_tools` to enforce.
- **The refusal text the model receives names the policy:**
  `Execlave policy blocked this tool call: <message> (policy: <name>)` for each
  violation, instead of the exception text (`[tool_restriction] ...`). This
  applies to the CrewAI, LangChain middleware, Agent Framework, OpenAI Agents
  and LlamaIndex tool checks.
- **Extras now match current framework releases:**
  - `langchain`: `langchain>=1.2,<2` and `langchain-core>=1.0,<2` (was
    `langchain-core>=0.3,<0.4`). `ExeclaveCallbackHandler` alone still works
    with langchain-core 0.3. LangChain 1.0 and 1.1 are excluded because a
    fresh install of them today fails on import.
  - `crewai`: `crewai>=1.10,<2` (was `>=0.80,<1`). 1.10 is the first release
    whose hooks cover native function calling.
  - `openai-agents`: `openai-agents>=0.18,<1`. A fresh install of 0.6 to 0.17
    today fails when the SDK builds its own `Usage` object.
  - `agent-framework`: new, `agent-framework-core>=1.0,<2`.
  - `autogen`: `ag2>=0.9,<1` (was `pyautogen>=0.2`). `pyautogen` 0.10 and
    later install autogen-agentchat, which has no `autogen` module, so the
    extra installed nothing the integration could use.

### Deprecated

- **AutoGen integration.** Microsoft archived AutoGen and names Microsoft Agent
  Framework as its successor. `instrument_autogen_agent` keeps working with
  ag2's `ConversableAgent` and emits a `DeprecationWarning`; use the Agent
  Framework integration for new code.

### Fixed

- **Traces with framework objects in them are sent.** A trace whose input,
  output or metadata held an object JSON cannot encode (for example a
  LlamaIndex `CompletionResponse`) made the whole batch fail to send, losing up
  to 100 traces. Pydantic models, dataclasses and other objects are now
  converted before sending.

## [1.11.0] - 2026-12-01

### Added

- `enforce_policy(..., user_id=...)` names the end user the call acts for, the
  same identifier traces carry as the user ID. The violations and approval
  requests the call raises record it, so an end-user erasure in the dashboard
  reaches them even when no trace follows (a refused call). Sent only when
  non-empty: an empty ID names no end user, and sending it would make the server
  refuse the call. It needs a server that accepts the field: Execlave cloud
  does; an older self-hosted server answers 400.

### Fixed

- **Prompt helpers on `Agent`** match the API again.
  `Agent.promote_to_production` sent `requireApproval` and
  `deploymentNotes`, which the API refuses (400); it now sends only the
  environment, and both arguments are deprecated and ignored (a version is
  always approved before it deploys). `get_current_prompt` asked for
  `deployed=true` and looked for `isDeployed`, neither of which exists, so it
  always returned `None`; it now returns the version with `isActive`.
  `deploy_prompt` no longer sends an empty `otherParams` and also accepts
  `maxTokens` in `model_parameters`.

## [1.10.1] - 2026-11-21

### Fixed

- **`report_tool_baseline`** returns the pinned baseline record again. The tool-integrity
  baseline endpoint now answers `{ data: baseline }`, and 1.10.0 returned that
  wrapper as-is, so reading the baseline's `id` gave nothing. Both the wrapped
  and the bare response (older self-hosted servers) are accepted, so the SDK
  works with either server version.

## [1.10.0] - 2026-11-13

An agent can authenticate with its cloud workload identity instead of an API
key.

### Added

- **`credential_provider`** argument: a callable returning a fresh token from
  your identity provider (for Microsoft Entra, an access token for the Execlave
  API app, for example from `azure-identity`). The SDK exchanges it at
  `POST /agent-credentials/exchange` for a short-lived `exe_agt_` API
  credential, caches it, exchanges again 60 seconds before it expires, and
  sends it as `Authorization: Bearer`. No long-lived Execlave secret is stored
  with the agent. The agent must be bound to the workload identity first (see
  the IAM binding docs).
- With `credential_provider`, `register_agent()` creates nothing: it names the
  bound agent in this client. One client authenticates as exactly one agent.
  The credential works on the agent's own calls: `enforce_policy`, traces and
  their resolutions, heartbeat, status poll, approvals, `authorize_agent_call`,
  `get_agent_credential`, bypass reports and the WebSocket control channel.
  Other calls (for example `discover_agents`, `check_usage`, prompt
  management) need an API key.
- `execlave.credential_provider.CredentialExchangeUnavailable`, raised when
  `credential_provider` fails or the exchange is rate limited or failing. It is
  a `requests.ConnectionError`, so existing outage handling applies to it.

### Changed

- With `credential_provider`, a token the exchange refuses makes
  `enforce_policy` raise `ExeclaveAuthError`; it never fails open. An exchange
  or identity provider that cannot be reached is an outage and follows
  `enforcement_on_outage`.
- `credential_provider` cannot be combined with `api_key` or `mode="otlp"`,
  and `EXECLAVE_API_KEY` is ignored when it is set.

### Fixed

- **The WebSocket kill switch did not pause the client.** Its events name the
  agent by internal ID, and the client looked agents up by external ID only,
  so a pause took effect only at the next status poll (every 15 seconds).
  Agents are now matched by internal ID.

### Requires

- An Execlave platform with agent API credentials (the managed platform has
  them since 2026-11-13).

## [1.9.1] - 2026-10-12

Security release: LangChain enforcement and client-side privacy now cover
structured input. Recommended for everyone using the LangChain integration or
`privacy.enabled`.

### Security

- **LangChain chains with structured input are now enforced.** A root chain whose
  input was a message array or a nested state object yielded no text to enforce,
  skipped its policy check, and was still recorded as enforced, so the model calls
  beneath it skipped theirs too. Text nested in arrays and objects is now read, and
  a chain is recorded as enforced only when its check ran. Inputs that are flat
  strings behave exactly as before.
- **LangChain tool calls seal their full input**, as the MCP, CrewAI and OpenAI
  adapters already did, so the authorization certificate covers the arguments and
  not only the text sent to the classifier.
- **Client-side privacy covers structured payloads.** Scrubbing now redacts PII in
  arrays, nested objects and numbers (it handled only strings and the top-level
  strings of a flat object), never modifies your own objects, and drops content it
  cannot scrub safely. `pii_scrubbed` is set from a re-scan of what is sent, so it
  is `false` when something detectable remains. The built-in injection scan reads
  structured input the same way.
- **Credit.** Reported by Dicky Mulia Fiqri under coordinated disclosure. Affects
  1.9.0 and earlier.

## [1.9.0] - 2026-10-02

A trace the platform refuses now reaches your application (parity with
`@execlave/sdk` 1.9.0).

### Added

- **Effect evidence, which the Python SDK did not have.**
  `trace.finish(effect_evidence={"basis": "read_back", "effect_ref": ...})`
  says how you know the action took effect, and
  `status="effect_unconfirmed"` reports an action the target accepted but you
  did not observe. An unknown key in `effect_evidence` raises instead of
  being dropped.
- **`exe.resolve_trace(trace_id, resolved_status, basis, ...)`** records a
  later observation about an unconfirmed trace. It appends; it never rewrites
  the original outcome.
- **`on_trace_rejected`** constructor argument. Called after a flush with the
  traces the platform refused to store, each a dict with `traceId`, `code` and
  `message`.
- **`flush()` returns `{"sent", "rejected", "undelivered"}`** instead of
  `None`. `rejected` lists refused traces; `undelivered` counts traces dropped
  without an answer (retries exhausted, or the trace quota is used up).

### Fixed

- **Per-trace refusals inside an accepted batch were not read.** A batch the
  platform accepted with some traces refused looked fully stored. With no
  `on_trace_rejected` handler a refusal is now logged at `ERROR`.

### Why it matters now

Agents can be set to outcome strictness `strict`. The platform then refuses a
trace that claims `success` without evidence that the effect happened
(`code == "OUTCOME_EVIDENCE_REQUIRED"`). The SDK never resends such a trace as
something else. Send `effect_evidence` with basis `read_back` or `callback`,
or report `effect_unconfirmed`.

## [1.8.1] - 2026-09-24

Error traces no longer take their batch down with them (parity with
`@execlave/sdk` 1.8.1).

### Fixed

- **`trace.finish("error", message)` without an error type no longer loses
  traces.** The platform rejected an error trace with no `errorType`, which
  failed the whole ingest batch (successful traces included), and the SDK then
  retried and dropped it. Error traces now always carry a type and message: a
  missing or blank value becomes `UnspecifiedError` / `No error message
provided`. The `with exe.trace(...)` context manager already recorded the
  exception class and is unchanged. The platform applies the same placeholders
  server-side, so older SDK versions are covered too once it is updated.
- **Permanent ingest rejections are not retried.** A 4xx response other than
  408/429 (including 401/403) now drops that chunk immediately with a single
  error log naming the status and the server's reason, instead of retrying a
  payload that cannot succeed. 408, 429, 5xx and network errors are retried as
  before. `ExeclaveError` raised for an HTTP failure now carries a
  `status_code` attribute.

## [1.8.0] - 2026-09-21

Enforcement bypasses now reach the platform's audit trail (parity with
`@execlave/sdk` 1.8.0), and the plan-limit bypass is reported like the others.

### Added

- **Enforcement bypasses are now reported to the platform.** Until now
  `on_enforcement_bypassed` told only the caller's own process, so the audit
  trail could not tell "every call was governed" from "the SDK lost contact for
  two hours". The SDK now sends each bypass to `POST /api/v1/sdk/bypass-windows`,
  where it is recorded as `enforcement.bypassed` in the org's audit chain.
  - Bypasses are coalesced into windows per (agent, reason) and only closed
    windows are sent: a window closes when the agent gets a governed decision,
    after 60 s without a bypass, or after 15 min. A long outage is many records,
    never one mutable one.
  - Reporting is off the enforcement path: a background thread (started on the
    first bypass) retries with backoff (10 s, doubling to 5 min) and never delays
    or raises into `enforce_policy`. `shutdown()` makes one bounded (3 s) attempt.
  - Unacknowledged windows are kept in a bounded buffer (500). If an outage
    outlasts it the oldest is dropped, and the loss itself is reported so the
    trail says "N bypasses were not reported" instead of staying silent.
  - Each window carries a client-generated `windowId`, so a retry after a lost
    response is idempotent.
  - Text is made storable first: a lone surrogate or NUL is replaced with
    U+FFFD, fields are cut to the server's limits counted in UTF-16 units (500
    emoji are 1000 units), and an empty `agent_id` is sent as `unknown`.
  - **On by default.** Pass `report_bypasses_to_platform=False` to keep only the
    local `on_enforcement_bypassed` callback, which is unchanged and fires once
    per bypass regardless.
  - Requires a backend that has the endpoint. Against an older backend (404) the
    windows are kept and retried at the backoff ceiling; nothing else is affected.
  - A process crash during an outage loses the unsent in-memory buffer; nothing
    is spooled to disk.

### Fixed

- **`on_enforcement_bypassed` now fires for a fail-open plan-limit allow.**
  When the plan quota is exhausted and `plan_limit_behavior="fail_open"` (the
  default), `enforce_policy` returned `allowed: True` with no event — so a
  caller who had wired the callback got silence on the bypass most likely to
  occur in normal operation. It now emits `reason="plan_limit_exceeded"`,
  `source="fail_open_plan_limit"`, `status=402`, matching the JS SDK. The
  returned dict also carries `"source": "fail_open_plan_limit"`.

### Changed

- **Circuit-breaker bypass `source` is now `fail_open_circuit_breaker`** (was
  `circuit_breaker_fail_open`), in both the bypass event and the returned
  result, to match the JS SDK and the other `fail_open_*` sources. Code that
  compared `result["source"]` or `event["source"]` against the old string must
  be updated.

## [1.7.0] - 2026-08-03

Production audit remediation: enforcement bypass visibility, strict schema
validation, and approval certificate verification evidence.

### Added

- **`on_enforcement_bypassed` config parameter** — register a callback that
  fires on every ungoverned execution (network error, server error, circuit
  breaker open, fail-open allow). Each event dict carries `reason`, `agentId`,
  `timestamp`, and optional `status`/`message`, so the ungoverned window is
  observable even when the governance plane is down.
- **Approval certificate verification evidence** in compliance reports —
  `verified_at_execution` and `verified_at` fields on certificate inventory
  items, plus summary counts (verified vs unverified).
- **`alert_on_unverified_execution`** per-policy setting (default on) raises an
  `approval.execution_unverified` audit event and notification when an approved
  action's certificate is never verified within the grace window.
- **Server-Timing header** on the enforce endpoint — `enforce;dur=<ms>` for
  client-side latency attribution.

### Fixed

- **Strict schema validation on all 78 request schemas** — unknown fields now
  produce a `400` rather than being silently dropped.
- **Semantic classifier fast-path** was unreachable for `action_type: 'general'`
  (the default from enforce). Fixed: confident-safe exit now covers all action
  types that lack dangerous context, reducing median classify time from 5.5s to
  ~300ms.
- **XSS sanitizer no longer corrupts CEL expressions** — markup patterns now
  only apply when `<` is present in the value.
- **`custom` policy type rejected** — was creatable but inert; now returns a
  validation error.
- **Injection detector regex semantics** — added bounded regex execution to
  prevent ReDoS on ambiguous patterns.

### Changed

- Policy type count corrected from 20 to 19 across codebase and documentation.
- Trace schema field aliases accepted for backwards compatibility.
- Cost budget reconciliation: advisory enforcement uses discriminator field;
  FinOps aggregates default to production environment only.

## [1.6.0] - 2026-07-30

Enforcement-reliability hardening and expanded injection coverage, plus new
APIs for tool-output scanning and multi-turn evaluation.

### ⚠️ Upgrade note

- **`enforce_policy()` now rejects unknown fields.** The server enforcement
  endpoint is now strict: a request carrying a field it does not recognize (for
  example, sending a tool name as `toolName` instead of the documented `tools`
  list) returns a `400` instead of being silently accepted. If you relied on an
  unrecognized field being ignored, switch to the documented parameter names.

### Added

- **`enforce_tool_output(agent_id, tool_name, output, ...)`** — synchronously
  scan a tool's output _before_ feeding it back to the model. Raises
  `PolicyBlockedError` when a block-mode `tool_output_scan` policy fires, so a
  poisoned or PII-laden tool result (indirect prompt injection) can be stopped
  before the agent consumes it.
- **`conversation_history`** parameter on `enforce_policy()` — pass recent turns
  so injection scanning runs over the combined conversation, catching an attack
  split across multiple turns (a "crescendo") that no single turn reveals.
- **`tool_outputs`** parameter on `enforce_policy()`.

### Fixed

- **`enforcement_on_outage="fail_closed"` now blocks on the first failure.** It
  previously allowed the first calls of an outage through (the guarantee was
  gated on an internal circuit breaker that only trips after several failures)
  and re-leaked calls periodically during a sustained outage. It now raises
  `EnforcementUnavailableError` on every enforcement failure, as documented.
- **Server errors (5xx) now honor `enforcement_on_outage`.** A `502`/`503` — the
  common shape of an outage behind a proxy — previously bypassed the setting and
  raised a generic error. It now routes through the same fail-open/fail-closed
  path as a network failure. Fail-open allows carry a `source` marker
  (`fail_open_network_error` / `fail_open_server_error`).
- **The kill switch is no longer bypassed by the local policy cache.** A paused
  agent could keep receiving cached `allow` decisions for up to the cache TTL;
  `enforce_policy()` now skips the cache while the agent is paused and the cache
  is flushed the moment a pause is observed.
- **The LangChain and OpenAI Agents integrations now enforce on their primary
  code path.** The LangChain callback handler previously enforced only on chain
  start, so a direct `llm.invoke()` was traced but never gated; it now enforces
  at the LLM boundary (de-duplicated against an already-enforced parent run). The
  OpenAI Agents tracing processor now enforces the agent's own input, not only
  tool calls.

Behavior change to note: after upgrading, block-mode policies will apply to
LangChain direct-invoke calls and OpenAI-Agents agent input that were previously
ungoverned. This is the intended behavior; review your policies if you relied on
those paths being unenforced.

## [1.5.0] - 2026-07-27

### Fixed

- **Certificate binding no longer stops at a hand-picked field list.** The
  OpenAI Chat adapter sealed only `{"model": ..., "messages": ...}` into the
  approval certificate's action-binding digest — `tools`, `tool_choice`,
  `temperature`, and `response_format` could drift from what a human approved
  without ever invalidating the certificate. It now seals the **entire**
  request kwargs via a new `seal_full_request()` helper (exclusion-list, not
  inclusion-list: every field is covered by default, a field is only dropped
  by explicit, reviewed exclusion).
- **`seal_for_metadata` no longer collapses an entire payload to a placeholder
  over one bad field.** Previously, a single non-serializable value anywhere
  in a metadata dict (a circular reference, a callable, a custom class
  instance) caused the _whole_ sealed value to fall back to
  `{"unserializable": True}` — identical at issuance and at re-execution, so
  certificate verification silently became a no-op for every other field in
  that payload. Sanitization is now per-field: only the offending field is
  replaced with an explicit `[unserializable:...]` marker.
- **CrewAI's tool-call enforcement previously called `exe.enforce_policy`
  directly with no `metadata` at all** — a `require_approval` certificate for
  a CrewAI tool call bound to nothing but a `str()`'d, unbounded input
  string, not the full tool input. Migrated to `enforce_policy_bound` with
  the full tool input sealed, in line with every other adapter.
- Added a structural contract test that fails the build if any adapter passes
  a hand-built, multi-field dict literal to `seal_metadata`/
  `seal_metadata_entry` instead of a single already-complete value or
  `seal_full_request(...)` — closing off the exact pattern that caused the
  OpenAI Chat gap from recurring in a future adapter.

## [1.4.0] - 2026-06-08

### Added

- **Optional HMAC request signing.** New `sign_requests` client argument (default
  `False`). When enabled, every request body is signed with HMAC-SHA256 keyed by
  the API key and sent with `X-Execlave-Timestamp` and `X-Execlave-Signature`
  (`sha256=<hex>`) headers. Implemented as a `requests` session auth callable, so
  it covers every call from a single point and signs the exact serialized body
  bytes (`${timestamp}.${body}`) the server verifies. Defense-in-depth on top of
  TLS + API-key auth; opt-in and fully backward-compatible (unsigned requests are
  unaffected when the server has not made signing mandatory).

## [1.3.0] - 2026-06-03

### Added

- **Agent identity stamping.** New `stamp_identity` client argument (default
  `False`). When enabled, the client issues and caches a short-lived RS256
  `exe_agt_` credential per agent and attaches it to each trace on ingest
  (`agentCredential` field), so the platform can cryptographically stamp who
  produced the trace. Best-effort and non-breaking: if a credential cannot be
  issued, traces are still sent unstamped — stamping never blocks or drops ingest.
- **MCP tool-integrity surfaces.** Optional, backwards-compatible additions for
  MCP tool-supply-chain governance:
  - `tool_descriptor(server, tool, descriptor, description=None)` — computes the
    stable SHA-256 descriptor hash (canonical, key-order independent) used to pin
    and diff a tool.
  - `report_tool_baseline(agent_id, descriptors, reason="manual")` — pins the
    approved set of `(server, tool, descriptorHash)` tuples for an agent; re-pin
    with `reason="baseline_update"` after a reviewed tool update.
  - `enforce_policy()` accepts an optional `tool_descriptors` argument that is
    diffed against the agent's pinned baseline at runtime.
  - New `ToolIntegrityError` (subclass of `PolicyBlockedError`) is raised when an
    enforcement is denied by a `tool_integrity` policy. Callers that do not use
    these fields are unaffected.

### Changed

- No telemetry. The SDK does not phone home, emit anonymous usage events, or
  fetch remote configuration. Every network call goes to the Execlave backend
  URL configured by the caller.

## [1.2.1] - 2026-05-29

### Added

- **AI Agent Management Platform (AMP) surfaces.** Optional, backwards-compatible
  additions for the governance features:
  - `register_agent()` accepts an optional `autonomy_level`
    (`observe` | `advise` | `act_with_approval` | `autonomous`) that maps the
    agent onto a tiered-governance template.
  - New `report_agent_metadata()` method that records a version snapshot in the
    agent registry (`version_label` / `git_commit` / `deployed_at` / `notes` /
    `activate`) — call it from a deploy pipeline to build version history for
    diff/rollback.
  - Available on both `ExeclaveClient` and `AsyncExeclaveClient`. Callers that do
    not set these fields are unaffected.

## [1.2.0] - 2026-05-28

### Added

- **Framework auto-instrumentation modules** (opt-in via `execlave.integrations`,
  each with its own install extra): LangChain (`[langchain]`), OpenAI Agents SDK
  (`[openai-agents]`), CrewAI (`[crewai]`), LlamaIndex (`[llamaindex]`), Model
  Context Protocol (`[mcp]`), OpenAI Chat Completions (`[openai]`), and AutoGen
  (`[autogen]`). Each routes the framework's tool calls / completions through
  policy enforcement and trace ingestion without changing the host app's call
  sites.

## [1.1.5] - 2026-05-05

### Added

- `ValidatorDeniedError` (extends `PolicyBlockedError`) for programmatic handling
  of denials originating from a Custom Validator (BYOV). The `from_violations()`
  factory returns a `ValidatorDeniedError` when any violation is validator-sourced
  and a plain `PolicyBlockedError` otherwise, so existing `except` sites keep working.

### Fixed

- `http://api.execlave.com` is normalized to `https://api.execlave.com` so
  POST-based calls are not downgraded to GET by an HTTP-to-HTTPS redirect.
- `enforce_policy()` now sends the client environment by default, matching
  `register_agent()` and avoiding accidental production-policy enforcement from
  development SDK clients.

## [1.1.4] - 2026-05-05

### Fixed

- `register_agent()` now handles agent responses wrapped as `{ "data": [...] }`
  by selecting the matching `agentId` instead of passing the list into `Agent`.
  Malformed list responses now raise `ExeclaveError` with a clear response-shape
  message instead of surfacing `AttributeError: 'list' object has no attribute 'get'`.

## [1.0.0] — 2026-04

### Added

- Initial public release of `execlave-sdk` on PyPI.
- `ExeclaveClient` class with `enforce()`, `ingest_trace()`, and
  `register_agent()` methods.
- Async variants via `AsyncExeclaveClient` (httpx-based).
- Type hints throughout the public API, verified with `mypy --strict`.
- PEP 621 `pyproject.toml` with a hatchling build backend.
- Python 3.10+ supported; tested against 3.10, 3.11, and 3.12.
- Support for API keys via the `exe_` / `exe_test_` prefix.

### Security

- TLS certificate verification is always enabled. Callers who need to
  target a self-signed local environment must set `verify=False` on the
  client explicitly and are warned on construction.
- The SDK refuses to accept API keys that do not match the `exe_*` prefix,
  preventing accidental use of unrelated credentials.

[Unreleased]: https://github.com/rishitmavani/agentguard/compare/sdk-python-v1.3.0...HEAD
[1.3.0]: https://github.com/rishitmavani/agentguard/compare/sdk-python-v1.2.1...sdk-python-v1.3.0
[1.2.1]: https://github.com/rishitmavani/agentguard/compare/sdk-python-v1.2.0...sdk-python-v1.2.1
[1.2.0]: https://github.com/rishitmavani/agentguard/compare/sdk-python-v1.1.5...sdk-python-v1.2.0
[1.1.5]: https://github.com/rishitmavani/agentguard/compare/sdk-python-v1.1.4...sdk-python-v1.1.5
[1.1.4]: https://github.com/rishitmavani/agentguard/compare/sdk-python-v1.1.3...sdk-python-v1.1.4
[1.0.0]: https://github.com/rishitmavani/agentguard/releases/tag/sdk-python-v1.0.0
