"""
Execlave Python SDK

Official SDK for integrating AI agents with the Execlave governance platform.
Provides tracing, prompt management, and governance capabilities.
"""

from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("execlave-sdk")
except PackageNotFoundError:  # running from source without install metadata
    __version__ = "0.0.0+local"

from .client import Execlave, ExeclaveClient
from .stream_guard import (
    StreamGuard,
    StreamLeak,
    StreamLeakError,
    guard_stream,
    canary_forms,
    detect_canary_leak,
    longest_verbatim_run,
    with_canary,
)
from .agent import Agent
from .trace import Trace
from .errors import (
    ExeclaveError,
    ExeclaveAuthError,
    EnforcementHaltError,
    is_enforcement_error,
    AgentPausedError,
    PolicyBlockedError,
    ValidatorDeniedError,
    ToolIntegrityError,
    policy_blocked_error_from_violations,
    PolicyDeniedError,
    ApprovalTimeoutError,
    CertificateMismatchError,
    ApprovalVerificationError,
    EnforcementUnavailableError,
    EnforcementCheckFailedError,
    EnforcementAuthError,
    VerdictRejectedError,
    MetadataContractError,
    QuotaExceededError,
    PlanLimitExceededError,
    EnforcementPlanLimitError,
)
from .connectors import run_openai_chat, run_langchain
from .server_identity import server_identity_of

__all__ = [
    "server_identity_of",
    "__version__",
    "Execlave",
    "ExeclaveClient",  # backward compat alias
    "Agent",
    "Trace",
    "StreamGuard",
    "StreamLeak",
    "StreamLeakError",
    "guard_stream",
    "canary_forms",
    "detect_canary_leak",
    "longest_verbatim_run",
    "with_canary",
    "ExeclaveError",
    "ExeclaveAuthError",
    "EnforcementHaltError",
    "is_enforcement_error",
    "AgentPausedError",
    "PolicyBlockedError",
    "ValidatorDeniedError",
    "ToolIntegrityError",
    "policy_blocked_error_from_violations",
    "PolicyDeniedError",
    "ApprovalTimeoutError",
    "CertificateMismatchError",
    "ApprovalVerificationError",
    "EnforcementUnavailableError",
    "EnforcementCheckFailedError",
    "EnforcementAuthError",
    "VerdictRejectedError",
    "MetadataContractError",
    "QuotaExceededError",
    "PlanLimitExceededError",
    "EnforcementPlanLimitError",
    "run_openai_chat",
    "run_langchain",
]
