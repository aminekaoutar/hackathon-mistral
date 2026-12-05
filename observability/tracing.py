"""Langfuse setup shared by the whole repo.

Importing this module loads .env, then creates the Langfuse client once, with:
  - environment: LANGFUSE_TRACING_ENVIRONMENT, "development" when unset, so test runs
    stay out of the production views;
  - release: LANGFUSE_RELEASE, else the current git commit, so runs can be compared
    commit by commit;
  - masking: the values of secret-looking variables (API keys, passwords, tokens) are
    replaced with [REDACTED] in everything sent to Langfuse.

Without Langfuse keys tracing is off: the app runs normally, without traces.
LANGFUSE_TRACING_ENABLED=false also turns it off.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

from langfuse import Langfuse
from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult, OtelSpanPatch

REPO_DIR = Path(__file__).resolve().parent.parent

SECRET_NAME_HINTS = ("KEY", "SECRET", "PASSWORD", "TOKEN")
MIN_SECRET_LENGTH = 8  # shorter values are too likely to match ordinary text
REDACTED = "[REDACTED]"


def load_env_file(path: Path = REPO_DIR / ".env") -> None:
    """Read the KEY=VALUE lines of .env into os.environ. Variables already set in the shell win.

    Same rules as data_pipeline/ch.py, so every script reads .env the same way.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def git_release() -> Optional[str]:
    """Short hash of the current commit, or None outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_DIR, capture_output=True, text=True, timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def secret_values() -> list[str]:
    """Values of the environment variables whose name looks like a secret, longest first.

    Each value is listed twice: as is, and escaped the way it appears inside JSON-encoded
    attributes (Langfuse SDK v5 JSON-encodes metadata values).
    """
    values = set()
    for name, value in os.environ.items():
        if any(hint in name.upper() for hint in SECRET_NAME_HINTS) and len(value) >= MIN_SECRET_LENGTH:
            values.add(value)
            values.add(json.dumps(value)[1:-1])
    return sorted(values, key=len, reverse=True)


def make_secret_masker(secrets: list[str]):
    """A mask_otel_spans hook that replaces every secret value in exported span attributes."""

    def redact(value: Any) -> Any:
        if isinstance(value, str):
            for secret in secrets:
                if secret in value:
                    value = value.replace(secret, REDACTED)
            return value
        if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
            return type(value)(redact(v) for v in value)
        return value

    def mask_otel_spans(*, params: MaskOtelSpansParams) -> Optional[MaskOtelSpansResult]:
        patches = {}
        for identifier, span in params.spans.items():
            changed = {}
            for key, value in span.attributes.items():
                masked = redact(value)
                if masked != value:
                    changed[key] = masked
            if changed:
                patches[identifier] = OtelSpanPatch(set_attributes=changed)
        return MaskOtelSpansResult(span_patches=patches) if patches else None

    return mask_otel_spans


load_env_file()  # before the client is created: it reads its keys from the environment

HAS_KEYS = bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))
TRACING_ON = HAS_KEYS and os.environ.get("LANGFUSE_TRACING_ENABLED", "true").lower() != "false"

# The Langfuse client is a process-wide singleton: get_client() and @observe reuse this one,
# as long as this module is imported before anything else creates a client.
langfuse = Langfuse(
    # Without keys: a disabled client with placeholder keys, as the SDK builds one itself.
    # Nothing is sent, and @observe reuses it silently instead of warning on every call.
    **({} if HAS_KEYS else {"public_key": "tracing-off", "secret_key": "tracing-off"}),
    tracing_enabled=TRACING_ON,
    environment=os.environ.get("LANGFUSE_TRACING_ENVIRONMENT") or "development",
    release=os.environ.get("LANGFUSE_RELEASE") or git_release(),
    mask_otel_spans=make_secret_masker(secret_values()),
)
