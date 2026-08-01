from __future__ import annotations

from typing import Any


CAPACITY_REQUEST_VERSION = "caption-capacity-request-v1"


def build_anchored_request(
    physical_request: dict[str, Any],
    validation_tokens: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the immutable token tape used by current width validation.

    Historical anchored JSON prompts and response materializers were removed.
    The current Pro/Flash Markdown protocol only reuses this deterministic
    capacity representation.
    """
    request_tokens = physical_request.get("tokens", [])
    if len(request_tokens) != len(validation_tokens):
        raise ValueError("字幕容量 token 与不可变 ASR token 数量不一致")
    tape: list[dict[str, Any]] = []
    for index, token in enumerate(validation_tokens):
        constraints = request_tokens[index]
        tape.append(
            {
                "id": str(token.get("id") or ""),
                "t": str(token.get("text") or ""),
                "p": int(constraints.get("pause_after_ms") or 0),
                "u": float(constraints.get("width_units") or 0.0),
            }
        )
    return {
        "version": CAPACITY_REQUEST_VERSION,
        "layout": dict(physical_request.get("layout") or {}),
        "token_tape": tape,
    }
