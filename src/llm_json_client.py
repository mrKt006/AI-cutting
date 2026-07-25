from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable


SEMANTIC_PAUSE_MARKER_MS = 250


class SemanticStageError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        attempt_count: int,
        usage: dict[str, int],
        raw_response: str = "",
        fatal: bool = False,
    ) -> None:
        super().__init__(message)
        self.attempt_count = attempt_count
        self.usage = usage
        self.raw_response = raw_response
        self.fatal = fatal


def empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def add_usage(
    left: dict[str, int], right: dict[str, Any]
) -> dict[str, int]:
    return {
        key: int(left.get(key, 0)) + int(right.get(key, 0) or 0)
        for key in empty_usage()
    }


def call_json_with_retry(
    base_url: str,
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    timeout: float,
    reasoning_effort: str,
    validator: Callable[[dict[str, Any]], Any] | None = None,
    max_attempts: int = 2,
    retry_feedback_chars: int = 600,
) -> tuple[dict[str, Any], dict[str, Any]]:
    max_attempts = max(1, min(int(max_attempts), 4))
    retry_feedback_chars = max(200, min(int(retry_feedback_chars), 4000))
    errors: list[str] = []
    total_usage = empty_usage()
    last_raw_response = ""
    for attempt in range(1, max_attempts + 1):
        try:
            parsed, trace = _call_json(
                base_url,
                api_key=api_key,
                model=model,
                system_prompt=(
                    system_prompt
                    if attempt == 1
                    else system_prompt
                    + "\n上次响应未通过结构校验："
                    + errors[-1][:retry_feedback_chars]
                    + "。修正列出的所有问题，重新返回完整 JSON。"
                ),
                user_payload=user_payload,
                timeout=timeout,
                reasoning_effort=reasoning_effort,
            )
            total_usage = add_usage(total_usage, trace.get("usage") or {})
            last_raw_response = str(trace.get("raw_response") or "")
            if validator is not None:
                validator(parsed)
            trace["attempt_count"] = attempt
            trace["retry_errors"] = errors
            trace["usage"] = total_usage
            return parsed, trace
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            json.JSONDecodeError,
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.RemoteDisconnected,
        ) as exc:
            if isinstance(exc, urllib.error.HTTPError) and int(exc.code) in {
                400,
                401,
                402,
                403,
                404,
            }:
                try:
                    detail = exc.read().decode(
                        "utf-8", errors="replace"
                    )[:800]
                except (AttributeError, OSError, ValueError):
                    detail = ""
                label = {
                    400: "请求参数被拒绝",
                    401: "API 密钥无效或未授权",
                    402: "账户余额或调用额度不足",
                    403: "当前账号无模型权限",
                    404: "模型或接口地址不存在",
                }.get(int(exc.code), "请求被拒绝")
                raise SemanticStageError(
                    f"DeepSeek API 外部依赖错误：HTTP {exc.code}，{label}"
                    + (f"；服务端详情={detail}" if detail else "")
                    + "；请修复配置或额度后重试",
                    attempt_count=attempt,
                    usage=total_usage,
                    raw_response=last_raw_response,
                    fatal=True,
                ) from exc
            errors.append(
                f"{exc.__class__.__name__}: {str(exc)[:retry_feedback_chars]}"
            )
            if attempt < max_attempts and isinstance(
                exc,
                (
                    urllib.error.URLError,
                    TimeoutError,
                    ConnectionError,
                    http.client.RemoteDisconnected,
                ),
            ):
                time.sleep(0.5)
    raise SemanticStageError(
        f"DeepSeek {max_attempts} 次响应都未通过结构校验："
        + "；".join(errors),
        attempt_count=max_attempts,
        usage=total_usage,
        raw_response=last_raw_response,
    )


def _call_json(
    base_url: str,
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    timeout: float,
    reasoning_effort: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not base_url or not api_key or not model:
        raise ValueError("DeepSeek 配置不完整")
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 8192,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    user_payload,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            },
        ],
    }
    if "v4" in model.casefold():
        if reasoning_effort != "disabled":
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = reasoning_effort
        else:
            payload["thinking"] = {"type": "disabled"}
            payload["temperature"] = 0
    else:
        payload["temperature"] = 0
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    started = time.perf_counter()
    with urllib.request.urlopen(
        request, timeout=max(float(timeout), 30.0)
    ) as response:
        body = json.loads(response.read().decode("utf-8"))
    raw = str(body["choices"][0].get("message", {}).get("content") or "")
    parsed = _parse_json(raw)
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    return parsed, {
        "model": model,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        },
        "raw_response": raw,
    }


def _parse_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("DeepSeek 必须返回 JSON 对象")
    return value
