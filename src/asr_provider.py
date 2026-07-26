from __future__ import annotations

import base64
import json
import time
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ffmpeg_utils import run
from volc_asr import convert_utterances, query_until_done, submit_audio


BIGMODEL_FLASH_URL = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/recognize/flash"
BIGMODEL_STANDARD_SUBMIT_URL = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/submit"
BIGMODEL_STANDARD_QUERY_URL = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/query"
FLASH_RESOURCE_ID = "volc.bigasr.auc_turbo"
STANDARD_RESOURCE_ID = "volc.seedasr.auc"
DEFAULT_RESOURCE_ID = STANDARD_RESOURCE_ID
FLASH_AUDIO_LIMIT = 100 * 1024 * 1024


class ASRProviderError(RuntimeError):
    pass


def transcribe_audio(
    audio_path: Path,
    *,
    appid: str,
    token: str,
    api_key: str = "",
    mode: str = "bigmodel_standard",
    resource_id: str = DEFAULT_RESOURCE_ID,
    boosting_table_id: str = "",
    boosting_table_name: str = "",
    business_terms: list[str] | None = None,
    words_per_line: int = 15,
    max_lines: int = 1,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Transcribe once and return one provider-neutral result.

    The primary provider may fail because an existing account has not enabled
    the big-model resource. That is a capability failure, not a reason to lose
    the user's task, so the legacy provider remains an explicit fallback.
    """
    requested = mode if mode in {"bigmodel_standard", "bigmodel_flash", "legacy_subtitle"} else "bigmodel_standard"
    fallback_reason = ""
    if requested in {"bigmodel_standard", "bigmodel_flash"}:
        try:
            recognizer = recognize_bigmodel_standard if requested == "bigmodel_standard" else recognize_bigmodel_flash
            response = recognizer(
                audio_path,
                appid=appid,
                token=token,
                api_key=api_key,
                resource_id=resolve_resource_id(requested, resource_id),
                boosting_table_id=boosting_table_id,
                boosting_table_name=boosting_table_name,
                business_terms=business_terms,
                timeout=min(max(float(timeout), 30.0), 600.0),
            )
            normalized = normalize_bigmodel_response(response, provider=requested)
            return {
                "provider": requested,
                "requested_provider": requested,
                "fallback_reason": "",
                "hotword_source": _hotword_source(
                    boosting_table_id,
                    boosting_table_name,
                    business_terms,
                ),
                "hotword_count": len(_normalized_hotwords(business_terms)),
                "response": normalized,
                "raw_response": response,
                "items": convert_utterances(normalized),
            }
        except Exception as exc:
            fallback_reason = _safe_provider_error(exc)

    if not appid or not token:
        raise ASRProviderError(
            f"豆包标准版识别失败，且没有配置可用于旧接口回退的 APP ID / Access Token：{fallback_reason}"
        )

    task_id = submit_audio(
        audio_path=audio_path,
        appid=appid,
        token=token,
        words_per_line=words_per_line,
        max_lines=max_lines,
    )
    response = query_until_done(
        appid=appid,
        token=token,
        task_id=task_id,
        blocking=1,
        poll_interval=2.0,
        timeout=timeout,
    )
    return {
        "provider": "legacy_subtitle",
        "requested_provider": requested,
        "fallback_reason": fallback_reason,
        "response": response,
        "raw_response": response,
        "items": convert_utterances(response),
    }


def recognize_bigmodel_flash(
    audio_path: Path,
    *,
    appid: str,
    token: str,
    api_key: str = "",
    resource_id: str = FLASH_RESOURCE_ID,
    boosting_table_id: str = "",
    boosting_table_name: str = "",
    business_terms: list[str] | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    size = audio_path.stat().st_size
    if size > FLASH_AUDIO_LIMIT:
        raise ASRProviderError(f"极速识别音频超过 100MB：{size} bytes")
    request_id = str(uuid.uuid4())
    request_options: dict[str, Any] = {
        "model_name": "bigmodel",
        "enable_itn": True,
        "enable_punc": False,
        "enable_ddc": False,
    }
    if boosting_table_id.strip():
        request_options["boosting_table_id"] = boosting_table_id.strip()
    elif boosting_table_name.strip():
        request_options["boosting_table_name"] = boosting_table_name.strip()
    else:
        _apply_inline_hotwords(request_options, business_terms)
    payload = {
        "user": {"uid": appid or "ai-cutting"},
        "audio": {"data": base64.b64encode(audio_path.read_bytes()).decode("ascii")},
        "request": request_options,
    }
    headers = {
        "Content-Type": "application/json",
        "X-Api-Resource-Id": resource_id,
        "X-Api-Request-Id": request_id,
        "X-Api-Sequence": "-1",
    }
    _apply_bigmodel_auth(headers, appid=appid, token=token, api_key=api_key)
    request = urllib.request.Request(
        BIGMODEL_FLASH_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers=headers,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            status = str(response.headers.get("X-Api-Status-Code") or "")
            message = str(response.headers.get("X-Api-Message") or "")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise ASRProviderError(f"极速识别 HTTP {exc.code}: {detail}") from exc
    if status and status != "20000000":
        raise ASRProviderError(f"极速识别失败 {status}: {message}")
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ASRProviderError("极速识别返回了无效 JSON") from exc
    if not isinstance(parsed, dict):
        raise ASRProviderError("极速识别返回必须是 JSON 对象")
    return parsed


def recognize_bigmodel_standard(
    audio_path: Path,
    *,
    appid: str,
    token: str,
    api_key: str = "",
    resource_id: str = STANDARD_RESOURCE_ID,
    boosting_table_id: str = "",
    boosting_table_name: str = "",
    business_terms: list[str] | None = None,
    timeout: float = 600.0,
    poll_interval: float = 2.0,
) -> dict[str, Any]:
    """Submit a local file to Seed ASR 2.0 and poll with the same request ID."""
    request_id = str(uuid.uuid4())
    request_options: dict[str, Any] = {
        "model_name": "bigmodel",
        "enable_itn": True,
        "enable_punc": False,
        "enable_ddc": False,
    }
    if boosting_table_id.strip():
        request_options["boosting_table_id"] = boosting_table_id.strip()
    elif boosting_table_name.strip():
        request_options["boosting_table_name"] = boosting_table_name.strip()
    else:
        _apply_inline_hotwords(request_options, business_terms)
    headers = {
        "Content-Type": "application/json",
        "X-Api-Resource-Id": resource_id or STANDARD_RESOURCE_ID,
        "X-Api-Request-Id": request_id,
        "X-Api-Sequence": "-1",
    }
    _apply_bigmodel_auth(headers, appid=appid, token=token, api_key=api_key)
    payload = {
        "user": {"uid": appid or "ai-cutting"},
        "audio": {
            "data": base64.b64encode(audio_path.read_bytes()).decode("ascii"),
            "format": audio_path.suffix.lower().lstrip(".") or "wav",
        },
        "request": request_options,
    }
    _, submit_headers = _bigmodel_json_request(
        BIGMODEL_STANDARD_SUBMIT_URL,
        payload,
        headers,
        timeout=min(max(float(timeout), 30.0), 180.0),
        source="标准版识别提交",
    )
    submit_status = submit_headers.get("x-api-status-code", "")
    if submit_status and submit_status != "20000000":
        raise ASRProviderError(
            f"标准版识别提交失败 {submit_status}: {submit_headers.get('x-api-message', '')}"
        )

    deadline = time.monotonic() + max(float(timeout), 30.0)
    query_headers = dict(headers)
    log_id = submit_headers.get("x-tt-logid", "")
    if log_id:
        query_headers["X-Tt-Logid"] = log_id
    while True:
        response, response_headers = _bigmodel_json_request(
            BIGMODEL_STANDARD_QUERY_URL,
            {},
            query_headers,
            timeout=min(max(deadline - time.monotonic(), 5.0), 120.0),
            source="标准版识别查询",
        )
        status = response_headers.get("x-api-status-code", "")
        if status == "20000000" or (not status and response.get("result")):
            return response
        if status not in {"20000001", "20000002", ""}:
            raise ASRProviderError(
                f"标准版识别失败 {status}: {response_headers.get('x-api-message', '')}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(f"等待豆包标准版识别结果超时（任务 {request_id}）")
        time.sleep(min(max(float(poll_interval), 0.2), 5.0))


def resolve_resource_id(mode: str, resource_id: str = "") -> str:
    """Prevent a saved resource ID from a different mode breaking requests."""
    value = str(resource_id or "").strip()
    if mode == "bigmodel_flash":
        return FLASH_RESOURCE_ID if not value or value == STANDARD_RESOURCE_ID else value
    if mode == "bigmodel_standard":
        return STANDARD_RESOURCE_ID if not value or value == FLASH_RESOURCE_ID else value
    return value


def _apply_bigmodel_auth(headers: dict[str, str], *, appid: str, token: str, api_key: str) -> None:
    if api_key.strip():
        headers["X-Api-Key"] = api_key.strip()
        return
    if not appid.strip() or not token.strip():
        raise ASRProviderError("豆包识别需要 API Key，或旧版 APP ID + Access Token")
    headers["X-Api-App-Key"] = appid.strip()
    headers["X-Api-Access-Key"] = token.strip()


def _normalized_hotwords(terms: list[str] | None) -> list[str]:
    """Return safe inline ASR hotwords accepted by the Doubao context field."""
    result: list[str] = []
    seen: set[str] = set()
    for item in terms or []:
        word = " ".join(str(item or "").strip().split())
        if not word or len(word) >= 10 or word in seen:
            continue
        seen.add(word)
        result.append(word)
        if len(result) >= 5000:
            break
    return result


def _apply_inline_hotwords(
    request_options: dict[str, Any],
    terms: list[str] | None,
) -> None:
    hotwords = _normalized_hotwords(terms)
    if hotwords:
        request_options["context"] = json.dumps(
            {"hotwords": [{"word": word} for word in hotwords]},
            ensure_ascii=False,
            separators=(",", ":"),
        )


def _hotword_source(
    boosting_table_id: str,
    boosting_table_name: str,
    business_terms: list[str] | None,
) -> str:
    if str(boosting_table_id or "").strip():
        return "boosting_table_id"
    if str(boosting_table_name or "").strip():
        return "boosting_table_name"
    return "inline_context" if _normalized_hotwords(business_terms) else "none"


def _bigmodel_json_request(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float,
    source: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers=headers,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            response_headers = {str(key).casefold(): str(value) for key, value in response.headers.items()}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise ASRProviderError(f"{source} HTTP {exc.code}: {detail}") from exc
    try:
        parsed = json.loads(body or "{}")
    except json.JSONDecodeError as exc:
        raise ASRProviderError(f"{source}返回了无效 JSON") from exc
    if not isinstance(parsed, dict):
        raise ASRProviderError(f"{source}返回必须是 JSON 对象")
    return parsed, response_headers


def recheck_audio_span(
    source_audio: Path,
    output_audio: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    expected_text: str,
    appid: str,
    token: str,
    api_key: str = "",
    mode: str = "bigmodel_standard",
    resource_id: str = DEFAULT_RESOURCE_ID,
    boosting_table_id: str = "",
    boosting_table_name: str = "",
    business_terms: list[str] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    start = max(0.0, float(start_seconds) - 1.2)
    duration = max(0.4, float(end_seconds) - start + 1.2)
    output_audio.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", str(source_audio),
            "-t", f"{duration:.3f}", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(output_audio),
        ]
    )
    try:
        requested = mode if mode in {"bigmodel_standard", "bigmodel_flash"} else "bigmodel_standard"
        recognizer = recognize_bigmodel_standard if requested == "bigmodel_standard" else recognize_bigmodel_flash
        raw = recognizer(
            output_audio,
            appid=appid,
            token=token,
            api_key=api_key,
            resource_id=resolve_resource_id(requested, resource_id),
            boosting_table_id=boosting_table_id,
            boosting_table_name=boosting_table_name,
            business_terms=business_terms,
            timeout=timeout,
        )
        normalized = normalize_bigmodel_response(raw, provider=requested)
        recognized = str(normalized.get("text") or "") or "".join(
            str(item.get("text") or "") for item in normalized.get("utterances") or []
        )
        expected_key = _text_key(expected_text)
        recognized_key = _text_key(recognized)
        return {
            "status": "ok",
            "recognized_text": recognized,
            "supports_replacement": bool(expected_key and expected_key in recognized_key),
            "provider": f"{requested}_local_recheck",
            "start": round(start, 3),
            "end": round(start + duration, 3),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "reason": _safe_provider_error(exc),
            "supports_replacement": False,
            "provider": f"{requested}_local_recheck",
        }


def normalize_bigmodel_response(response: dict[str, Any], *, provider: str = "bigmodel_flash") -> dict[str, Any]:
    result = response.get("result") if isinstance(response.get("result"), dict) else response
    utterances = result.get("utterances") if isinstance(result, dict) else None
    if not isinstance(utterances, list):
        raise ASRProviderError("极速识别没有返回 utterances")
    normalized: list[dict[str, Any]] = []
    for utterance in utterances:
        if not isinstance(utterance, dict):
            continue
        words: list[dict[str, Any]] = []
        for word in utterance.get("words") or []:
            if not isinstance(word, dict) or not str(word.get("text") or "").strip():
                continue
            confidence = _optional_confidence(word.get("confidence"))
            words.append(
                {
                    **word,
                    "text": str(word.get("text") or ""),
                    "confidence": confidence,
                }
            )
        normalized.append({**utterance, "words": words})
    return {
        "text": str(result.get("text") or "") if isinstance(result, dict) else "",
        "utterances": normalized,
        "provider": provider,
        "audio_info": response.get("audio_info") or {},
    }


def _optional_confidence(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    # The API commonly returns 0 when confidence is unavailable. Treating that
    # sentinel as a real score would trigger false low-confidence corrections.
    if parsed <= 0:
        return None
    return min(1.0, parsed)


def _safe_provider_error(exc: Exception) -> str:
    message = " ".join(str(exc).split())[:500]
    return f"{exc.__class__.__name__}: {message}" if message else exc.__class__.__name__


def _text_key(value: str) -> str:
    return "".join(char.casefold() for char in str(value or "") if char.isalnum() or "\u4e00" <= char <= "\u9fff")
