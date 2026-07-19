from __future__ import annotations

import base64
import json
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ffmpeg_utils import run
from volc_asr import convert_utterances, query_until_done, submit_audio


BIGMODEL_FLASH_URL = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/recognize/flash"
DEFAULT_RESOURCE_ID = "volc.bigasr.auc_turbo"
FLASH_AUDIO_LIMIT = 100 * 1024 * 1024


class ASRProviderError(RuntimeError):
    pass


def transcribe_audio(
    audio_path: Path,
    *,
    appid: str,
    token: str,
    mode: str = "bigmodel_flash",
    resource_id: str = DEFAULT_RESOURCE_ID,
    boosting_table_id: str = "",
    boosting_table_name: str = "",
    words_per_line: int = 15,
    max_lines: int = 1,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Transcribe once and return one provider-neutral result.

    The primary provider may fail because an existing account has not enabled
    the big-model resource. That is a capability failure, not a reason to lose
    the user's task, so the legacy provider remains an explicit fallback.
    """
    requested = mode if mode in {"bigmodel_flash", "legacy_subtitle"} else "bigmodel_flash"
    fallback_reason = ""
    if requested == "bigmodel_flash":
        try:
            response = recognize_bigmodel_flash(
                audio_path,
                appid=appid,
                token=token,
                resource_id=resource_id or DEFAULT_RESOURCE_ID,
                boosting_table_id=boosting_table_id,
                boosting_table_name=boosting_table_name,
                timeout=min(max(float(timeout), 30.0), 600.0),
            )
            normalized = normalize_bigmodel_response(response)
            return {
                "provider": "bigmodel_flash",
                "requested_provider": requested,
                "fallback_reason": "",
                "response": normalized,
                "raw_response": response,
                "items": convert_utterances(normalized),
            }
        except Exception as exc:
            fallback_reason = _safe_provider_error(exc)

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
    resource_id: str = DEFAULT_RESOURCE_ID,
    boosting_table_id: str = "",
    boosting_table_name: str = "",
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
    payload = {
        "user": {"uid": appid},
        "audio": {"data": base64.b64encode(audio_path.read_bytes()).decode("ascii")},
        "request": request_options,
    }
    headers = {
        "Content-Type": "application/json",
        "X-Api-App-Key": appid,
        "X-Api-Access-Key": token,
        "X-Api-Resource-Id": resource_id,
        "X-Api-Request-Id": request_id,
        "X-Api-Sequence": "-1",
    }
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


def recheck_audio_span(
    source_audio: Path,
    output_audio: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    expected_text: str,
    appid: str,
    token: str,
    resource_id: str = DEFAULT_RESOURCE_ID,
    boosting_table_id: str = "",
    boosting_table_name: str = "",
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
        raw = recognize_bigmodel_flash(
            output_audio,
            appid=appid,
            token=token,
            resource_id=resource_id,
            boosting_table_id=boosting_table_id,
            boosting_table_name=boosting_table_name,
            timeout=timeout,
        )
        normalized = normalize_bigmodel_response(raw)
        recognized = str(normalized.get("text") or "") or "".join(
            str(item.get("text") or "") for item in normalized.get("utterances") or []
        )
        expected_key = _text_key(expected_text)
        recognized_key = _text_key(recognized)
        return {
            "status": "ok",
            "recognized_text": recognized,
            "supports_replacement": bool(expected_key and expected_key in recognized_key),
            "provider": "bigmodel_flash_local_recheck",
            "start": round(start, 3),
            "end": round(start + duration, 3),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "reason": _safe_provider_error(exc),
            "supports_replacement": False,
            "provider": "bigmodel_flash_local_recheck",
        }


def normalize_bigmodel_response(response: dict[str, Any]) -> dict[str, Any]:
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
        "provider": "bigmodel_flash",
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
