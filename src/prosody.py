from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

import numpy as np


def load_pcm_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        sample_rate = int(wav.getframerate())
        channels = int(wav.getnchannels())
        sample_width = int(wav.getsampwidth())
        frames = wav.readframes(wav.getnframes())
    if sample_width != 2:
        raise ValueError(f"Only 16-bit PCM WAV is supported, got {sample_width * 8}-bit")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    samples /= 32768.0
    return samples, sample_rate


def extract_prosody_boundaries(
    tokens: list[dict[str, Any]],
    wav_path: Path,
) -> list[dict[str, Any]]:
    samples, sample_rate = load_pcm_wav(wav_path)
    timed_tokens = [
        token
        for token in tokens
        if float(token.get("end") or 0.0) > float(token.get("start") or 0.0)
    ]
    if len(timed_tokens) < 2:
        return []

    durations = np.asarray(
        [
            max(0.001, float(token.get("end") or 0.0) - float(token.get("start") or 0.0))
            for token in timed_tokens
        ],
        dtype=np.float32,
    )
    median_duration = max(0.04, float(np.median(durations)))
    result: list[dict[str, Any]] = []
    for index, (left, right) in enumerate(zip(timed_tokens, timed_tokens[1:])):
        left_end = float(left.get("end") or 0.0)
        right_start = float(right.get("start") or left_end)
        gap_seconds = max(0.0, right_start - left_end)
        boundary_time = (left_end + right_start) / 2.0

        left_audio = _slice_audio(samples, sample_rate, left_end - 0.16, left_end)
        right_audio = _slice_audio(samples, sample_rate, right_start, right_start + 0.16)
        if gap_seconds >= 0.02:
            gap_audio = _slice_audio(samples, sample_rate, left_end, right_start)
        else:
            gap_audio = _slice_audio(samples, sample_rate, boundary_time - 0.02, boundary_time + 0.02)

        left_db = _rms_db(left_audio)
        right_db = _rms_db(right_audio)
        gap_db = _rms_db(gap_audio)
        context_db = (left_db + right_db) / 2.0
        energy_valley_db = max(0.0, context_db - gap_db)
        left_pitch = _estimate_pitch(left_audio, sample_rate)
        right_pitch = _estimate_pitch(right_audio, sample_rate)
        pitch_reset = (
            abs(12.0 * math.log2(right_pitch / left_pitch))
            if left_pitch and right_pitch
            else 0.0
        )
        left_duration = max(
            0.001,
            float(left.get("end") or 0.0) - float(left.get("start") or 0.0),
        )
        lengthening_ratio = left_duration / median_duration

        pause_score = _scale(gap_seconds * 1000.0, 35.0, 280.0)
        lengthening_score = _scale(lengthening_ratio, 1.05, 1.75)
        energy_score = _scale(energy_valley_db, 3.0, 18.0)
        pitch_score = _scale(pitch_reset, 1.0, 5.0)
        score = min(
            1.0,
            pause_score * 0.55
            + lengthening_score * 0.20
            + energy_score * 0.15
            + pitch_score * 0.10,
        )
        strength = (
            "strong"
            if score >= 0.72
            else ("medium" if score >= 0.45 else ("weak" if score >= 0.22 else "none"))
        )
        result.append(
            {
                "boundary_id": f"P{index + 1:04d}",
                "after_token_id": str(left.get("id") or ""),
                "before_token_id": str(right.get("id") or ""),
                "left_text": str(left.get("text") or ""),
                "right_text": str(right.get("text") or ""),
                "time": round(boundary_time, 3),
                "gap_ms": round(gap_seconds * 1000),
                "left_duration_ms": round(left_duration * 1000),
                "speaker_median_token_ms": round(median_duration * 1000),
                "preboundary_lengthening_ratio": round(lengthening_ratio, 3),
                "energy_valley_db": round(energy_valley_db, 2),
                "pitch_before_hz": round(left_pitch, 1) if left_pitch else None,
                "pitch_after_hz": round(right_pitch, 1) if right_pitch else None,
                "pitch_reset_semitones": round(pitch_reset, 2),
                "prosody_score": round(score, 3),
                "prosody_strength": strength,
                "evidence": {
                    "pause": round(pause_score, 3),
                    "preboundary_lengthening": round(lengthening_score, 3),
                    "energy_valley": round(energy_score, 3),
                    "pitch_reset": round(pitch_score, 3),
                },
            }
        )
    return result


def _slice_audio(
    samples: np.ndarray,
    sample_rate: int,
    start: float,
    end: float,
) -> np.ndarray:
    first = max(0, min(len(samples), round(start * sample_rate)))
    last = max(first, min(len(samples), round(end * sample_rate)))
    return samples[first:last]


def _rms_db(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -96.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return 20.0 * math.log10(max(rms, 1e-6))


def _estimate_pitch(samples: np.ndarray, sample_rate: int) -> float | None:
    if samples.size < round(sample_rate * 0.06) or _rms_db(samples) < -48.0:
        return None
    signal = samples.astype(np.float64)
    signal -= float(signal.mean())
    signal *= np.hanning(signal.size)
    fft_size = 1 << max(1, (signal.size * 2 - 1).bit_length())
    spectrum = np.fft.rfft(signal, fft_size)
    correlation = np.fft.irfft(spectrum * np.conjugate(spectrum), fft_size)[: signal.size]
    if correlation[0] <= 1e-9:
        return None
    min_lag = max(1, round(sample_rate / 400.0))
    max_lag = min(signal.size - 1, round(sample_rate / 70.0))
    if max_lag <= min_lag:
        return None
    window = correlation[min_lag : max_lag + 1]
    relative_lag = int(np.argmax(window))
    lag = min_lag + relative_lag
    confidence = float(correlation[lag] / correlation[0])
    if confidence < 0.20:
        return None
    return float(sample_rate / lag)


def _scale(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return max(0.0, min(1.0, (float(value) - low) / (high - low)))
