from __future__ import annotations

import sys
import tempfile
import wave
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prosody import extract_prosody_boundaries  # noqa: E402


def main() -> int:
    sample_rate = 16000
    duration = 1.25
    time = np.arange(round(sample_rate * duration), dtype=np.float64) / sample_rate
    audio = np.zeros_like(time)
    first_voice = (time >= 0.0) & (time < 0.60)
    final_voice = (time >= 0.90) & (time < 1.20)
    audio[first_voice] = 0.25 * np.sin(2 * np.pi * 150 * time[first_voice])
    audio[final_voice] = 0.25 * np.sin(2 * np.pi * 210 * time[final_voice])
    pcm = np.clip(audio * 32767, -32768, 32767).astype("<i2")

    tokens = [
        {"id": "t1", "text": "A", "start": 0.00, "end": 0.30},
        {"id": "t2", "text": "B", "start": 0.30, "end": 0.60},
        {"id": "t3", "text": "C", "start": 0.90, "end": 1.20},
    ]
    with tempfile.TemporaryDirectory(prefix="prosody-check-") as tmp:
        wav_path = Path(tmp) / "test.wav"
        with wave.open(str(wav_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(pcm.tobytes())
        boundaries = extract_prosody_boundaries(tokens, wav_path)

    assert len(boundaries) == 2
    assert boundaries[0]["gap_ms"] == 0
    assert boundaries[1]["gap_ms"] == 300
    assert boundaries[1]["prosody_score"] > boundaries[0]["prosody_score"]
    assert boundaries[1]["prosody_strength"] in {"medium", "strong"}
    print("Prosody boundary check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
