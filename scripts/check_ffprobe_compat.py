from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ffmpeg_utils import probe_media, video_rotation  # noqa: E402


def main() -> int:
    captured: list[str] = []

    def fake_run(cmd: list[str]):
        captured.extend(cmd)

        class Result:
            stdout = (
                '{"streams":[{"codec_type":"video","width":1920,"height":1080,'
                '"side_data_list":[{"rotation":90}]}],"format":{"duration":"2.5"}}'
            )

        return Result()

    with patch("ffmpeg_utils.run", side_effect=fake_run):
        data = probe_media(Path("phone.MOV"))

    assert "-show_streams" in captured
    assert "-show_format" in captured
    assert not any("stream_side_data" in part for part in captured)
    assert data["format"]["duration"] == "2.5"
    assert video_rotation(data["streams"][0]) == 90
    print("FFprobe compatibility check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
