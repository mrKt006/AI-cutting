from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ffmpeg_utils  # noqa: E402
import render_video  # noqa: E402
from cut_silence import Segment  # noqa: E402


def _command_for(profile: str, fps: float) -> list[str]:
    with (
        patch("render_video.video_frame_rate", return_value=fps),
        patch("render_video.output_video_size", return_value=(1080, 1920)),
        patch(
            "render_video.probe_media",
            return_value={
                "format": {"duration": "1"},
                "streams": [{"codec_type": "video", "color_transfer": "bt709"}],
            },
        ),
        patch(
            "render_video.select_h264_encoder",
            return_value=render_video.EncoderChoice("libx264", False, "test"),
        ),
        patch("render_video.run") as run_mock,
    ):
        render_video.burn_subtitles(
            Path("input.mp4"), Path("subtitle.ass"), Path("output.mp4"), profile=profile
        )
    return run_mock.call_args.args[0]


def main() -> int:
    master_60 = _command_for("master", 60.0)
    assert "-fpsmax" not in master_60
    assert "-r" not in master_60
    assert "fps=60" not in master_60[master_60.index("-vf") + 1]
    assert master_60[master_60.index("-crf") + 1] == "18"

    master_high = _command_for("master", 120.0)
    assert "-fpsmax" not in master_high
    assert "fps=60" in master_high[master_high.index("-vf") + 1]

    platform = _command_for("platform", 60.0)
    assert "scale=1080:1920" in platform[platform.index("-vf") + 1]
    assert "fps=30" in platform[platform.index("-vf") + 1]
    assert platform[platform.index("-maxrate") + 1] == "5M"

    media = {
        "format": {"duration": "12.0"},
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "hevc",
                "width": 2160,
                "height": 3840,
                "avg_frame_rate": "60/1",
                "pix_fmt": "yuv420p10le",
                "color_transfer": "smpte2084",
            },
            {"codec_type": "audio", "codec_name": "aac"},
        ],
    }
    with (
        patch("render_video.probe_media", return_value=media),
        patch("render_video.video_frame_rate", return_value=60.0),
        patch("render_video.output_video_size", return_value=(1080, 1920)),
    ):
        command, summary = render_video.build_edited_render_command(
            Path("input.mov"),
            Path("subtitle.ass"),
            Path("final.mp4"),
            [Segment(0.0, 4.0), Segment(5.0, 12.0)],
            profile="platform",
            clean_output=Path("clean.mp4"),
            encoder=render_video.EncoderChoice("libx264", False, "test"),
        )
    assert command.count("-i") == 1
    filter_complex = command[command.index("-filter_complex") + 1]
    assert "concat=n=2:v=1:a=1" in filter_complex
    assert "scale=1080:1920" in filter_complex
    assert "fps=30" in filter_complex
    assert "split=2[vclean][vsubtitlebase]" in filter_complex
    assert "subtitles=" in filter_complex
    assert command.count("libx264") == 2
    assert command[-1] == "clean.mp4"
    assert "final.mp4" in command
    assert summary["codec"] == "hevc"
    assert summary["color_transfer"] == "smpte2084"

    rotated_media = {
        "format": {"duration": "1"},
        "streams": [
            {
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "side_data_list": [{"rotation": -90}],
            }
        ],
    }
    with patch("ffmpeg_utils.probe_media", return_value=rotated_media):
        assert ffmpeg_utils.video_size(Path("iphone.mov")) == (1080, 1920)

    error = subprocess.CalledProcessError(
        1,
        ["ffmpeg", "-fpsmax", "60"],
        output="",
        stderr="ffmpeg banner\nUnrecognized option 'fpsmax'.\nError splitting the argument list: Option not found\n",
    )
    with patch("ffmpeg_utils.subprocess.run", side_effect=error):
        try:
            ffmpeg_utils.run(["ffmpeg", "-fpsmax", "60"])
        except RuntimeError as exc:
            message = str(exc)
            assert "Unrecognized option 'fpsmax'" in message
            assert "退出码 1" in message
        else:
            raise AssertionError("FFmpeg stderr was not surfaced")

    print("Render profile compatibility check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
