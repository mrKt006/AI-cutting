from __future__ import annotations

import json
import os
import sys
import warnings
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

warnings.filterwarnings("ignore", message=r"Using `httpx` with `starlette\.testclient` is deprecated.*")

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web.app import (  # noqa: E402
    _aggregate_job_usage,
    _attach_project_prosody,
    _build_job_zip,
    _delete_job_directory,
    _editor_analysis_fingerprint,
    _feedback_snapshot_hash,
    _inspect_uploaded_video,
    _item_usage,
    _prewarm_job_editor_assets,
    _project_has_user_sentence_edits,
    _prepare_editor_source_worker,
    _public_editor_source_state,
    _load_editor_segments,
    _write_training_feedback,
    app,
    recover_interrupted_jobs,
)


def _find_job_id() -> str | None:
    jobs_dir = ROOT / "jobs"
    if not jobs_dir.exists():
        return None
    for job_json in sorted(jobs_dir.glob("*/job.json"), key=lambda path: path.stat().st_mtime, reverse=True):
        try:
            job = json.loads(job_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if job.get("status") == "done":
            return job_json.parent.name
    for job_json in sorted(jobs_dir.glob("*/job.json"), key=lambda path: path.stat().st_mtime, reverse=True):
        return job_json.parent.name
    return None


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    job_id = _find_job_id()
    if not job_id:
        print("No jobs found; skipped web error boundary check.")
        return 0

    client = TestClient(app, raise_server_exceptions=False)
    original_path = os.environ.get("PATH", "")
    try:
        os.environ["PATH"] = ""
        from web.app import _runtime_status

        runtime = _runtime_status({})
        if runtime["ffmpeg_ready"] and not os.environ.get("PATH"):
            print("Runtime status check failed: ffmpeg_ready without PATH repair.")
            return 1
    finally:
        os.environ["PATH"] = original_path

    with tempfile.TemporaryDirectory(prefix="ai-cutting-editor-prosody-") as tmp:
        prosody_job = Path(tmp) / "job"
        prosody_source = prosody_job / "source.mp4"
        prosody_source.parent.mkdir(parents=True)
        prosody_source.write_bytes(b"fake-media")
        prosody_tokens = [
            {"id": "t1", "text": "这", "start": 0.0, "end": 0.2},
            {"id": "t2", "text": "是", "start": 0.3, "end": 0.5},
        ]
        fake_boundaries = [
            {
                "after_token_id": "t1",
                "before_token_id": "t2",
                "prosody_score": 0.8,
                "prosody_strength": "strong",
            }
        ]
        with (
            patch("web.app.extract_wav", side_effect=lambda _source, output: output.write_bytes(b"wav")),
            patch("web.app.extract_prosody_boundaries", return_value=fake_boundaries),
        ):
            prosody = _attach_project_prosody(
                prosody_job,
                {"item_id": "001", "current_video": str(prosody_source)},
                prosody_tokens,
            )
        if (
            prosody.get("status") != "ok"
            or prosody.get("medium_or_strong_count") != 1
            or prosody_tokens[0].get("prosody_after", {}).get("prosody_strength") != "strong"
        ):
            print("Editor prosody attachment check failed.")
            return 1

    from web.app import _sanitize_title_clips

    legacy_title = {"cover_text": "封面标题", "video_text": "封面标题", "show_video_title": True}
    migrated_titles = _sanitize_title_clips(
        [{"id": "t001", "start": 0, "end": 3, "text": "封面标题", "enabled": True, "use_for_cover": True}],
        {},
        10.0,
        legacy_title,
    )
    if migrated_titles[0]["text"] or migrated_titles[0]["enabled"] or migrated_titles[0]["use_for_cover"]:
        print("Legacy cover/video title separation check failed.")
        return 1

    with tempfile.TemporaryDirectory(prefix="feedback-check-", dir=ROOT) as tmp:
        job_dir = Path(tmp) / "job-test"
        work_dir = job_dir / "work" / "001"
        work_dir.mkdir(parents=True)
        (work_dir / "raw_transcript_segments.json").write_text(
            json.dumps([{"text": "我我们开始", "tokens": [{"id": "t1", "text": "我"}]}], ensure_ascii=False),
            encoding="utf-8",
        )
        (work_dir / "transcript_analysis.json").write_text(
            json.dumps({"status": "ok", "auto_edit_mode": "standard", "delete_ranges": [{"token_ids": ["t1"]}]}),
            encoding="utf-8",
        )
        (work_dir / "auto_edit_plan.json").write_text(
            json.dumps({"keep_segments": [{"start": 0.2, "end": 2.0}]}), encoding="utf-8"
        )
        initial = {
            "item_id": "001",
            "style_preset_id": "default-white",
            "cover": {"text": "旧封面", "frame_time": 0.2, "style_preset_id": "default-white"},
            "title_clips": [{"id": "t1", "text": "旧标题", "start": 0, "end": 1, "enabled": True}],
            "sentences": [
                {
                    "id": "s1",
                    "text": "开始处理",
                    "start": 0,
                    "end": 1,
                    "timeline_order": 1,
                    "tokens": [{"id": "a", "text": "开"}, {"id": "b", "text": "始"}],
                },
                {
                    "id": "s2",
                    "text": "任务",
                    "start": 1,
                    "end": 2,
                    "timeline_order": 2,
                    "tokens": [{"id": "c", "text": "任"}, {"id": "d", "text": "务"}],
                },
            ],
        }
        final = {
            **initial,
            "cover": {"text": "新封面", "frame_time": 0.5, "style_preset_id": "default-white"},
            "title_clips": [{"id": "t1", "text": "新标题", "start": 0, "end": 1, "enabled": True}],
            "sentences": [
                {
                    **initial["sentences"][0],
                    "text": "现在开始",
                    "end": 0.8,
                    "tokens": [{"id": "a", "text": "开"}],
                },
                {
                    "id": "s-new",
                    "text": "始处理",
                    "start": 0.8,
                    "end": 1,
                    "timeline_order": 2,
                    "tokens": [{"id": "b", "text": "始"}],
                },
                {**initial["sentences"][1], "timeline_order": 3},
            ],
        }
        _write_training_feedback(job_dir, initial, final)
        feedback_text = (work_dir / "training_feedback.json").read_text(encoding="utf-8")
        feedback = json.loads(feedback_text)
        if feedback["user_changes"]["text_edits"][0]["after"] != "现在开始" or "api_key" in feedback_text.lower():
            print("Training feedback persistence check failed.")
            return 1
        feedback["review"] = {
            "status": "completed",
            "completed_at": "2026-01-01T00:00:00",
            "reviewed_snapshot_sha256": _feedback_snapshot_hash(feedback["final_result"]),
        }
        (work_dir / "training_feedback.json").write_text(json.dumps(feedback, ensure_ascii=False), encoding="utf-8")
        _write_training_feedback(job_dir, final, final)
        unchanged_feedback = json.loads((work_dir / "training_feedback.json").read_text(encoding="utf-8"))
        if unchanged_feedback["review"]["status"] != "completed":
            print("Completed review preservation check failed.")
            return 1
        changed_after_review = {**final, "cover": {**final["cover"], "text": "复核后修改"}}
        _write_training_feedback(job_dir, final, changed_after_review)
        invalidated_feedback = json.loads((work_dir / "training_feedback.json").read_text(encoding="utf-8"))
        if invalidated_feedback["review"]["status"] != "needs_review":
            print("Review invalidation check failed.")
            return 1

    with tempfile.TemporaryDirectory(prefix="media-probe-check-", dir=ROOT) as tmp:
        fake_media = Path(tmp) / "fake.mp4"
        fake_media.write_bytes(b"not-a-video")
        with patch("web.app.probe_media", return_value={"format": {"duration": "1"}, "streams": []}):
            try:
                _inspect_uploaded_video(fake_media, "fake.mp4")
            except Exception as exc:
                if getattr(exc, "status_code", None) != 400:
                    raise
            else:
                print("Upload media stream validation failed.")
                return 1
        if (
            feedback.get("version") != 2
            or feedback["data_policy"]["training_consent"]
            or "a" not in feedback["user_changes"]["split_after_token_ids"]
            or feedback["user_changes"]["cover_edit"]["after"]["text"] != "新封面"
            or feedback["user_changes"]["content_title_edits"][0]["after"]["text"] != "新标题"
        ):
            print("Training feedback change taxonomy check failed.")
            return 1
        if not feedback.get("auto_edit_plan", {}).get("keep_segments"):
            print("Training feedback edit-plan check failed.")
            return 1

    health_response = client.get("/api/health")
    if health_response.status_code != 200 or health_response.json() != {"service": "ai-cutting", "status": "ok"}:
        print(f"Health endpoint check failed: {health_response.status_code} {health_response.text}")
        return 1

    index_response = client.get("/")
    print(f"index page: {index_response.status_code}")
    index_required_fragments = ["FFmpeg", "火山", "开始处理", "内容标题", "封面标题", "逐字稿"]
    missing = [fragment for fragment in index_required_fragments if fragment not in index_response.text]
    if index_response.status_code != 200 or missing:
        print(f"Index page environment status check failed; missing: {', '.join(missing)}")
        return 1
    expected_security_headers = {
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "referrer-policy": "no-referrer",
    }
    for header, expected in expected_security_headers.items():
        if index_response.headers.get(header) != expected:
            print(f"Security header check failed: {header}")
            return 1
    remote_response = client.get("/", headers={"host": "public.example"})
    if remote_response.status_code != 403 or "仅允许本机访问" not in remote_response.text:
        print("Remote host guard check failed.")
        return 1
    if remote_response.headers.get("x-content-type-options") != "nosniff":
        print("Rejected response security header check failed.")
        return 1
    with patch.dict(os.environ, {"AI_CUTTING_ALLOW_UNSAFE_REMOTE": "1"}):
        unsafe_remote_response = client.get("/", headers={"host": "public.example"})
    if unsafe_remote_response.status_code != 200:
        print("Explicit unsafe remote override check failed.")
        return 1
    settings_response = client.get("/settings")
    print(f"settings page: {settings_response.status_code}")
    settings_required_fragments = ["运行环境", "FFmpeg / FFprobe", "火山引擎凭证"]
    missing = [fragment for fragment in settings_required_fragments if fragment not in settings_response.text]
    if settings_response.status_code != 200 or missing:
        print(f"Settings page runtime status check failed; missing: {', '.join(missing)}")
        return 1
    evaluation_response = client.get("/evaluation")
    if evaluation_response.status_code != 200 or "本地专业版验收" not in evaluation_response.text or "完成整条复核" not in evaluation_response.text:
        print("Evaluation page check failed.")
        return 1
    ai_lab_response = client.get("/ai-lab")
    if (
        ai_lab_response.status_code != 200
        or "AI 字幕实验室" not in ai_lab_response.text
        or "实验结果不会覆盖原任务" not in ai_lab_response.text
        or "llm_api_key" in ai_lab_response.text
    ):
        print("AI subtitle lab page or credential isolation check failed.")
        return 1

    transcript_markdown = """# 测试文档

## 内容标题
内容标题测试

## 封面标题
第一行
第二行

## 逐字稿
我们在广西做AI获客系统。

## 备注
这里不参与匹配。
"""
    transcript_response = client.post(
        "/api/transcripts/parse",
        files={"file": ("script.md", transcript_markdown.encode("utf-8"), "text/markdown")},
    )
    transcript_data = transcript_response.json()
    if (
        transcript_response.status_code != 200
        or transcript_data.get("content_title") != "内容标题测试"
        or transcript_data.get("cover_title") != "第一行\n第二行"
        or transcript_data.get("transcript_length") != len("我们在广西做AI获客系统。")
    ):
        print(f"Transcript preview API check failed: {transcript_response.status_code} {transcript_response.text}")
        return 1
    invalid_transcript = client.post(
        "/api/transcripts/parse",
        files={"file": ("script.md", "# 只有标题".encode("utf-8"), "text/markdown")},
    )
    if invalid_transcript.status_code != 400 or "有效逐字稿" not in invalid_transcript.text:
        print(f"Invalid transcript boundary check failed: {invalid_transcript.status_code} {invalid_transcript.text}")
        return 1

    with tempfile.TemporaryDirectory(prefix="create-job-check-", dir=ROOT) as tmp:
        temporary_jobs = Path(tmp) / "jobs"
        with (
            patch("web.app.JOBS_DIR", temporary_jobs),
            patch(
                "web.app._runtime_status",
                return_value={"ffmpeg_ready": True, "llm_ready": True},
            ),
            patch("web.app._inspect_uploaded_video", return_value={"duration": 1.0, "width": 1080, "height": 1920, "bytes": 10}),
            patch(
                "web.app._load_settings",
                return_value={
                    "volc_app_id": "test-app",
                    "volc_access_token": "test-token",
                    "llm_base_url": "https://example.invalid/v1",
                    "llm_api_key": "test-key",
                    "llm_fast_model": "deepseek-v4-flash",
                    "llm_reasoning_model": "deepseek-v4-pro",
                },
            ),
            patch("web.app._run_job", return_value=None),
        ):
            create_response = client.post(
                "/jobs",
                data={"transcript_indices": "0", "style_preset_id": "default-white"},
                files=[
                    ("video", ("video.mp4", b"fake-video", "video/mp4")),
                    ("transcript_files", ("script.md", transcript_markdown.encode("utf-8"), "text/markdown")),
                ],
                follow_redirects=False,
            )
        if create_response.status_code != 303:
            print(f"Transcript job creation failed: {create_response.status_code} {create_response.text}")
            return 1
        created_jobs = list(temporary_jobs.glob("*/job.json"))
        if len(created_jobs) != 1:
            print("Transcript job creation did not persist exactly one job.")
            return 1
        created_job = json.loads(created_jobs[0].read_text(encoding="utf-8"))
        created_item = created_job["params"]["items"][0]
        if (
            created_item.get("content_title") != "内容标题测试"
            or created_item.get("cover_title") != "第一行\n第二行"
            or created_item.get("transcript_source") != "逐字稿"
            or not Path(created_item.get("transcript_path", "")).is_file()
        ):
            print(f"Transcript job fields are incorrect: {created_item}")
            return 1

        second_transcript = transcript_markdown.replace("内容标题测试", "第二条内容").replace("第一行\n第二行", "第二条封面").replace("我们在广西做AI获客系统。", "第二条视频逐字稿。")
        with (
            patch("web.app.JOBS_DIR", temporary_jobs),
            patch(
                "web.app._runtime_status",
                return_value={"ffmpeg_ready": True, "llm_ready": True},
            ),
            patch("web.app._inspect_uploaded_video", return_value={"duration": 1.0, "width": 1080, "height": 1920, "bytes": 10}),
            patch(
                "web.app._load_settings",
                return_value={
                    "volc_app_id": "test-app",
                    "volc_access_token": "test-token",
                    "llm_base_url": "https://example.invalid/v1",
                    "llm_api_key": "test-key",
                    "llm_fast_model": "deepseek-v4-flash",
                    "llm_reasoning_model": "deepseek-v4-pro",
                },
            ),
            patch("web.app._run_job", return_value=None),
        ):
            multi_response = client.post(
                "/jobs",
                data={"transcript_indices": ["0", "1"], "style_preset_id": "default-white"},
                files=[
                    ("video", ("first.mp4", b"first-video", "video/mp4")),
                    ("video", ("second.mp4", b"second-video", "video/mp4")),
                    ("transcript_files", ("first.md", transcript_markdown.encode("utf-8"), "text/markdown")),
                    ("transcript_files", ("second.md", second_transcript.encode("utf-8"), "text/markdown")),
                ],
                follow_redirects=False,
            )
        if multi_response.status_code != 303:
            print(f"Multi-video transcript creation failed: {multi_response.status_code} {multi_response.text}")
            return 1
        all_created_jobs = sorted(temporary_jobs.glob("*/job.json"), key=lambda path: path.stat().st_mtime)
        multi_job = json.loads(all_created_jobs[-1].read_text(encoding="utf-8"))
        multi_items = multi_job["params"]["items"]
        if (
            len(multi_items) != 2
            or multi_items[0]["content_title"] != "内容标题测试"
            or multi_items[1]["content_title"] != "第二条内容"
            or Path(multi_items[0]["transcript_path"]).read_text(encoding="utf-8") == Path(multi_items[1]["transcript_path"]).read_text(encoding="utf-8")
        ):
            print("Multi-video transcript mapping check failed.")
            return 1

        delete_job_dir = temporary_jobs / "delete-test"
        delete_job_dir.mkdir(parents=True)
        (delete_job_dir / "job.json").write_text(
            json.dumps(
                {"id": "delete-test", "status": "done", "params": {"title": "待删除任务"}},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (delete_job_dir / "generated.mp4").write_bytes(b"generated-output")
        with patch("web.app.JOBS_DIR", temporary_jobs):
            delete_list_response = client.get("/jobs")
            delete_detail_response = client.get("/jobs/delete-test")
            delete_response = client.post("/jobs/delete-test/delete", follow_redirects=False)
        if (
            delete_list_response.status_code != 200
            or "永久删除这条任务及全部生成文件" not in delete_list_response.text
            or delete_detail_response.status_code != 200
            or "删除任务" not in delete_detail_response.text
            or delete_response.status_code != 303
            or delete_response.headers.get("location") != "/jobs"
            or delete_job_dir.exists()
        ):
            print("Permanent job deletion check failed.")
            return 1

        active_delete_dir = temporary_jobs / "active-delete-test"
        active_delete_dir.mkdir(parents=True)
        (active_delete_dir / "job.json").write_text(
            json.dumps({"id": "active-delete-test", "status": "running", "params": {"title": "处理中任务"}}, ensure_ascii=False),
            encoding="utf-8",
        )
        with patch("web.app.JOBS_DIR", temporary_jobs):
            active_delete_response = client.post("/jobs/active-delete-test/delete", follow_redirects=False)
            try:
                _delete_job_directory("../outside")
            except Exception as exc:
                unsafe_path_status = getattr(exc, "status_code", None)
            else:
                unsafe_path_status = None
        if active_delete_response.status_code != 409 or not active_delete_dir.exists() or unsafe_path_status != 404:
            print("Permanent job deletion safety check failed.")
            return 1

        pause_job_dir = temporary_jobs / "pause-test"
        pause_job_dir.mkdir(parents=True)
        pause_job = {
            "id": "pause-test",
            "status": "running",
            "stage": "running",
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
            "log": [],
            "params": {
                "title": "暂停测试",
                "items": [{"id": "001", "status": "running", "outputs": {}, "error": None}],
            },
        }
        (pause_job_dir / "job.json").write_text(json.dumps(pause_job, ensure_ascii=False), encoding="utf-8")
        with patch("web.app.JOBS_DIR", temporary_jobs):
            pause_response = client.post("/jobs/pause-test/pause", follow_redirects=False)
        paused_request = json.loads((pause_job_dir / "job.json").read_text(encoding="utf-8"))
        control = json.loads((pause_job_dir / "control.json").read_text(encoding="utf-8"))
        if pause_response.status_code != 303 or paused_request.get("status") != "pausing" or not control.get("pause_requested"):
            print("Pause request endpoint check failed.")
            return 1

        paused_request["status"] = "paused"
        paused_request["stage"] = "paused"
        paused_request["params"]["items"][0]["status"] = "paused"
        (pause_job_dir / "job.json").write_text(json.dumps(paused_request, ensure_ascii=False), encoding="utf-8")
        with (
            patch("web.app.JOBS_DIR", temporary_jobs),
            patch("web.app._runtime_status", return_value={"ffmpeg_ready": True}),
            patch(
                "web.app._load_settings",
                return_value={"volc_app_id": "test-app", "volc_access_token": "test-token", "llm_api_key": ""},
            ),
            patch("web.app._run_job", return_value=None),
        ):
            resume_response = client.post("/jobs/pause-test/resume", follow_redirects=False)
        resumed = json.loads((pause_job_dir / "job.json").read_text(encoding="utf-8"))
        if resume_response.status_code != 303 or resumed.get("status") != "queued" or resumed["params"]["items"][0]["status"] != "queued":
            print("Resume endpoint check failed.")
            return 1
        resumed["status"] = "paused"
        resumed["stage"] = "paused"
        resumed["params"]["items"][0]["status"] = "paused"
        (pause_job_dir / "job.json").write_text(json.dumps(resumed, ensure_ascii=False), encoding="utf-8")
        with patch("web.app.JOBS_DIR", temporary_jobs):
            cancel_response = client.post("/jobs/pause-test/cancel", follow_redirects=False)
        cancelled = json.loads((pause_job_dir / "job.json").read_text(encoding="utf-8"))
        if cancel_response.status_code != 303 or cancelled.get("status") != "cancelled" or cancelled["params"]["items"][0]["status"] != "cancelled":
            print("Cancel endpoint check failed.")
            return 1

        item_output = pause_job_dir / "output" / "001"
        item_output.mkdir(parents=True)
        (item_output / "成片.mp4").write_bytes(b"finished")
        cancelled["status"] = "failed"
        cancelled["stage"] = "failed"
        cancelled["params"]["items"][0].update(
            {"status": "done", "output_dir": str(item_output), "title": "测试", "outputs": {"成片.mp4": str(item_output / "成片.mp4")}}
        )
        (pause_job_dir / "job.json").write_text(json.dumps(cancelled, ensure_ascii=False), encoding="utf-8")
        with (
            patch("web.app.JOBS_DIR", temporary_jobs),
            patch("web.app._runtime_status", return_value={"ffmpeg_ready": True}),
            patch("web.app._load_settings", return_value={}),
            patch("web.app._run_job", return_value=None),
        ):
            pack_retry_response = client.post("/jobs/pause-test/retry", follow_redirects=False)
        pack_retry_job = json.loads((pause_job_dir / "job.json").read_text(encoding="utf-8"))
        if pack_retry_response.status_code != 303 or pack_retry_job.get("status") != "queued":
            print("Pack-only retry check failed.")
            return 1
        zip_path = _build_job_zip(pause_job_dir, pack_retry_job["params"]["items"])
        if not zip_path.is_file() or zip_path.with_name(f".{zip_path.name}.tmp").exists():
            print("Atomic output package check failed.")
            return 1
        with ThreadPoolExecutor(max_workers=2) as executor:
            concurrent_packages = list(executor.map(
                lambda _: _build_job_zip(pause_job_dir, pack_retry_job["params"]["items"]),
                range(2),
            ))
        if not all(path.is_file() for path in concurrent_packages) or list(zip_path.parent.glob(f".{zip_path.name}.*.tmp")):
            print("Concurrent output package check failed.")
            return 1
        usage_work = pause_job_dir / "work" / "001"
        usage_work.mkdir(parents=True, exist_ok=True)
        (usage_work / "transcript_analysis.json").write_text(
            json.dumps({"usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}}), encoding="utf-8"
        )
        usage_item = pack_retry_job["params"]["items"][0]
        usage_item["media"] = {"duration": 4.5, "bytes": 100}
        usage_item["usage"] = _item_usage(pause_job_dir, usage_item)
        job_usage = _aggregate_job_usage([usage_item], zip_path)
        if job_usage["total_tokens"] != 15 or job_usage["asr_audio_seconds"] != 4.5 or job_usage["zip_bytes"] <= 0:
            print("Job usage aggregation check failed.")
            return 1
        feedback_dir = pause_job_dir / "work" / "001"
        feedback_dir.mkdir(parents=True, exist_ok=True)
        (feedback_dir / "training_feedback.json").write_text(
            json.dumps({"version": 2, "data_policy": {"training_consent": False}}), encoding="utf-8"
        )
        (feedback_dir / "auto_edit_baseline.json").write_text("{}", encoding="utf-8")
        with patch("web.app.JOBS_DIR", temporary_jobs):
            feedback_response = client.get("/api/jobs/pause-test/training-feedback?item=001")
            delete_feedback_response = client.delete("/api/jobs/pause-test/training-feedback?item=001")
        if (
            feedback_response.status_code != 200
            or delete_feedback_response.status_code != 200
            or (feedback_dir / "training_feedback.json").exists()
            or (feedback_dir / "auto_edit_baseline.json").exists()
        ):
            print("Training feedback retention API check failed.")
            return 1

        review_job_dir = temporary_jobs / "review-test"
        review_job_dir.mkdir(parents=True)
        review_project = {
            "version": 4,
            "item_id": "001",
            "duration": 1.0,
            "style_preset_id": "default-white",
            "settings": {"subtitle_offset": 0.0},
            "cover": {"text": "测试封面", "frame_time": 0.0, "style_preset_id": "default-white"},
            "title_clips": [],
            "sentences": [
                {
                    "id": "s1",
                    "text": "测试字幕",
                    "original_text": "测试字幕",
                    "start": 0.0,
                    "end": 1.0,
                    "timeline_order": 1,
                    "enabled": True,
                    "remove_video": False,
                    "tokens": [{"id": "t1", "text": "测试", "start": 0.0, "end": 1.0}],
                }
            ],
        }
        (review_job_dir / "job.json").write_text(
            json.dumps({"id": "review-test", "status": "done", "params": {"items": [{"id": "001", "status": "done"}]}}),
            encoding="utf-8",
        )
        (review_job_dir / "edit_project_001.json").write_text(json.dumps(review_project, ensure_ascii=False), encoding="utf-8")
        with patch("web.app.JOBS_DIR", temporary_jobs):
            complete_review_response = client.post("/api/jobs/review-test/complete-review?item=001")
        review_feedback = json.loads(
            (review_job_dir / "work" / "001" / "training_feedback.json").read_text(encoding="utf-8")
        )
        if (
            complete_review_response.status_code != 200
            or review_feedback["review"]["status"] != "completed"
            or review_feedback["review"]["reviewed_snapshot_sha256"]
            != _feedback_snapshot_hash(review_feedback["final_result"])
        ):
            print("Complete review endpoint check failed.")
            return 1
        with (
            patch("web.app.JOBS_DIR", temporary_jobs),
            patch("web.app._ensure_editor_assets", return_value={"proxy_url": "/proxy.mp4"}) as ensure_assets,
        ):
            _prewarm_job_editor_assets("review-test")
        if ensure_assets.call_count != 1:
            print("Editor proxy prewarm check failed.")
            return 1

        editor_source_dir = temporary_jobs / "editor-source-test"
        checkpoint_dir = editor_source_dir / "work" / "001" / "checkpoints"
        checkpoint_dir.mkdir(parents=True)
        (checkpoint_dir / "subtitle_layout.json").write_text(
            json.dumps({"segments": [{"start": 0.0, "end": 1.0, "text": "AI最终断句", "tokens": []}]}, ensure_ascii=False),
            encoding="utf-8",
        )
        (checkpoint_dir.parent / "volcengine_segments.json").write_text(
            json.dumps([{"start": 0.0, "end": 1.0, "text": "ASR原始分段", "tokens": []}], ensure_ascii=False),
            encoding="utf-8",
        )
        editor_segments = _load_editor_segments(editor_source_dir, {"id": "001", "output_dir": str(editor_source_dir / "output")})
        stale_analysis = {"status": "failed", "pipeline_version": "holistic-markup-v1", "captions": []}
        current_analysis = {
            "status": "ok",
            "pipeline_version": "holistic-markup-v1",
            "prompt_version": "new",
            "captions": [{"token_ids": ["t1"], "display_text": "正确字幕"}],
        }
        if (
            not editor_segments
            or editor_segments[0]["text"] != "AI最终断句"
            or _editor_analysis_fingerprint(stale_analysis) == _editor_analysis_fingerprint(current_analysis)
            or _project_has_user_sentence_edits({"sentences": [{"edited": False, "enabled": True}]})
            or not _project_has_user_sentence_edits({"sentences": [{"edited": True, "enabled": True}]})
        ):
            print("Editor AI-result synchronization check failed.")
            return 1

        lazy_job_dir = temporary_jobs / "lazy-source-test"
        lazy_input = lazy_job_dir / "input" / "source.mov"
        lazy_work = lazy_job_dir / "work" / "001"
        lazy_output = lazy_job_dir / "output" / "001"
        lazy_input.parent.mkdir(parents=True)
        lazy_work.mkdir(parents=True)
        lazy_output.mkdir(parents=True)
        lazy_input.write_bytes(b"source")
        (lazy_work / "auto_edit_plan.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "signature": "lazy-test",
                    "keep_segments": [
                        {"start": 0.0, "end": 0.4},
                        {"start": 0.6, "end": 1.0},
                    ],
                }
            ),
            encoding="utf-8",
        )
        (lazy_job_dir / "job.json").write_text(
            json.dumps(
                {
                    "id": "lazy-source-test",
                    "status": "done",
                    "params": {
                        "title": "测试",
                        "items": [
                            {
                                "id": "001",
                                "title": "测试",
                                "video": str(lazy_input),
                                "output_dir": str(lazy_output),
                                "status": "done",
                            }
                        ],
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        def fake_clean_render(_source, output, segments):
            assert len(list(segments)) == 2
            output.write_bytes(b"x" * 2048)
            return {
                "encoder": {"name": "test", "hardware": True},
                "elapsed_seconds": 0.01,
            }

        with (
            patch("web.app.JOBS_DIR", temporary_jobs),
            patch(
                "web.app.render_clean_editor_source",
                side_effect=fake_clean_render,
            ) as clean_render,
            patch("web.app.media_duration", return_value=0.8),
        ):
            _prepare_editor_source_worker("lazy-source-test", "001")
            lazy_state = _public_editor_source_state(
                lazy_job_dir,
                "001",
            )
            _prepare_editor_source_worker("lazy-source-test", "001")
        lazy_project = json.loads(
            (lazy_job_dir / "edit_project_001.json").read_text(
                encoding="utf-8"
            )
        )
        if (
            lazy_state["status"] != "ready"
            or clean_render.call_count != 1
            or lazy_project.get("preview_source") != "clean-no-subtitles"
            or not str(lazy_project.get("current_video") or "").endswith(
                "cut_no_subtitles.mp4"
            )
        ):
            print("Lazy editor source generation/cache check failed.")
            return 1

        recover_jobs = Path(tmp) / "recover-jobs"
        cached_job_dir = recover_jobs / "cached-job"
        uncached_job_dir = recover_jobs / "uncached-job"
        for recovery_dir, recovery_id in ((cached_job_dir, "cached-job"), (uncached_job_dir, "uncached-job")):
            recovery_dir.mkdir(parents=True)
            recovery_job = {
                "id": recovery_id,
                "status": "running",
                "stage": "running",
                "log": [],
                "params": {"items": [{"id": "001", "status": "running", "outputs": {}}]},
            }
            (recovery_dir / "job.json").write_text(json.dumps(recovery_job), encoding="utf-8")
        cached_checkpoint = cached_job_dir / "work" / "001" / "checkpoints"
        cached_checkpoint.mkdir(parents=True)
        (cached_checkpoint / "asr.json").write_text('{"response": {}, "segments": []}', encoding="utf-8")
        with (
            patch("web.app.JOBS_DIR", recover_jobs),
            patch("web.app._load_settings", return_value={}),
            patch("web.app._runtime_status", return_value={"ffmpeg_ready": True}),
            patch("web.app._run_job", return_value=None),
        ):
            recover_interrupted_jobs()
        cached_recovered = json.loads((cached_job_dir / "job.json").read_text(encoding="utf-8"))
        uncached_recovered = json.loads((uncached_job_dir / "job.json").read_text(encoding="utf-8"))
        if cached_recovered.get("status") != "queued" or uncached_recovered.get("status") != "paused":
            print("Service restart recovery check failed.")
            return 1
    jobs_response = client.get("/jobs")
    jobs_required_fragments = ["全部任务", "标题或任务 ID", "全部状态"]
    missing = [fragment for fragment in jobs_required_fragments if fragment not in jobs_response.text]
    if jobs_response.status_code != 200 or missing:
        print(f"Jobs page check failed; missing: {', '.join(missing)}")
        return 1
    job_detail_response = client.get(f"/jobs/{job_id}")
    if job_detail_response.status_code != 200 or "输出文件" not in job_detail_response.text:
        print(f"Job detail page check failed: {job_detail_response.status_code}")
        return 1
    styles_response = client.get("/style-presets")
    style_fragments = ["内容标题", "在成片中显示内容标题", "仅开头显示", "精确预览失败，点击重试", "确定删除这个预设吗"]
    missing = [fragment for fragment in style_fragments if fragment not in styles_response.text]
    if styles_response.status_code != 200 or missing:
        print(f"Content title preset check failed; missing: {', '.join(missing)}")
        return 1

    cases = [
        ("empty save body", "post", f"/api/jobs/{job_id}/edit-project?item=001", {}, 400),
        (
            "bad save json",
            "post",
            f"/api/jobs/{job_id}/edit-project?item=001",
            {"content": "{bad", "headers": {"content-type": "application/json"}},
            400,
        ),
        (
            "bad render json",
            "post",
            f"/jobs/{job_id}/render-edited?item=001",
            {"content": "{bad", "headers": {"content-type": "application/json"}},
            400,
        ),
        (
            "bad timeline preview json",
            "post",
            f"/api/jobs/{job_id}/edit-preview?item=001",
            {"content": "{bad", "headers": {"content-type": "application/json"}},
            400,
        ),
        (
            "bad subtitle analysis json",
            "post",
            f"/api/jobs/{job_id}/reanalyze-subtitles?item=001",
            {"content": "{bad", "headers": {"content-type": "application/json"}},
            400,
        ),
        (
            "bad subtitle reflow json",
            "post",
            f"/api/jobs/{job_id}/reflow-subtitles?item=001",
            {"content": "{bad", "headers": {"content-type": "application/json"}},
            400,
        ),
        (
            "bad cover preview json",
            "post",
            f"/api/jobs/{job_id}/cover-preview?item=001",
            {"content": "{bad", "headers": {"content-type": "application/json"}},
            400,
        ),
        (
            "empty AI lab prompt",
            "post",
            "/api/ai-lab/run",
            {"json": {"job_id": job_id, "item_id": "001", "prompt": ""}},
            400,
        ),
        (
            "bad AI lab json",
            "post",
            "/api/ai-lab/run",
            {"content": "{bad", "headers": {"content-type": "application/json"}},
            400,
        ),
    ]

    failed = False
    for label, method, path, kwargs, expected in cases:
        response = getattr(client, method)(path, **kwargs)
        print(f"{label}: {response.status_code} {response.text[:160].replace(chr(10), ' ')}")
        if response.status_code != expected:
            failed = True

    if failed:
        print("Web error boundary check failed.")
        return 1
    print("Web error boundary check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
