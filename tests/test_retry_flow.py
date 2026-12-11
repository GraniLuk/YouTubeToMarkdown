"""Integration tests for fail-fast OpenRouter, processor retry queueing, cached transcript reuse, and --retry CLI."""

import os
from unittest.mock import MagicMock, patch

from yt2md.AI import analyze_transcript_by_length
from yt2md.audio_fallback import CopyrightBlockedError, NewAndLongVideoError
from yt2md.cli import parse_args
from yt2md.processor import process_video, process_videos
from yt2md.retry_queue import (
    enqueue_retry_item,
    get_retry_queue_count,
    load_cached_transcript,
    load_retry_queue,
)
from yt2md.youtube import (
    get_last_transcript_failure,
    get_youtube_transcript,
)


class TestOpenRouterFailFast:
    """Verify blank/unset OPENROUTER_API_KEY skips OpenRouter immediately without HTTP calls."""

    @patch("yt2md.AI.analyze_transcript_with_openrouter")
    @patch("yt2md.AI.analyze_transcript_with_gemini")
    def test_long_transcript_blank_openrouter_key_fails_fast(
        self, mock_gemini, mock_openrouter
    ):
        env = {
            "GEMINI_API_KEY": "test-gemini-key",
            "GEMINI_PRIMARY_MODEL": "gemini-3.6-flash",
            "GEMINI_FALLBACK_MODEL": "gemini-3.5-flash",
            "OPENROUTER_API_KEY": "   ",  # whitespace-only -> treated as blank
            "LLM_SHORT_MAX_WORDS": "1600",
            "LLM_MEDIUM_MAX_WORDS": "2500",
        }
        mock_gemini.side_effect = [
            Exception("429 quota exceeded"),
            Exception("429 quota exceeded"),
        ]

        with patch.dict(os.environ, env, clear=True):
            results = analyze_transcript_by_length(
                transcript="word " * 2600,
                ollama_model="gemma4:26b",
                ollama_base_url="http://localhost:11434",
                output_language="English",
                category="IT",
            )

        assert results == {}
        assert mock_gemini.call_count == 2
        mock_openrouter.assert_not_called()

    @patch("yt2md.AI.analyze_transcript_with_openrouter")
    @patch("yt2md.AI.analyze_transcript_with_gemini")
    @patch("yt2md.AI.analyze_transcript_with_ollama")
    def test_short_transcript_unset_openrouter_key_fails_fast_last_resort(
        self, mock_ollama, mock_gemini, mock_openrouter
    ):
        env = {
            "GEMINI_API_KEY": "test-gemini-key",
            "GEMINI_PRIMARY_MODEL": "gemini-3.6-flash",
            "GEMINI_FALLBACK_MODEL": "gemini-3.5-flash",
            "LLM_SHORT_MAX_WORDS": "1600",
            "LLM_MEDIUM_MAX_WORDS": "2500",
        }
        mock_ollama.side_effect = Exception("Ollama offline")
        mock_gemini.side_effect = [
            Exception("503 unavailable"),
            Exception("503 unavailable"),
        ]

        with patch.dict(os.environ, env, clear=True):
            results = analyze_transcript_by_length(
                transcript="word " * 400,
                ollama_model="gemma4:26b",
                ollama_base_url="http://localhost:11434",
                output_language="English",
                category="IT",
            )

        assert results == {}
        mock_openrouter.assert_not_called()

    @patch("yt2md.AI.analyze_transcript_with_openrouter")
    def test_force_openrouter_unset_key_fails_fast(self, mock_openrouter):
        env = {"GEMINI_API_KEY": "test-gemini-key"}
        with patch.dict(os.environ, env, clear=True):
            results = analyze_transcript_by_length(
                transcript="word " * 400,
                ollama_model="gemma4:26b",
                ollama_base_url="http://localhost:11434",
                output_language="English",
                category="IT",
                force_openrouter=True,
            )

        assert results == {}
        mock_openrouter.assert_not_called()

    @patch("yt2md.AI.logger")
    @patch("yt2md.AI.analyze_transcript_with_openrouter")
    @patch("yt2md.AI.analyze_transcript_with_gemini")
    @patch("yt2md.AI.analyze_transcript_with_ollama")
    def test_gemini_fallback_success_does_not_log_false_missing_key_warning(
        self, mock_ollama, mock_gemini, mock_openrouter, mock_logger
    ):
        env = {
            "GEMINI_API_KEY": "test-gemini-key",
            "GEMINI_PRIMARY_MODEL": "gemini-3.6-flash",
            "GEMINI_FALLBACK_MODEL": "gemini-3.5-flash",
            "LLM_SHORT_MAX_WORDS": "1600",
            "LLM_MEDIUM_MAX_WORDS": "2500",
        }
        mock_ollama.side_effect = Exception("Ollama offline")
        mock_gemini.return_value = ("Refined text", "Desc")

        with patch.dict(os.environ, env, clear=True):
            results = analyze_transcript_by_length(
                transcript="word " * 400,
                ollama_model="gemma4:26b",
                ollama_base_url="http://localhost:11434",
                output_language="English",
                category="IT",
            )

        assert "cloud" in results
        mock_openrouter.assert_not_called()
        for call in mock_logger.warning.call_args_list:
            assert "Gemini API key or model name not configured" not in str(call)


class TestProcessorRetryIntegration:
    """Verify processor enqueues LLM & retryable transcript failures, reuses cache, and cleans up."""

    @patch("yt2md.processor.analyze_transcript_by_length", return_value={})
    @patch("yt2md.processor.get_youtube_transcript")
    def test_llm_failure_queues_item_with_cached_transcript(
        self, mock_get_transcript, mock_analyze, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))
        transcript = "Detailed transcript content " * 40
        mock_get_transcript.return_value = transcript

        res = process_video(
            video_url="https://www.youtube.com/watch?v=llmFail0001",
            video_title="LLM Fail Video",
            published_date="2026-12-10",
            author_name="Nick Chapsas",
            language_code="en",
            output_language="English",
            category="IT",
        )

        assert res == []
        items = load_retry_queue()
        assert "llmFail0001" in items
        assert items["llmFail0001"]["stage"] == "llm"
        assert items["llmFail0001"]["has_cached_transcript"] is True
        assert load_cached_transcript("llmFail0001") == transcript

    @patch("yt2md.processor.save_to_markdown")
    @patch("yt2md.processor.analyze_transcript_by_length")
    @patch("yt2md.processor.get_youtube_transcript")
    def test_retry_reuses_cached_transcript_and_cleans_up_on_success(
        self, mock_get_transcript, mock_analyze, mock_save, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))
        cached_text = "Pre-extracted transcript words " * 35

        enqueue_retry_item(
            video_url="https://www.youtube.com/watch?v=cached00001",
            video_title="Cached Retry Video",
            published_date="2026-12-10",
            channel_name="Nick Chapsas",
            language_code="en",
            output_language="English",
            category="IT",
            stage="llm",
            error="LLM failed on work PC",
            transcript=cached_text,
        )

        saved_md = tmp_path / "Cached_Retry_Video_openrouter.md"
        saved_md.write_text("---\ntitle: Cached Retry Video\n---\n\nSummary body", encoding="utf-8")
        mock_save.return_value = str(saved_md)
        mock_analyze.return_value = {
            "cloud": {
                "text": "Summary body",
                "description": "One sentence",
                "model_name": "nvidia/nemotron",
                "provider": "openrouter",
            }
        }

        res = process_video(
            video_url="https://www.youtube.com/watch?v=cached00001",
            video_title="Cached Retry Video",
            published_date="2026-12-10",
            author_name="Nick Chapsas",
            language_code="en",
            output_language="English",
            category="IT",
            force_openrouter=True,
            use_cached_transcript=True,
        )

        assert res is not None and len(res) == 1
        # Must NOT re-fetch transcript from YouTube
        mock_get_transcript.assert_not_called()
        mock_analyze.assert_called_once()
        assert mock_analyze.call_args.kwargs["transcript"] == cached_text
        # Must be cleaned up from retry_queue.json and .retry_transcripts/
        assert get_retry_queue_count() == 0
        assert load_cached_transcript("cached00001") is None

    @patch("yt2md.processor.save_to_markdown")
    @patch("yt2md.processor.analyze_transcript_by_length")
    @patch("yt2md.processor.get_youtube_transcript")
    def test_auto_generated_flag_bypasses_cached_transcript(
        self, mock_get_transcript, mock_analyze, mock_save, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))
        enqueue_retry_item(
            video_url="https://www.youtube.com/watch?v=regen000001",
            video_title="Regen Video",
            published_date="2026-12-10",
            channel_name="Nick Chapsas",
            language_code="en",
            output_language="English",
            category="IT",
            stage="llm",
            error="LLM failed",
            transcript="Old bad manual transcript " * 30,
        )

        fresh_transcript = "Fresh auto-generated transcript " * 30
        mock_get_transcript.return_value = fresh_transcript
        saved_md = tmp_path / "Regen_Video_gemini.md"
        saved_md.write_text("Summary body", encoding="utf-8")
        mock_save.return_value = str(saved_md)
        mock_analyze.return_value = {
            "cloud": {
                "text": "Summary body",
                "description": "Desc",
                "model_name": "gemini-3.6-flash",
                "provider": "gemini",
            }
        }

        process_video(
            video_url="https://www.youtube.com/watch?v=regen000001",
            video_title="Regen Video",
            published_date="2026-12-10",
            author_name="Nick Chapsas",
            language_code="en",
            output_language="English",
            category="IT",
            prefer_auto_generated=True,
            use_cached_transcript=True,
        )

        mock_get_transcript.assert_called_once()
        assert mock_analyze.call_args.kwargs["transcript"] == fresh_transcript

    @patch("yt2md.processor.save_to_markdown")
    @patch("yt2md.processor.analyze_transcript_by_length")
    def test_partial_batch_success_removes_succeeded_keeps_failed(
        self, mock_analyze, mock_save, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))

        for vid in ("batch000001", "batch000002"):
            enqueue_retry_item(
                video_url=f"https://www.youtube.com/watch?v={vid}",
                video_title=f"Title {vid}",
                published_date="2026-12-10",
                channel_name="Channel A",
                language_code="en",
                output_language="English",
                category="IT",
                stage="llm",
                error="Initial fail",
                transcript="Some transcript words " * 30,
            )

        saved_md = tmp_path / "batch1.md"
        saved_md.write_text("Body", encoding="utf-8")
        mock_save.return_value = str(saved_md)

        # First video succeeds, second fails
        mock_analyze.side_effect = [
            {"cloud": {"text": "Body", "description": "D", "model_name": "or", "provider": "openrouter"}},
            {},
        ]

        videos = [
            ("https://www.youtube.com/watch?v=batch000001", "Title batch000001", "2026-12-10", "Channel A", "en", "English", "IT"),
            ("https://www.youtube.com/watch?v=batch000002", "Title batch000002", "2026-12-10", "Channel A", "en", "English", "IT"),
        ]
        process_videos(videos, use_cached_transcript=True)

        items = load_retry_queue()
        assert "batch000001" not in items
        assert load_cached_transcript("batch000001") is None
        assert "batch000002" in items
        assert items["batch000002"]["attempts"] == 2
        assert load_cached_transcript("batch000002") is not None


class TestTranscriptFailureQueueing:
    """Verify retryable transcript errors get queued while permanent ones do not."""

    def test_new_and_long_video_is_queued_as_retryable_transcript(self, monkeypatch, tmp_path):
        import yt2md.youtube as yt_mod
        from youtube_transcript_api._errors import NoTranscriptFound

        monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))
        monkeypatch.setattr(yt_mod, "_fallback_only_mode", False)
        monkeypatch.setattr(yt_mod, "_consecutive_failures", 0)

        mock_api = MagicMock()
        mock_api.fetch.side_effect = NoTranscriptFound("newLong0001", ["en"], {})
        monkeypatch.setattr(yt_mod, "YouTubeTranscriptApi", lambda: mock_api)
        monkeypatch.setattr(yt_mod, "is_fallback_enabled", lambda: True)
        monkeypatch.setattr(
            yt_mod,
            "extract_transcript_via_audio",
            MagicMock(side_effect=NewAndLongVideoError("Too new and long")),
        )

        res = process_video(
            video_url="https://www.youtube.com/watch?v=newLong0001",
            video_title="New Long Video",
            published_date="2026-12-11",
            author_name="Dev Channel",
            language_code="en",
            output_language="English",
            category="IT",
        )

        assert res is None
        failure = get_last_transcript_failure("newLong0001")
        assert failure is not None and failure[0] is True
        items = load_retry_queue()
        assert "newLong0001" in items
        assert items["newLong0001"]["stage"] == "transcript"
        assert items["newLong0001"]["has_cached_transcript"] is False

    def test_ip_block_with_retryable_audio_error_not_indexed_and_queued(self, monkeypatch, tmp_path):
        import yt2md.youtube as yt_mod

        monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))
        monkeypatch.setattr(yt_mod, "_fallback_only_mode", False)
        monkeypatch.setattr(yt_mod, "_consecutive_failures", 0)

        mock_api = MagicMock()
        mock_api.fetch.side_effect = Exception("IpBlocked: Too Many Requests")
        monkeypatch.setattr(yt_mod, "YouTubeTranscriptApi", lambda: mock_api)
        monkeypatch.setattr(yt_mod, "is_fallback_enabled", lambda: True)
        monkeypatch.setattr(
            yt_mod,
            "extract_transcript_via_audio",
            MagicMock(side_effect=Exception("HTTP Error 403: Forbidden")),
        )

        res = process_video(
            video_url="https://www.youtube.com/watch?v=ipBlock0001",
            video_title="IP Blocked Video",
            published_date="2026-12-11",
            author_name="Dev Channel",
            language_code="en",
            output_language="English",
            category="IT",
        )

        assert res is None
        # Must NOT have written IP_BLOCKED permanently into video_index.txt
        index_file = tmp_path / "video_index.txt"
        assert not index_file.exists() or "ipBlock0001" not in index_file.read_text(encoding="utf-8")
        # Must be queued in retry_queue.json
        items = load_retry_queue()
        assert "ipBlock0001" in items
        assert items["ipBlock0001"]["stage"] == "transcript"

    def test_permanent_copyright_blocked_is_not_queued(self, monkeypatch, tmp_path):
        import yt2md.youtube as yt_mod
        from youtube_transcript_api._errors import TranscriptsDisabled

        monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))
        monkeypatch.setattr(yt_mod, "_fallback_only_mode", False)
        monkeypatch.setattr(yt_mod, "_consecutive_failures", 0)

        mock_api = MagicMock()
        mock_api.fetch.side_effect = TranscriptsDisabled("copyBlk0001")
        monkeypatch.setattr(yt_mod, "YouTubeTranscriptApi", lambda: mock_api)
        monkeypatch.setattr(yt_mod, "is_fallback_enabled", lambda: True)
        monkeypatch.setattr(
            yt_mod,
            "extract_transcript_via_audio",
            MagicMock(side_effect=CopyrightBlockedError("Blocked in country")),
        )

        res = process_video(
            video_url="https://www.youtube.com/watch?v=copyBlk0001",
            video_title="Blocked Video",
            published_date="2026-12-11",
            author_name="Dev Channel",
            language_code="en",
            output_language="English",
            category="IT",
        )

        assert res is None
        assert get_retry_queue_count() == 0
        # Should be marked permanently in video_index.txt
        index_text = (tmp_path / "video_index.txt").read_text(encoding="utf-8")
        assert "copyBlk0001" in index_text

    def test_youtube_transcript_success_clears_previous_failure_state(self, monkeypatch):
        import yt2md.youtube as yt_mod

        monkeypatch.setattr(yt_mod, "_fallback_only_mode", False)
        yt_mod._record_transcript_failure("clearMe0001", True, "Old transient failure")

        mock_fetched = MagicMock()
        mock_fetched.to_raw_data.return_value = [{"text": "Hello world from YouTube"}]
        mock_api = MagicMock()
        mock_api.fetch.return_value = mock_fetched
        monkeypatch.setattr(yt_mod, "YouTubeTranscriptApi", lambda: mock_api)

        text = get_youtube_transcript("https://www.youtube.com/watch?v=clearMe0001", "en")
        assert text == "Hello world from YouTube"
        assert get_last_transcript_failure("clearMe0001") is None


class TestRetryCLIAndMain:
    """Verify --retry CLI argument parsing and run_main orchestration."""

    def test_cli_parse_retry_and_combinations(self):
        args = parse_args(["--retry", "--openrouter", "--category", "IT", "--channel", "Nick Chapsas"])
        assert args.retry is True
        assert args.openrouter is True
        assert args.channel == "Nick Chapsas"

        default_args = parse_args([])
        assert default_args.retry is False

    @patch.dict("os.environ", {"GEMINI_API_KEY": "mock_key"})
    @patch("yt2md.main.setup_logging")
    @patch("yt2md.podcast.process_podcast_subscriptions")
    @patch("yt2md.main.collect_videos_from_all_channels")
    @patch("yt2md.main.collect_videos_from_category")
    @patch("yt2md.main.collect_videos_from_retry_queue")
    @patch("yt2md.main.display_video_processing_summary")
    @patch("yt2md.processor.process_videos")
    def test_run_main_retry_skips_channels_and_podcasts(
        self,
        mock_process_videos,
        mock_display,
        mock_collect_retry,
        mock_collect_cat,
        mock_collect_all,
        mock_podcast_sub,
        mock_logging,
    ):
        from yt2md.main import run_main

        queued = [
            ("https://www.youtube.com/watch?v=retryMe0001", "Retry Vid", "2026-12-10", "Nick Chapsas", "en", "English", "IT")
        ]
        mock_collect_retry.return_value = queued

        args = parse_args(["--retry", "--openrouter", "--category", "IT"])
        run_main(args)

        mock_podcast_sub.assert_not_called()
        mock_collect_all.assert_not_called()
        mock_collect_cat.assert_not_called()
        mock_collect_retry.assert_called_once_with(
            categories=["IT"],
            channel_name=None,
            skip_verification=False,
        )
        mock_process_videos.assert_called_once()
        assert mock_process_videos.call_args.args[0] == queued
        assert mock_process_videos.call_args.kwargs["force_openrouter"] is True
        assert mock_process_videos.call_args.kwargs["use_cached_transcript"] is True

    @patch.dict("os.environ", {"GEMINI_API_KEY": "mock_key"})
    @patch("yt2md.main.setup_logging")
    @patch("yt2md.main.collect_videos_from_retry_queue", return_value=[])
    @patch("yt2md.processor.process_videos")
    def test_run_main_retry_empty_queue_exits_cleanly(
        self, mock_process_videos, mock_collect_retry, mock_logging
    ):
        from yt2md.main import run_main

        args = parse_args(["--retry"])
        run_main(args)

        mock_collect_retry.assert_called_once()
        mock_process_videos.assert_not_called()

    @patch.dict("os.environ", {"GEMINI_API_KEY": "mock_key"})
    @patch("yt2md.main.setup_logging")
    @patch("yt2md.main.collect_videos_from_retry_queue")
    @patch("yt2md.main.collect_videos_from_url")
    @patch("yt2md.processor.process_videos")
    def test_run_main_retry_with_url_rejected(
        self, mock_process_videos, mock_collect_url, mock_collect_retry, mock_logging
    ):
        from yt2md.main import run_main

        args = parse_args(["--retry", "--url", "https://www.youtube.com/watch?v=abc12345678"])
        run_main(args)

        mock_collect_retry.assert_not_called()
        mock_collect_url.assert_not_called()
        mock_process_videos.assert_not_called()
