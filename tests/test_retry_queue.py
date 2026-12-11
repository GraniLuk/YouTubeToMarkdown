"""Unit tests for yt2md.retry_queue persistence, transcript caching, pruning, and filtering."""

import os

from yt2md.retry_queue import (
    RETRY_QUEUE_FILENAME,
    TRANSCRIPT_CACHE_DIRNAME,
    collect_videos_from_retry_queue,
    delete_cached_transcript,
    enqueue_retry_item,
    get_retry_queue_count,
    get_retry_queue_path,
    get_transcript_cache_path,
    load_cached_transcript,
    load_retry_queue,
    prune_processed_retry_items,
    remove_retry_item,
)


def test_enqueue_load_and_deduplicate_increments_attempts(monkeypatch, tmp_path):
    monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))

    ok1 = enqueue_retry_item(
        video_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        video_title="First Title",
        published_date="2026-12-10",
        channel_name="Nick Chapsas",
        language_code="en",
        output_language="English",
        category="IT",
        stage="llm",
        error="Gemini 503",
        transcript="This is the extracted transcript text.",
    )
    assert ok1 is True

    items = load_retry_queue()
    assert list(items.keys()) == ["dQw4w9WgXcQ"]
    item = items["dQw4w9WgXcQ"]
    assert item["video_id"] == "dQw4w9WgXcQ"
    assert item["url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert item["title"] == "First Title"
    assert item["channel_name"] == "Nick Chapsas"
    assert item["category"] == "IT"
    assert item["stage"] == "llm"
    assert item["attempts"] == 1
    assert item["has_cached_transcript"] is True
    assert load_cached_transcript("dQw4w9WgXcQ") == "This is the extracted transcript text."

    # Enqueue same video again -> deduplicates and increments attempts
    ok2 = enqueue_retry_item(
        video_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        video_title="First Title",
        published_date="2026-12-10",
        channel_name="Nick Chapsas",
        language_code="en",
        output_language="English",
        category="IT",
        stage="llm",
        error="OpenRouter skipped",
        transcript="Updated transcript text.",
    )
    assert ok2 is True

    items = load_retry_queue()
    assert len(items) == 1
    assert items["dQw4w9WgXcQ"]["attempts"] == 2
    assert items["dQw4w9WgXcQ"]["last_error"] == "OpenRouter skipped"
    assert load_cached_transcript("dQw4w9WgXcQ") == "Updated transcript text."


def test_cross_pc_portability_no_absolute_paths_stored(monkeypatch, tmp_path):
    work_pc_dir = tmp_path / "work_pc_onedrive"
    home_pc_dir = tmp_path / "home_pc_onedrive"
    work_pc_dir.mkdir()

    monkeypatch.setenv("SUMMARIES_PATH", str(work_pc_dir))
    enqueue_retry_item(
        video_url="https://www.youtube.com/watch?v=abc12345678",
        video_title="Cross PC Video",
        published_date="2026-12-10",
        channel_name="Milan Jovanovic",
        language_code="en",
        output_language="English",
        category="IT",
        stage="llm",
        error="LLM failed",
        transcript="Cached transcript synced via OneDrive.",
    )

    queue_file = work_pc_dir / RETRY_QUEUE_FILENAME
    raw_json = queue_file.read_text(encoding="utf-8")
    # Ensure no machine-specific directory path was persisted into retry_queue.json
    assert str(work_pc_dir) not in raw_json
    assert "work_pc_onedrive" not in raw_json

    # Simulate OneDrive syncing the directory to a completely different path on Home PC
    work_pc_dir.rename(home_pc_dir)
    monkeypatch.setenv("SUMMARIES_PATH", str(home_pc_dir))

    assert load_cached_transcript("abc12345678") == "Cached transcript synced via OneDrive."
    videos = collect_videos_from_retry_queue()
    assert len(videos) == 1
    assert videos[0] == (
        "https://www.youtube.com/watch?v=abc12345678",
        "Cross PC Video",
        "2026-12-10",
        "Milan Jovanovic",
        "en",
        "English",
        "IT",
    )


def test_remove_retry_item_deletes_entry_and_cached_transcript(monkeypatch, tmp_path):
    monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))

    enqueue_retry_item(
        video_url="https://www.youtube.com/watch?v=vid00000001",
        video_title="Video 1",
        published_date="2026-12-10",
        channel_name="Channel A",
        language_code="en",
        output_language="English",
        category="IT",
        stage="llm",
        error="LLM error",
        transcript="Transcript 1",
    )
    enqueue_retry_item(
        video_url="https://www.youtube.com/watch?v=vid00000002",
        video_title="Video 2",
        published_date="2026-12-11",
        channel_name="Channel B",
        language_code="pl",
        output_language="Polish",
        category="Fitness",
        stage="transcript",
        error="Retryable 403",
        transcript=None,
    )

    cache_path = get_transcript_cache_path("vid00000001")
    assert cache_path is not None and os.path.exists(cache_path)

    removed = remove_retry_item("vid00000001")
    assert removed is True
    assert not os.path.exists(cache_path)
    assert get_retry_queue_count() == 1
    assert "vid00000002" in load_retry_queue()
    # Empty cache dir should be cleaned up
    assert not (tmp_path / TRANSCRIPT_CACHE_DIRNAME).exists()


def test_remove_retry_item_is_noop_when_queue_absent(monkeypatch, tmp_path):
    monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))
    assert remove_retry_item("nonexistent1") is False
    assert not (tmp_path / RETRY_QUEUE_FILENAME).exists()


def test_prune_processed_retry_items_against_video_index(monkeypatch, tmp_path):
    monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))

    enqueue_retry_item(
        video_url="https://www.youtube.com/watch?v=done1111111",
        video_title="Already Done",
        published_date="2026-12-10",
        channel_name="Channel A",
        language_code="en",
        output_language="English",
        category="IT",
        stage="llm",
        error="LLM failed",
        transcript="Transcript already done",
    )
    enqueue_retry_item(
        video_url="https://www.youtube.com/watch?v=pend2222222",
        video_title="Still Pending",
        published_date="2026-12-10",
        channel_name="Channel A",
        language_code="en",
        output_language="English",
        category="IT",
        stage="llm",
        error="LLM failed",
        transcript="Transcript still pending",
    )

    # Mark done1111111 as processed in video_index.txt
    (tmp_path / "video_index.txt").write_text(
        "done1111111 | C:/Summaries/IT/Channel_A/Already_Done_gemini.md\n",
        encoding="utf-8",
    )

    # With skip_verification=True, nothing is pruned
    all_items = collect_videos_from_retry_queue(skip_verification=True)
    assert len(all_items) == 2

    # With skip_verification=False, done1111111 is pruned along with its cached transcript
    remaining = collect_videos_from_retry_queue(skip_verification=False)
    assert len(remaining) == 1
    assert remaining[0][0] == "https://www.youtube.com/watch?v=pend2222222"
    assert load_cached_transcript("done1111111") is None
    assert load_cached_transcript("pend2222222") == "Transcript still pending"


def test_collect_videos_from_retry_queue_filters_category_and_channel(monkeypatch, tmp_path):
    monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))

    enqueue_retry_item(
        video_url="https://www.youtube.com/watch?v=it000000001",
        video_title="IT Video",
        published_date="2026-12-10",
        channel_name="Nick Chapsas",
        language_code="en",
        output_language="English",
        category="IT",
        stage="llm",
        error="LLM failed",
    )
    enqueue_retry_item(
        video_url="https://www.instagram.com/reel/C35c5AkIdt2/",
        video_title="Fitness Reel",
        published_date="2026-12-10",
        channel_name="Bartek Kruk",
        language_code="pl",
        output_language="Polish",
        category="Fitness",
        stage="llm",
        error="LLM failed",
    )

    it_only = collect_videos_from_retry_queue(categories=["IT"])
    assert len(it_only) == 1
    assert it_only[0][1] == "IT Video"

    channel_only = collect_videos_from_retry_queue(channel_name="bartek kruk")
    assert len(channel_only) == 1
    assert channel_only[0][1] == "Fitness Reel"

    both = collect_videos_from_retry_queue(categories=["IT", "Fitness"])
    assert len(both) == 2


def test_corrupt_retry_queue_recovers_and_backs_up(monkeypatch, tmp_path):
    monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))
    queue_path = tmp_path / RETRY_QUEUE_FILENAME
    queue_path.write_text("{corrupt json!!!", encoding="utf-8")

    items = load_retry_queue()
    assert items == {}

    backups = list(tmp_path.glob(f"{RETRY_QUEUE_FILENAME}.corrupt.*.bak"))
    assert len(backups) == 1


def test_prune_helper_returns_zero_when_empty(monkeypatch, tmp_path):
    monkeypatch.setenv("SUMMARIES_PATH", str(tmp_path))
    assert prune_processed_retry_items({"abc12345678"}) == 0
    assert delete_cached_transcript("abc12345678") is False
    assert get_retry_queue_path() == str(tmp_path / RETRY_QUEUE_FILENAME)
