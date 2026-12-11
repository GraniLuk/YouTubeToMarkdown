"""Persistent retry queue and transcript cache stored alongside video_index.txt."""

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from typing import Any, Optional, Union

from yt2md.cli import parse_categories
from yt2md.logger import get_logger
from yt2md.video_index import _get_summaries_dir, get_processed_video_ids
from yt2md.youtube import extract_video_id

logger = get_logger("retry_queue")

RETRY_QUEUE_FILENAME = "retry_queue.json"
TRANSCRIPT_CACHE_DIRNAME = ".retry_transcripts"
RETRY_QUEUE_VERSION = 1


def _get_summaries_dir_safe() -> Optional[str]:
    """Return SUMMARIES_PATH or None if unavailable, without raising."""
    try:
        return _get_summaries_dir()
    except ValueError:
        logger.debug("SUMMARIES_PATH is not set; retry queue operations skipped.")
        return None
    except Exception as exc:
        logger.warning(f"Could not resolve SUMMARIES_PATH for retry queue: {exc}")
        return None


def _resolve_video_key(video_url: str, video_id: Optional[str] = None) -> str:
    """Resolve a stable, deduplicated key for a video URL or ID."""
    if video_id and str(video_id).strip():
        return str(video_id).strip()

    extracted = extract_video_id(video_url) if video_url else None
    if extracted:
        return extracted

    raw = (video_url or "").strip()
    if raw and not raw.startswith(("http://", "https://")) and "/" not in raw:
        return raw

    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"url_{digest}"


def _safe_cache_stem(video_key: str) -> str:
    """Sanitize a video key for use as a filename stem."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", video_key.strip())
    return cleaned or "unknown"


def _atomic_write_text(filepath: str, content: str) -> None:
    """Atomically write UTF-8 text to filepath using a same-directory temp file."""
    parent_dir = os.path.dirname(filepath)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent_dir or ".",
            prefix=".tmp_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, filepath)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def get_retry_queue_path() -> Optional[str]:
    """Return the path to retry_queue.json inside SUMMARIES_PATH."""
    summaries_dir = _get_summaries_dir_safe()
    if not summaries_dir:
        return None
    return os.path.join(summaries_dir, RETRY_QUEUE_FILENAME)


def get_transcript_cache_dir() -> Optional[str]:
    """Return the path to .retry_transcripts inside SUMMARIES_PATH."""
    summaries_dir = _get_summaries_dir_safe()
    if not summaries_dir:
        return None
    return os.path.join(summaries_dir, TRANSCRIPT_CACHE_DIRNAME)


def get_transcript_cache_path(video_id_or_url: str) -> Optional[str]:
    """Return the path to a cached transcript file derived purely from SUMMARIES_PATH and video_id."""
    cache_dir = get_transcript_cache_dir()
    if not cache_dir or not video_id_or_url:
        return None
    video_key = _resolve_video_key(video_id_or_url)
    return os.path.join(cache_dir, f"{_safe_cache_stem(video_key)}.txt")


def load_retry_queue() -> dict[str, dict[str, Any]]:
    """Load pending retry items keyed by video_id from retry_queue.json."""
    queue_path = get_retry_queue_path()
    if not queue_path or not os.path.exists(queue_path):
        return {}

    try:
        with open(queue_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if isinstance(raw, dict):
            if "items" in raw and isinstance(raw["items"], dict):
                return {
                    str(k): v for k, v in raw["items"].items() if isinstance(v, dict)
                }
            # Defensive fallback if a flat mapping was saved
            if "version" not in raw and all(isinstance(v, dict) for v in raw.values()):
                return {str(k): v for k, v in raw.items()}

        raise ValueError("Unexpected retry_queue.json structure")
    except Exception as exc:
        logger.warning(f"Failed to read retry queue ({queue_path}): {exc}")
        # Preserve corrupted file as backup so user data isn't silently lost
        try:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup_path = f"{queue_path}.corrupt.{timestamp}.bak"
            os.replace(queue_path, backup_path)
            logger.warning(f"Backed up corrupted retry queue to: {backup_path}")
        except OSError as backup_err:
            logger.debug(f"Could not back up corrupted retry queue: {backup_err}")
        return {}


def save_retry_queue(items: dict[str, dict[str, Any]]) -> bool:
    """Atomically save retry queue items to retry_queue.json."""
    queue_path = get_retry_queue_path()
    if not queue_path:
        return False

    payload = {
        "version": RETRY_QUEUE_VERSION,
        "items": items,
    }
    try:
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        _atomic_write_text(queue_path, serialized)
        return True
    except Exception as exc:
        logger.error(f"Failed to save retry queue to {queue_path}: {exc}")
        return False


def save_cached_transcript(video_id_or_url: str, transcript: str) -> bool:
    """Save an extracted transcript to .retry_transcripts/<video_id>.txt."""
    if not transcript or not transcript.strip():
        return False

    cache_path = get_transcript_cache_path(video_id_or_url)
    if not cache_path:
        return False

    try:
        _atomic_write_text(cache_path, transcript)
        logger.debug(f"Cached transcript to: {cache_path}")
        return True
    except Exception as exc:
        logger.warning(f"Failed to cache transcript to {cache_path}: {exc}")
        return False


def load_cached_transcript(video_id_or_url: str) -> Optional[str]:
    """Load a previously cached transcript for video_id_or_url, or None if unavailable."""
    cache_path = get_transcript_cache_path(video_id_or_url)
    if not cache_path or not os.path.exists(cache_path):
        return None

    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            content = f.read()
        if content and content.strip():
            return content
    except Exception as exc:
        logger.warning(f"Failed to read cached transcript {cache_path}: {exc}")
    return None


def delete_cached_transcript(video_id_or_url: str) -> bool:
    """Delete a cached transcript file if it exists."""
    cache_path = get_transcript_cache_path(video_id_or_url)
    if not cache_path or not os.path.exists(cache_path):
        return False

    try:
        os.remove(cache_path)
        logger.debug(f"Deleted cached transcript: {cache_path}")
        # Clean up empty cache directory if no files remain
        cache_dir = os.path.dirname(cache_path)
        try:
            if os.path.isdir(cache_dir) and not os.listdir(cache_dir):
                os.rmdir(cache_dir)
        except OSError:
            pass
        return True
    except OSError as exc:
        logger.warning(f"Failed to delete cached transcript {cache_path}: {exc}")
        return False


def enqueue_retry_item(
    video_url: str,
    video_title: str,
    published_date: str,
    channel_name: str,
    language_code: str,
    output_language: str,
    category: Optional[str],
    stage: str,
    error: str,
    transcript: Optional[str] = None,
    video_id: Optional[str] = None,
) -> bool:
    """Add or update a failed video in retry_queue.json (optionally caching its transcript)."""
    queue_path = get_retry_queue_path()
    if not queue_path:
        return False

    video_key = _resolve_video_key(video_url, video_id=video_id)
    items = load_retry_queue()
    existing = items.get(video_key, {})

    has_cached = False
    if transcript and transcript.strip():
        has_cached = save_cached_transcript(video_key, transcript)
    else:
        cache_path = get_transcript_cache_path(video_key)
        has_cached = bool(cache_path and os.path.exists(cache_path))

    attempts = int(existing.get("attempts", 0)) + 1
    failed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    items[video_key] = {
        "video_id": video_key,
        "url": video_url,
        "title": video_title,
        "published_date": published_date,
        "channel_name": channel_name,
        "language_code": language_code,
        "output_language": output_language,
        "category": category,
        "stage": stage,
        "last_error": str(error) if error else "Unknown error",
        "failed_at": failed_at,
        "attempts": attempts,
        "has_cached_transcript": has_cached,
    }

    saved = save_retry_queue(items)
    if saved:
        cache_note = " with cached transcript" if has_cached else ""
        logger.info(
            f"Queued video '{video_title}' ({video_key}) in {RETRY_QUEUE_FILENAME} "
            f"[stage={stage}, attempt={attempts}{cache_note}]"
        )
    return saved


def remove_retry_item(video_id_or_url: str) -> bool:
    """Remove a video from retry_queue.json and delete any cached transcript."""
    if not video_id_or_url:
        return False

    queue_path = get_retry_queue_path()
    if not queue_path:
        return False

    video_key = _resolve_video_key(video_id_or_url)
    removed_cache = delete_cached_transcript(video_key)

    if not os.path.exists(queue_path):
        return removed_cache

    items = load_retry_queue()
    removed_entry = False
    if video_key in items:
        del items[video_key]
        removed_entry = True
    else:
        # Also check matching by url in case an item was stored under a fallback key
        matching_keys = [
            k for k, v in items.items() if v.get("url") == video_id_or_url
        ]
        for k in matching_keys:
            del items[k]
            delete_cached_transcript(k)
            removed_entry = True

    if removed_entry:
        save_retry_queue(items)
        logger.debug(f"Removed video {video_key} from {RETRY_QUEUE_FILENAME}")

    return removed_entry or removed_cache


def prune_processed_retry_items(processed_ids: Optional[set[str]] = None) -> int:
    """Remove retry entries that are already present in video_index.txt."""
    queue_path = get_retry_queue_path()
    if not queue_path or not os.path.exists(queue_path):
        return 0

    items = load_retry_queue()
    if not items:
        return 0

    if processed_ids is None:
        try:
            processed_ids = get_processed_video_ids(skip_verification=False)
        except Exception as exc:
            logger.warning(f"Could not read processed video IDs while pruning retry queue: {exc}")
            return 0

    if not processed_ids:
        return 0

    to_remove = [
        key
        for key, item in items.items()
        if key in processed_ids or item.get("video_id") in processed_ids
    ]

    if not to_remove:
        return 0

    for key in to_remove:
        del items[key]
        delete_cached_transcript(key)

    save_retry_queue(items)
    logger.info(
        f"Pruned {len(to_remove)} already-processed video(s) from {RETRY_QUEUE_FILENAME}"
    )
    return len(to_remove)


def get_retry_queue_count() -> int:
    """Return the number of items currently pending in retry_queue.json."""
    return len(load_retry_queue())


def collect_videos_from_retry_queue(
    categories: Optional[Union[str, list[str]]] = None,
    channel_name: Optional[str] = None,
    skip_verification: bool = False,
) -> list[tuple]:
    """Load failed videos from retry_queue.json in the standard 7-tuple processing format."""
    if not skip_verification:
        prune_processed_retry_items()

    items = load_retry_queue()
    if not items:
        return []

    parsed_categories = parse_categories(categories) if categories else []
    allowed_categories = {c.lower() for c in parsed_categories}
    channel_filter = channel_name.strip().lower() if channel_name else None

    # Process oldest failures first for predictable ordering
    sorted_entries = sorted(
        items.values(),
        key=lambda item: (item.get("failed_at") or "", item.get("video_id") or ""),
    )

    videos_to_process: list[tuple] = []
    for item in sorted_entries:
        url = item.get("url")
        if not url:
            continue

        item_category = item.get("category")
        if allowed_categories:
            item_cat_parts = {
                c.lower() for c in parse_categories(item_category)
            } if item_category else set()
            if not (item_cat_parts & allowed_categories):
                continue

        item_channel = item.get("channel_name") or ""
        if channel_filter and item_channel.lower() != channel_filter:
            continue

        videos_to_process.append(
            (
                url,
                item.get("title") or url,
                item.get("published_date") or "",
                item_channel,
                item.get("language_code") or "en",
                item.get("output_language") or "English",
                item_category,
            )
        )

    logger.info(
        f"Loaded {len(videos_to_process)} video(s) from {RETRY_QUEUE_FILENAME}"
    )
    return videos_to_process
