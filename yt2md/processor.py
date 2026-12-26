import os
import time

import colorama

from yt2md.AI import analyze_transcript_by_length
from yt2md.config import get_transcript_length_category, resolve_ollama_model
from yt2md.file_operations import save_to_markdown
from yt2md.instagram import get_instagram_transcript, is_instagram_url
from yt2md.logger import colored_text, get_logger
from yt2md.retry_queue import (
    RETRY_QUEUE_FILENAME,
    enqueue_retry_item,
    get_retry_queue_count,
    load_cached_transcript,
    remove_retry_item,
)
from yt2md.video_index import get_processed_video_ids
from yt2md.youtube import (
    extract_video_id,
    get_last_transcript_failure,
    get_youtube_transcript,
)

# Get logger for this module
logger = get_logger("processor")


# Batch processing function for a list of videos, with progress logging
def process_videos(
    videos_to_process,
    use_ollama=False,
    use_cloud=False,
    skip_verification=False,
    ollama_model=None,
    ollama_base_url=None,
    disable_kindle_auto: bool = False,
    prefer_auto_generated: bool = False,
    force_openrouter: bool = False,
    openrouter_model: str | None = None,
    skip_summarize_shorts: bool = False,
    use_cached_transcript: bool = False,
):
    """
    Process a list of videos, logging progress count in the existing log about processing each video.
    Args:
        videos_to_process: list of tuples with video parameters
        use_ollama, use_cloud, skip_verification, ollama_model, ollama_base_url: see process_video
        disable_kindle_auto: if True, disable automatic Kindle sending
        prefer_auto_generated: if True, prefer auto-generated transcripts over manual ones
        force_openrouter: if True, force using OpenRouter for transcript processing
        openrouter_model: override the OpenRouter model name
        skip_summarize_shorts: if True, skip LLM summarization for short videos and create watch note
        use_cached_transcript: if True, reuse cached transcripts from .retry_transcripts when available
    """
    total = len(videos_to_process)
    start_time = time.time()
    all_results = []
    failed_count = 0
    # Kindle auto-send counters (per-video immediate sending)
    kindle_sent = 0
    kindle_failed = 0

    # Lazy import flag so we only import kindle utilities if KINDLE_EMAIL is set
    kindle_enabled = bool(os.getenv("KINDLE_EMAIL")) and not disable_kindle_auto
    kindle_module = None

    for idx, (
        video_url,
        video_title,
        published_date,
        channel_name,
        language_code,
        output_language,
        category,
    ) in enumerate(videos_to_process, 1):
        logger.info(
            f"Processing video {idx}/{total}: {video_title} by {channel_name} with URL: {video_url}"
        )
        res = process_video(
            video_url,
            video_title,
            published_date,
            channel_name,
            language_code,
            output_language,
            category,
            use_ollama=use_ollama,
            use_cloud=use_cloud,
            skip_verification=skip_verification,
            ollama_model=ollama_model,
            ollama_base_url=ollama_base_url,
            prefer_auto_generated=prefer_auto_generated,
            force_openrouter=force_openrouter,
            openrouter_model=openrouter_model,
            skip_summarize_shorts=skip_summarize_shorts,
            use_cached_transcript=use_cached_transcript,
        )
        if res:
            all_results.extend(res)
            # Immediately attempt Kindle auto-send for any long notes from this video
            if kindle_enabled:
                try:
                    if kindle_module is None:
                        from yt2md.email import kindle as kindle_module  # type: ignore
                    sent, failed = kindle_module.auto_send_long_notes(res)
                    kindle_sent += sent
                    kindle_failed += failed
                except Exception as e:  # pragma: no cover
                    logger.error(f"Kindle immediate send error: {e}")
        else:
            failed_count += 1
    execution_time = time.time() - start_time
    minutes = int(execution_time // 60)
    seconds = execution_time % 60
    logger.info(f"All videos processed in {minutes} min {seconds:.2f} sec")
    if kindle_enabled and (kindle_sent or kindle_failed):
        logger.info(
            f"Kindle immediate send summary: sent={kindle_sent} failed={kindle_failed}"
        )
    if total > 0 and (failed_count > 0 or use_cached_transcript):
        try:
            pending_retries = get_retry_queue_count()
            if pending_retries > 0:
                logger.info(
                    colored_text(
                        f"Retry queue ({RETRY_QUEUE_FILENAME}): {pending_retries} video(s) pending. "
                        "Run 'yt2md --retry' to reprocess without scanning channels.",
                        colorama.Fore.YELLOW,
                    )
                )
            elif use_cached_transcript:
                logger.info(
                    colored_text(
                        f"Retry queue ({RETRY_QUEUE_FILENAME}) is now empty.",
                        colorama.Fore.GREEN,
                    )
                )
        except Exception as exc:
            logger.debug(f"Could not inspect retry queue count: {exc}")
    return all_results


def process_video(
    video_url,
    video_title,
    published_date,
    author_name,
    language_code,
    output_language,
    category,
    use_ollama=False,
    use_cloud=False,
    skip_verification=False,
    ollama_model=None,
    ollama_base_url=None,
    prefer_auto_generated=False,
    force_openrouter=False,
    openrouter_model=None,
    skip_summarize_shorts=False,
    use_cached_transcript=False,
):
    """
    Process a single video: get transcript, analyze with appropriate LLM based on transcript length, and save to markdown.
    Cloud model names are determined by the configuration in channels.yaml.

    Args:
        video_url: YouTube video URL
        video_title: Title of the video
        published_date: Date when the video was published
        author_name: Channel/author name
        language_code: Language code for the transcript
        output_language: Target language for the output
        category: Video category
        use_ollama: Whether to force using Ollama regardless of transcript length
        use_cloud: Whether to force using cloud services only for processing
        skip_verification: If True, skip checking if video was already processed and don't update index
        ollama_model: Ollama model to use (if None, use environment variable)
        ollama_base_url: Ollama base URL (if None, use environment variable)
        prefer_auto_generated: If True, prefer auto-generated transcripts over manual ones
        force_openrouter: If True, force using OpenRouter for transcript processing
        openrouter_model: Override the OpenRouter model name
        skip_summarize_shorts: If True, skip LLM summarization for short videos and create watch note
        use_cached_transcript: If True, reuse cached transcript from .retry_transcripts when available

    Returns:
        list: Paths to the saved file(s) or None if processing failed
    """
    # Use environment variables / language-aware config if parameters are not provided
    if ollama_model is None:
        ollama_model = resolve_ollama_model(
            output_language=output_language,
            category=category,
        )
    if ollama_base_url is None:
        ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    video_id = extract_video_id(video_url)
    transcript = None

    try:
        saved_files = []

        # Get transcript (reuse cached transcript on retry unless --auto-generated forces fresh fetch)
        is_ig = is_instagram_url(video_url)
        if use_cached_transcript and not prefer_auto_generated:
            cached_transcript = load_cached_transcript(video_id or video_url)
            if cached_transcript:
                transcript = cached_transcript
                logger.info(
                    colored_text(
                        f"Using cached transcript for {video_id or video_url} (skipping extraction)",
                        colorama.Fore.CYAN,
                    )
                )

        if transcript is None:
            if is_ig:
                transcript = get_instagram_transcript(
                    video_url, language_code=language_code, prefer_auto_generated=prefer_auto_generated
                )
            else:
                transcript = get_youtube_transcript(
                    video_url, language_code=language_code, prefer_auto_generated=prefer_auto_generated
                )

        if transcript is None:
            # The error has already been logged in extractor
            logger.error(
                f"Error processing video {video_title}: Transcript extraction failed"
            )
            failure_info = get_last_transcript_failure(video_id)
            if failure_info is not None:
                is_retryable, reason = failure_info
                if is_retryable:
                    is_permanently_indexed = False
                    if video_id:
                        try:
                            is_permanently_indexed = video_id in get_processed_video_ids(
                                skip_verification=False
                            )
                        except Exception:
                            pass
                    if not is_permanently_indexed:
                        enqueue_retry_item(
                            video_url=video_url,
                            video_title=video_title,
                            published_date=published_date,
                            channel_name=author_name,
                            language_code=language_code,
                            output_language=output_language,
                            category=category,
                            stage="transcript",
                            error=reason,
                            transcript=None,
                            video_id=video_id,
                        )
                else:
                    # Permanent transcript failure - evict from retry queue if previously queued
                    remove_retry_item(video_id or video_url)
            return None

        transcript_length = len(transcript.split())
        transcript_char_count = len(transcript.strip())
        logger.info(
            colored_text(
                f"Transcript length: {transcript_length} words ({transcript_char_count} characters)",
                colorama.Fore.CYAN,
            )
        )

        should_skip_shorts_summary = (
            skip_summarize_shorts
            or os.getenv("SKIP_SUMMARIZE_SHORTS", "").lower() in ("true", "1", "yes")
        )

        try:
            min_words_for_summary = int(os.getenv("MIN_WORDS_FOR_SUMMARY", "25"))
        except ValueError:
            min_words_for_summary = 25

        try:
            min_chars_for_summary = int(os.getenv("MIN_CHARS_FOR_SUMMARY", "50"))
        except ValueError:
            min_chars_for_summary = 50

        # For Instagram: if there was no speech detected, the transcript starts with "[Treść opisu posta]:"
        # Unless user explicitly configured SUMMARIZE_POST_CAPTION_WITHOUT_SPEECH=true,
        # we treat Instagram reels without speech as sparse / no speech transcript.
        allow_caption_summary = os.getenv(
            "SUMMARIZE_POST_CAPTION_WITHOUT_SPEECH", "false"
        ).lower() in ("true", "1", "yes")
        is_no_speech_instagram = (
            is_ig
            and not allow_caption_summary
            and transcript.startswith("[Treść opisu posta]:")
        )

        is_too_sparse = (
            transcript_length < min_words_for_summary
            or transcript_char_count < min_chars_for_summary
            or is_no_speech_instagram
        )

        if should_skip_shorts_summary or is_too_sparse:
            length_category = get_transcript_length_category(transcript_length, category)
            if (should_skip_shorts_summary and length_category == "short") or is_too_sparse:
                reason = "Sparse / no speech transcript" if is_too_sparse else "Short video"
                logger.info(
                    colored_text(
                        f"{reason} detected ({transcript_length} words, {transcript_char_count} characters). Adding directly to vault without LLM summarization.",
                        colorama.Fore.YELLOW,
                    )
                )
                platform_label = "Instagram" if is_ig else "YouTube"
                cleaned_transcript = transcript.strip()
                minimal_content = (
                    f"# {video_title}\n\n"
                    f"**Link:** [{video_url}]({video_url})\n\n"
                    f"## Description\n{cleaned_transcript}\n"
                )
                description = f"Short video ({transcript_length} words). Watch directly on {platform_label}."
                saved_file_path = save_to_markdown(
                    video_title,
                    video_url,
                    minimal_content,
                    author_name,
                    published_date,
                    description,
                    category,
                    suffix="Watch",
                    skip_verification=skip_verification,
                )
                if saved_file_path:
                    logger.debug(f"Saved minimal watch note to: {saved_file_path}")
                    saved_files.append(saved_file_path)
                    remove_retry_item(video_id or video_url)

                result = []
                for path in saved_files:
                    result.append({"path": path, "word_count": transcript_length})
                return result

        # Measure execution time for transcript analysis
        start_time = time.time()
        results = analyze_transcript_by_length(
            transcript=transcript,
            ollama_model=ollama_model,
            ollama_base_url=ollama_base_url,
            output_language=output_language,
            category=category,
            force_ollama=use_ollama,
            force_cloud=use_cloud,
            force_openrouter=force_openrouter,
            openrouter_model=openrouter_model,
        )
        execution_time = time.time() - start_time
        minutes = int(execution_time // 60)
        seconds = execution_time % 60
        logger.info(
            colored_text(
                f"Transcript analysis completed in {minutes} min {seconds:.2f} sec",
                colorama.Fore.CYAN,
            )
        )

        # Save cloud LLM result if available
        if "cloud" in results and results["cloud"]:
            cloud_result = results["cloud"]
            refined_text = cloud_result["text"]
            description = cloud_result["description"]
            model_name_for_suffix = cloud_result.get(
                "model_name", "cloud_model"
            )  # Get actual model name

            # Extract model provider for the suffix, or use the model name
            model_provider = cloud_result.get("provider")
            if model_provider:
                model_suffix = model_provider
            elif model_name_for_suffix:
                model_suffix = model_name_for_suffix
            else:
                model_suffix = "cloud"  # Fallback suffix

            # Save cloud LLM result to markdown file
            saved_file_path = save_to_markdown(
                video_title,
                video_url,
                refined_text,
                author_name,
                published_date,
                description,
                category,
                suffix=model_suffix,
                skip_verification=skip_verification,
            )

            if saved_file_path:
                logger.debug(f"Saved cloud LLM result to: {saved_file_path}")
                saved_files.append(saved_file_path)

        # Save Ollama result if available
        if "ollama" in results and results["ollama"]:
            ollama_result = results["ollama"]
            ollama_refined_text = ollama_result["text"]
            ollama_description = ollama_result["description"]
            ollama_model_name_for_suffix = ollama_result.get(
                "model_name", "ollama_model"
            )  
            ollama_suffix = ollama_model_name_for_suffix

            # Save Ollama result to markdown with suffix
            ollama_file_path = save_to_markdown(
                video_title,
                video_url,
                ollama_refined_text,
                author_name,
                published_date,
                ollama_description,
                category,
                suffix=ollama_suffix,
                skip_verification=skip_verification,
            )

            if ollama_file_path:
                logger.debug(f"Saved Ollama result to: {ollama_file_path}")
                saved_files.append(ollama_file_path)

        if not saved_files:
            logger.warning(
                f"No notes saved for video: {video_title} (LLM processing yielded no results). "
                f"Video was NOT added to video index; saving to {RETRY_QUEUE_FILENAME} with cached transcript."
            )
            enqueue_retry_item(
                video_url=video_url,
                video_title=video_title,
                published_date=published_date,
                channel_name=author_name,
                language_code=language_code,
                output_language=output_language,
                category=category,
                stage="llm",
                error="LLM processing yielded no results",
                transcript=transcript,
                video_id=video_id,
            )
        else:
            remove_retry_item(video_id or video_url)

        # Also return approximate word counts for downstream logic (e.g., Kindle auto-send)
        result = []
        for path in saved_files:
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    text = f.read()
                # Remove YAML front matter (between first two ---) to get content word count
                if text.startswith('---'):
                    parts = text.split('---', 2)
                    if len(parts) == 3:
                        text_body = parts[2]
                    else:
                        text_body = text
                else:
                    text_body = text
                words = len(text_body.split())
                logger.debug(f"Word count for saved file: {words} words (file: {os.path.basename(path)})")
            except Exception:
                words = 0
            result.append({'path': path, 'word_count': words})
        return result

    except Exception as e:
        # Log error message without stack trace
        error_msg = str(e).split("!")[0] if "!" in str(e) else str(e)
        logger.error(f"Error processing video {video_title}: {error_msg}")
        if transcript is not None:
            enqueue_retry_item(
                video_url=video_url,
                video_title=video_title,
                published_date=published_date,
                channel_name=author_name,
                language_code=language_code,
                output_language=output_language,
                category=category,
                stage="llm",
                error=error_msg,
                transcript=transcript,
                video_id=video_id,
            )
        return None
