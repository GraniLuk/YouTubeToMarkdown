import argparse


def create_parser():
    """Create the command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Process YouTube videos and create markdown summaries"
    )
    parser.add_argument(
        "--days", type=int, default=3, help="Number of days to look back for videos"
    )
    parser.add_argument(
        "--min-days",
        type=int,
        default=0,
        help="Minimum age of videos in days (useful for date ranges, e.g. --days 150 --min-days 100)",
    )
    parser.add_argument(
        "--category",
        type=str,
        nargs="+",
        action="append",
        help="Category or categories of channels to process (e.g. IT, Fitness, News or Fitness,News)",
    )
    parser.add_argument(
        "--url",
        type=str,
        help="Process a specific YouTube video URL instead of channel videos",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        choices=["en", "pl", "es"],
        help="Language code for the transcript (default: 'en' for English)",
    )
    parser.add_argument(
        "--channel",
        type=str,
        help="Process videos only from a specific channel name within the category",
    )
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Also process transcript with local Ollama LLM",
    )
    parser.add_argument(
        "--cloud",
        action="store_true",
        help="Force using cloud services only for transcript processing",
    )
    parser.add_argument(
        "--skip-verification",
        action="store_true",
        help="Skip checking if video was already processed and don't update index",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=10,
        help="Maximum number of videos to collect per channel (default: 10)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose output (DEBUG level)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress all output except errors (ERROR level)",
    )
    parser.add_argument(
        "--kindle",
        action="store_true",
        help="After generating a note, convert latest markdown to EPUB and email it as attachment",
    )
    parser.add_argument(
        "--auto-generated",
        action="store_true",
        help="Prefer auto-generated transcripts over manual ones (useful when manual subtitles are corrupted)",
    )
    parser.add_argument(
        "--openrouter",
        action="store_true",
        help="Force using OpenRouter for transcript processing (useful for testing different models)",
    )
    parser.add_argument(
        "--openrouter-model",
        type=str,
        help="Override the OpenRouter model to use (e.g., 'meta-llama/llama-4-maverick:free')",
    )
    parser.add_argument(
        "--skip-summarize-shorts",
        action="store_true",
        help="Skip Ollama/LLM summarization for short videos and create a minimal watch note with link instead",
    )
    parser.add_argument(
        "--podcast",
        action="store_true",
        help="Download YouTube video audio, upload to Dropbox, and update podcast RSS feed for AntennaPod",
    )
    parser.add_argument(
        "--retry",
        action="store_true",
        help="Retry previously failed videos saved in retry_queue.json without scanning channels",
    )
    return parser


def parse_categories(category_arg) -> list[str]:
    """Parse and clean category CLI argument(s) into a list of unique category names.

    Supports single categories ('Fitness'), comma-separated strings ('Fitness, News' or 'Fitness,News'),
    space-separated lists (['Fitness', 'News']), and repeated flags ([['Fitness'], ['News']]).
    """
    if not category_arg:
        return []

    raw_items = []

    def _extract(item):
        if isinstance(item, (list, tuple)):
            for sub in item:
                _extract(sub)
        elif item is not None:
            raw_items.append(str(item))

    _extract(category_arg)

    categories = []
    for item in raw_items:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in categories:
                categories.append(cleaned)

    return categories


def parse_args(args=None):
    """Parse command line arguments."""
    parser = create_parser()
    return parser.parse_args(args)


def main():
    """Entry point for the CLI command.
    Parses arguments and delegates to main module for execution.
    """
    from yt2md.main import display_logo, run_main

    # Display the welcome logo
    display_logo()

    args = parse_args()
    run_main(args)
