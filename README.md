# YouTube to Markdown Converter

![YT2MD Logo](https://img.shields.io/badge/YT2MD-YouTube%20to%20Markdown-red)

YouTube to Markdown (YT2MD) is a powerful command-line tool that transforms YouTube video transcripts into well-structured, beautifully formatted markdown files. It leverages LLM technology to turn raw video transcripts into valuable, organized knowledge repositories.

📝 **Perfect for creating searchable notes from educational content**  
🧠 **Build your personal knowledge base from YouTube videos**  
🔍 **Automatically extract key concepts and structure from video content**  
🌐 **Support for multiple languages and translation**

## Why YT2MD?

YouTube contains vast amounts of valuable information, but video is not easily searchable, referenceable, or storable in knowledge management systems. YT2MD bridges this gap by:

1. **Automating transcript extraction** from YouTube videos
2. **Processing with LLMs** (both cloud and local) to structure raw transcripts
3. **Generating well-formatted markdown** with proper headings, lists, and code blocks
4. **Organizing content by categories and channels** for easy reference
5. **Supporting multiple LLM providers** (Gemini, Perplexity, Ollama) for flexibility

## Key Features

- **Category-Based Organization**: Process videos from specific knowledge categories
- **Channel Management**: Configure and track specific YouTube channels
- **Multiple LLM Support**: Process with cloud services (Gemini, Perplexity) or local models (Ollama)
- **Customizable Output**: Format markdown with language-specific enhancements
- **Video Filtering**: Process videos by date range or title keywords
- **Parallel Comparison**: Generate alternative markdown versions using different LLMs
- **Batch Processing**: Process multiple videos in a single command
- **Kindle Delivery (EPUB)**: One-command send of latest note to Kindle and automatic delivery of long notes over a configurable word threshold

## Installation

1. Clone this repository
2. Install the package in development mode:

```bash
pip install -e .
```

## Usage

After installation, you can use the `yt2md` command from anywhere:

```bash
# Process videos from channels in a category
yt2md --category IT --days 7

# Process videos from multiple categories (comma or space separated)
yt2md --category Fitness, News --days 1 --skip-summarize-shorts

# Process a single video
yt2md --url "https://www.youtube.com/watch?v=..."

# Process videos with Ollama (local LLM)
yt2md --category IT --days 3 --ollama

# Process videos with cloud services only
yt2md --category IT --days 3 --cloud

# Skip verification of already processed videos and don't update index
yt2md --url "https://www.youtube.com/watch?v=..." --skip-verification

# Process videos from a specific channel
yt2md --category IT --channel "Nick Chapsas" --days 7

# Collect more videos per channel (default is 10)
yt2md --category AI --max-videos 30

# Send the latest generated note to Kindle (EPUB auto-conversion)
yt2md --kindle --category IT --days 1

# Process a YouTube playlist for Markdown note generation
yt2md --url "https://www.youtube.com/playlist?list=PLxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

# Podcast Mode: Sync all podcast channels & playlists from channels.yaml to Dropbox RSS
yt2md --podcast

# Podcast Mode: Process a single video ad-hoc
yt2md --podcast --url "https://www.youtube.com/watch?v=..."

# Podcast Mode: Process a full playlist ad-hoc (public, unlisted, or private with cookies.txt)
yt2md --podcast --url "https://www.youtube.com/playlist?list=PLxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

# Podcast Mode: Process a specific podcast playlist/channel by name from channels.yaml
yt2md --podcast --channel "Moja Playlista"

# Retry Mode: Reprocess only failed videos saved in retry_queue.json (skips channel/podcast scanning)
yt2md --retry

# Retry Mode: Go straight to OpenRouter or local Ollama on another machine (e.g. home PC)
yt2md --retry --openrouter
yt2md --retry --ollama
yt2md --retry --category IT
```

### PowerShell Tab Completion

To enable Tab key (`<Tab>`) parameter auto-completion in PowerShell / Windows Terminal, run:

```powershell
.\setup-completion.ps1
```

Then reload your profile by running `. $PROFILE` or opening a new terminal window.

You can also filter videos by title for specific channels by adding `title_filters` to the channel configuration in `channels.yaml`. See the Channel Configuration section below for details.

Make sure to set up your environment variables in a .env file:

- `GEMINI_API_KEY`: API key for Google Gemini
- `GEMINI_PRIMARY_MODEL`: Primary Gemini model (default: `gemini-3.6-flash`)
- `GEMINI_FALLBACK_MODEL`: Fallback Gemini model (default: `gemini-3.5-flash`)
- `GEMINI_THINKING_LEVEL`: Gemini thinking level (default: `none`)
- `OLLAMA_MODEL`: Ollama model name (default: `gemma4:26b`)
- `OLLAMA_BASE_URL`: Ollama API base URL (default: `http://localhost:11434`)
- `OPENROUTER_API_KEY`: API key for OpenRouter (optional fallback; leave blank/unset on restricted networks to fail fast into `retry_queue.json`)
- `OPENROUTER_MODEL`: OpenRouter model name (default: `nvidia/nemotron-3-ultra-550b-a55b:free`)
- `OPENROUTER_BASE_URL`: OpenRouter endpoint URL (default: `https://openrouter.ai/api/v1/chat/completions`)
- `PERPLEXITY_API_KEY`: Perplexity API key (optional fallback)
- `PERPLEXITY_MODEL`: Perplexity model name (default: `sonar-pro`)
- `YOUTUBE_API_KEY`: YouTube Data API key
- `SUMMARIES_PATH`: Output directory for generated markdown summaries
- `GOOGLE_DRIVE_FOLDER_ID`: (optional)
- `LLM_SHORT_MAX_WORDS`: (optional, threshold for "short" transcripts, default: 1600)
- `LLM_MEDIUM_MAX_WORDS`: (optional, threshold for "medium" transcripts, default: 2500)
 
### Retry Logic (LLM Resilience)

Gemini calls automatically retry transient failures (model overload, 503, 429, temporary unavailability) with a fixed internal policy:

- Attempts: 3 total per chunk
- Backoff: exponential with base 1.5 (capped at 12s)
- Jitter: ±25% randomization to reduce contention
- Fallback: If retries still fail with a 429 (rate limit) and Perplexity is configured, the system falls back to Perplexity.

This behavior is intentionally not configurable to keep runtime predictable.

### Retry Queue (`--retry`)

When LLM summarization or a transient transcript extraction fails, `yt2md` automatically records the video metadata in `retry_queue.json` inside `SUMMARIES_PATH` (alongside `video_index.txt`), and caches already-extracted transcripts in `.retry_transcripts/<video_id>.txt`.

This is designed for multi-PC setups synced via OneDrive (e.g., running at work where OpenRouter is blocked and retrying later at home):

- Leave `OPENROUTER_API_KEY` blank/unset on a restricted machine so cloud fallback fails fast into `retry_queue.json`.
- Run `yt2md --retry` (optionally with `--openrouter`, `--ollama`, `--category`, `--channel`, or `--kindle`) on another machine to process **only** the failed videos without scanning channels or podcasts.
- Cached transcripts are reused automatically on `--retry` (pass `--auto-generated` to force re-fetching). Once a video succeeds, both its queue entry and cached transcript are removed immediately.

### Using Ollama

To use [Ollama](https://ollama.ai/) (local LLM) for processing videos:

1. Install Ollama on your system from [ollama.ai](https://ollama.ai/)
2. Add the following environment variables to your .env file:

   ```text
   OLLAMA_MODEL=gemma3:4b  # or any model you have pulled
   OLLAMA_BASE_URL=http://localhost:11434  # default, change if running on another host/port
   OLLAMA_NUM_CTX=12288  # optional, per-machine context window
   ```

   Optional per-machine tuning:

   | Variable | Description | Default |
   |----------|-------------|---------|
   | `OLLAMA_NUM_CTX` | Context window sent to Ollama as `num_ctx` | 8192 |
   | `OLLAMA_CHUNK_TOKENS` | Fixed transcript chunk budget; unset to auto-calculate from `OLLAMA_NUM_CTX` | auto |
   | `OLLAMA_PREVIOUS_CONTEXT_TOKENS` | Tail of previous formatted output included for continuity | 700 |
   | `OLLAMA_OVERLAP_TOKENS` | Tail of previous transcript chunk included for continuity | 220 |
   | `OLLAMA_RESPONSE_RESERVE_TOKENS` | Tokens reserved for model output while auto-sizing chunks | auto |
   | `OLLAMA_CONTEXT_RESERVE_TOKENS` | Tokens reserved for continuity context while auto-sizing chunks | auto |
   | `OLLAMA_SAFETY_RESERVE_TOKENS` | Extra context safety margin while auto-sizing chunks | auto |
   | `OLLAMA_MIN_CHUNK_TOKENS` | Minimum auto-calculated chunk size | auto |
   | `OLLAMA_MAX_CHUNK_TOKENS` | Maximum auto-calculated chunk size | auto |
   | `OLLAMA_CHUNKING_STRATEGY` | Chunking strategy: `token` or `word` | token |
   | `OLLAMA_TEMPERATURE` | Ollama generation temperature | 1.0 |
   | `OLLAMA_TOP_P` | Ollama nucleus sampling value | 0.95 |
   | `OLLAMA_TOP_K` | Ollama top-k sampling value | 64 |
   | `OLLAMA_MAX_RETRIES` | Retry attempts for local Ollama API calls | 3 |
   | `OLLAMA_RETRY_DELAY_SECONDS` | Base retry delay for local Ollama API calls | 2 |
   | `OLLAMA_SYSTEM_PROMPT` | Override the local model system prompt | built in |

   Suggested starting point for a 32 GB RAM / 4 GB VRAM machine:

   ```text
   OLLAMA_MODEL=gemma4:12b
   OLLAMA_NUM_CTX=12288
   OLLAMA_PREVIOUS_CONTEXT_TOKENS=700
   OLLAMA_OVERLAP_TOKENS=220
   # Leave OLLAMA_CHUNK_TOKENS unset so chunks are auto-sized.
   ```

3. Run the tool with the `--ollama` flag:

   ```bash
   yt2md --url "https://www.youtube.com/watch?v=..." --ollama
   ```

This will process the video with both cloud and local LLMs, generating two separate markdown files for comparison. Each file will be suffixed with the model name used (e.g., "Title_gemini.md" and "Title_gemma3.md").

### Using Cloud Services Only

Use the `--cloud` flag when you want to:

- Force using only cloud services (Gemini or Perplexity) regardless of transcript length
- Skip local LLM processing completely, even for short transcripts

```bash
yt2md --url "https://www.youtube.com/watch?v=..." --cloud
```

This parameter takes precedence over the `--ollama` parameter, so if both are specified, only cloud processing will be used.

### Skip Verification

Use the `--skip-verification` flag when you want to:

- Process a video that has already been processed before
- Skip adding entries to the video index file
- Generate multiple summaries of the same video with different parameters

```bash
yt2md --url "https://www.youtube.com/watch?v=..." --skip-verification
```

### Fetching More Videos

By default, the tool collects up to 10 videos per channel. To retrieve more videos:

```bash
yt2md --category IT --max-videos 30
```

The tool automatically paginates through all available YouTube API results until it reaches the maximum number of videos specified by `--max-videos` or until all available videos within the specified time frame have been retrieved.

## Channel Configuration

The `channels.yaml` file in the `config` directory organizes YouTube channels into categories. Each channel entry requires:

- `id`: The YouTube channel ID (found in channel URL)
- `name`: Display name for the channel
- `language_code`: Source language code (e.g., 'en' for English, 'pl' for Polish)
- `output_language`: Target language for the output

Optional configuration:

- `title_filters`: List of strings to filter videos by title (only process videos containing at least one of these strings)
- `skip_shorts`: Set to `true` to ignore YouTube Shorts (videos up to ~75 seconds) for that channel

Example configuration:

```yaml
IT:
  - id: UCrkPsvLGln62OMZRO6K-llg
    name: Nick Chapsas
    language_code: en
    output_language: English
    
AI:
  - id: UCWTpgi3bE5gIVfhEys-T12A
    name: Mike Tomala
    language_code: pl
    output_language: Polish
    
  # Example with title filters - only process videos with "AI", "GPT", or "LLM" in title
  - id: UCnz-ZXXER4jOvuED5trXfEA
    name: TechLead
    language_code: en
    output_language: English
    title_filters:
      - "AI"
      - "GPT"
      - "LLM"
    skip_shorts: true
```

## How It Works

YT2MD operates through a series of optimized steps:

1. **Video Collection**: Based on channels, categories, and date ranges
2. **Transcript Extraction**: Fetches transcripts via YouTube API
3. **LLM Strategy Selection**: Chooses the best LLM based on transcript length and language
4. **Content Processing**:
   - Chunks long transcripts to optimize processing
   - Applies different prompts based on content category
   - Enhances structure while preserving all important information
5. **Metadata Enrichment**: Adds YAML frontmatter with video details
6. **Storage & Organization**: Files are saved with proper naming and categorization

Processing typically takes 1-3 minutes per video, depending on transcript length and LLM selection.

```text
YouTube Video → Transcript → LLM Processing → Structured Markdown → Knowledge Base
```

## Output Format

YT2MD generates markdown files with:

- **YAML Frontmatter**: Title, source URL, author, publish date, description, category
- **Well-Structured Content**:
  - Proper headings and subheadings
  - Bulleted and numbered lists
  - Code blocks with syntax highlighting
  - Emphasis on important concepts
  - Category-specific formatting (e.g., code examples for IT videos)

Example output (example):

```markdown
---
title: "Understanding Distributed Systems"
source: https://www.youtube.com/watch?v=example
author: "[[Nick Chapsas]]"
published: 2025-05-15
created: 2025-05-21
description: A comprehensive overview of distributed systems concepts and patterns
category: IT
length: 4230
tags: ["#Summaries/ToRead"]
---

# Understanding Distributed Systems

## Introduction to Distributed Computing

The speaker begins by explaining the fundamental principles that govern distributed systems:

- **Scalability**: Ability to handle growing amounts of work
- **Reliability**: Consistency of operations over time
- **Availability**: System uptime and accessibility

### CAP Theorem Explained

The CAP theorem states that distributed systems can only guarantee two out of three properties:

1. **Consistency**: All nodes see the same data at the same time
2. **Availability**: The system remains operational even with node failures
3. **Partition tolerance**: The system continues to operate despite network failures

## Implementation Patterns

...
```

## Use Cases

YT2MD is ideal for:

- **Personal Knowledge Management**: Create searchable notes from educational YouTube content
- **Research**: Extract structured information from video interviews and presentations
- **Content Creation**: Transform video content into article drafts or blog posts
- **Learning**: Convert technical talks into study materials
- **Documentation**: Create reference materials from tutorial videos
- **Multilingual Learning**: Process and translate content from other languages

## Advanced Configuration

YT2MD offers several configuration options for power users:

### LLM Strategy & Model Configuration

The tool intelligently selects different LLM providers based on transcript length and category:
- **Short transcripts** (<= `LLM_SHORT_MAX_WORDS`): Processed with local Ollama, falling back to Gemini Primary.
- **Medium transcripts** (<= `LLM_MEDIUM_MAX_WORDS`): Processed with Gemini Primary, falling back to Gemini Fallback.
- **Long transcripts** (> `LLM_MEDIUM_MAX_WORDS`): Processed with Gemini Primary, falling back to OpenRouter.

All model definitions and parameters are configured in your `.env` file:

```text
# Gemini
GEMINI_PRIMARY_MODEL=gemini-3.6-flash
GEMINI_FALLBACK_MODEL=gemini-3.5-flash
GEMINI_THINKING_LEVEL=none

# Ollama
OLLAMA_MODEL=gemma4:26b
OLLAMA_BASE_URL=http://localhost:11434

# OpenRouter
OPENROUTER_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1/chat/completions

# Length thresholds (word counts)
LLM_SHORT_MAX_WORDS=1600
LLM_MEDIUM_MAX_WORDS=2500
```

Transcripts at or below `LLM_SHORT_MAX_WORDS` are routed as `short`; transcripts at or below `LLM_MEDIUM_MAX_WORDS` are routed as `medium`; anything larger is routed as `long`.

### Customizing Prompts

The system uses different prompts based on content category to optimize formatting. For example:

- IT videos get special treatment for code examples
- Crypto videos receive enhanced chart and price level formatting

## Kindle Delivery

YT2MD can deliver your processed notes directly to your Kindle in EPUB format.

### Quick Send (latest note)

Use the `--kindle` flag. After processing, the most recently modified markdown file in `SUMMARIES_PATH` is converted to EPUB and emailed to your Kindle address.

```bash
yt2md --category IT --days 1 --kindle
```

### Automatic Long Note Delivery

Any generated note whose content (excluding YAML frontmatter) exceeds a configurable word threshold is auto-sent during the same run.

Environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `KINDLE_EMAIL` | Your approved Kindle Personal Document email | (required) |
| `KINDLE_MIN_WORDS` | Word count threshold for auto-send | 2000 |

Add to `.env`:

```text
KINDLE_EMAIL=yourname@kindle.com
KINDLE_MIN_WORDS=2500  # optional override
```

### How Kindle Delivery Works

1. Each saved markdown file is post-processed to compute a content word count.
2. Files meeting or exceeding `KINDLE_MIN_WORDS` are converted to EPUB with Pandoc.
3. EPUBs are emailed using the existing SMTP configuration.

### Troubleshooting

- Ensure the sender (EMAIL_ADDRESS) is approved in Amazon's "Approved Personal Document Email List".
- Extremely long filenames may occasionally cause Kindle delivery delays—try shortening if issues occur.
- Confirm `pandoc` is installed and on PATH (`pandoc --version`).
- Set `KINDLE_EMAIL` only (no commas); multiple recipients aren't supported for Kindle delivery.

### Manual Test Script

You can also run the provided helper to test a single file (already added):

```bash
python kindle_test_send.py "path/to/file.md"
```

### Performance Optimization

For long videos, the tool automatically splits transcripts into manageable chunks and processes them sequentially, maintaining context between segments.

## Roadmap

Upcoming features:

- Automatic image generation for key concepts
- Direct integration with note-taking apps (Obsidian, Logseq)
- Browser extension for one-click processing
- Support for automatic diagram generation
- Batch scheduling and automatic processing

## Contributing

Contributions are welcome! Feel free to submit issues or pull requests.

## License

MIT
