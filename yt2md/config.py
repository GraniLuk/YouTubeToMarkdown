import os
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
import yaml

from .channel import Channel
from .logger import get_logger

# Load .env if present
_possible_env_paths = [
    os.path.join(os.path.dirname(__file__), ".env"),
    os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"),
]
for _env_p in _possible_env_paths:
    if os.path.exists(_env_p):
        load_dotenv(_env_p)
        break

# Get logger for this module
logger = get_logger("config")

# In-memory cache for configuration
_config_cache = None
_config_last_modified = 0
_cache_max_age = 300  # Maximum age of cache in seconds (5 minutes)

# Cache statistics
_cache_stats = {"hits": 0, "misses": 0, "last_hit": None, "last_miss": None}

DEFAULT_SHORT_MAX_WORDS = 1600
DEFAULT_MEDIUM_MAX_WORDS = 2500

DEFAULT_STRATEGY_BY_LENGTH = {
    "short": {
        "primary": {"provider": "ollama"},
        "fallback": {"provider": "gemini", "model_type": "primary"},
    },
    "medium": {
        "primary": {"provider": "gemini", "model_type": "primary"},
        "fallback": {"provider": "gemini", "model_type": "fallback"},
    },
    "long": {
        "primary": {"provider": "gemini", "model_type": "primary"},
        "fallback": {"provider": "openrouter"},
    },
}


DEFAULT_OLLAMA_MODEL = "gemma4:26b"

_LANGUAGE_ALIASES = {
    "polish": "pl",
    "polski": "pl",
    "pl": "pl",
    "english": "en",
    "angielski": "en",
    "en": "en",
    "german": "de",
    "deutsch": "de",
    "de": "de",
    "spanish": "es",
    "es": "es",
    "french": "fr",
    "fr": "fr",
}


def normalize_language_code(language: str | None) -> str:
    """Normalize a language name or locale code (e.g. 'Polish', 'pl-PL') to a short code like 'pl'."""
    if not language:
        return ""
    cleaned = str(language).strip().lower()
    if cleaned in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[cleaned]
    base = cleaned.replace("_", "-").split("-", 1)[0]
    return _LANGUAGE_ALIASES.get(base, base)


def resolve_ollama_model(
    output_language: str | None = None,
    category: str | None = None,
    explicit_model: str | None = None,
    ollama_config: Dict[str, Any] | None = None,
) -> str:
    """Resolve the Ollama model name, supporting language-specific overrides.

    Resolution priority:
    1. Explicit model override (non-empty explicit_model)
    2. Language-specific env var (e.g. OLLAMA_MODEL_PL for Polish)
    3. Language-specific config in channels.yaml (models_by_language or model_name_<lang>)
    4. General env var (OLLAMA_MODEL)
    5. General config (model_name)
    6. Default fallback model
    """
    if explicit_model not in (None, ""):
        return str(explicit_model)

    cfg = ollama_config if ollama_config is not None else get_llm_model_config("ollama", category)
    lang_code = normalize_language_code(output_language)

    if lang_code:
        env_lang_model = os.getenv(f"OLLAMA_MODEL_{lang_code.upper()}")
        if env_lang_model not in (None, ""):
            return str(env_lang_model)

        models_by_language = cfg.get("models_by_language")
        if isinstance(models_by_language, dict):
            raw_lang = str(output_language).strip().lower() if output_language else ""
            for key, value in models_by_language.items():
                if value in (None, ""):
                    continue
                norm_key = normalize_language_code(str(key))
                if norm_key == lang_code or str(key).strip().lower() == raw_lang:
                    return str(value)

        cfg_lang_model = cfg.get(f"model_name_{lang_code}")
        if cfg_lang_model not in (None, ""):
            return str(cfg_lang_model)

    return _string_setting(
        os.getenv("OLLAMA_MODEL"),
        cfg.get("model_name"),
        default=DEFAULT_OLLAMA_MODEL,
    )


def _string_setting(*values, default: str) -> str:
    """Return the first non-empty string from the provided values."""
    for value in values:
        if value not in (None, ""):
            return str(value)
    return default


def _positive_int_setting(*values, default: int) -> int:
    """Return the first positive integer from the provided values."""
    for value in values:
        if value in (None, ""):
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            return parsed
    return default


def _get_config_path() -> str:
    """Return the path to the channels configuration file."""
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "yt2md/config", "channels.yaml"
    )
    logger.debug(f"Config path: {config_path}")
    return config_path


def _is_cache_valid() -> bool:
    """Check if the cache is still valid based on file modification time and cache age."""
    if _config_cache is None:
        return False

    config_path = _get_config_path()

    try:
        # Check if file was modified after our cache was created
        current_mtime = os.path.getmtime(config_path)
        if current_mtime > _config_last_modified:
            logger.debug("Cache invalid: config file has been modified")
            return False

        # Check if cache has exceeded its maximum age (if max age is enabled)
        if _cache_max_age > 0:
            cache_age = time.time() - _config_last_modified
            if cache_age > _cache_max_age:
                logger.debug(
                    f"Cache invalid: exceeded max age ({cache_age:.1f} > {_cache_max_age} seconds)"
                )
                return False

        return True
    except Exception as e:
        logger.warning(f"Error checking cache validity: {str(e)}")
        return False


def _load_config() -> Dict[str, Any]:
    """Load and return the channels configuration."""
    global _config_cache, _config_last_modified, _cache_stats

    # Return cached config if available and valid
    if _is_cache_valid() and _config_cache is not None:
        # Update cache hit statistics
        _cache_stats["hits"] += 1
        _cache_stats["last_hit"] = time.strftime("%Y-%m-%d %H:%M:%S")
        return _config_cache

    # Update cache miss statistics
    _cache_stats["misses"] += 1
    _cache_stats["last_miss"] = time.strftime("%Y-%m-%d %H:%M:%S")

    config_path = _get_config_path()
    logger.debug(f"Loading configuration from {config_path}")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
            if not config:
                logger.error("Loaded config is empty")
                # Return empty dict instead of raising an error
                return {}

            logger.debug(f"Loaded {len(config)} categories")
            # Cache the loaded configuration and update last modified time
            _config_cache = config
            _config_last_modified = time.time()
            return config
    except Exception as e:
        logger.error(f"Failed to load config: {str(e)}")
        # Return empty dict instead of re-raising the exception
        return {}


def _create_channel(channel_data: Dict[str, Any], category: str) -> Channel:
    """Create a Channel object from raw data."""
    return Channel(
        id=channel_data["id"],
        language_code=channel_data["language_code"],
        output_language=channel_data["output_language"],
        category=category,
        name=channel_data["name"],
        title_filters=channel_data.get("title_filters", []),
        skip_shorts=channel_data.get("skip_shorts", False),
        is_playlist=channel_data.get("is_playlist"),
        platform=channel_data.get("platform", "youtube"),
    )


def load_channels_by_category(category: str) -> List[Channel]:
    """Load channels from the configuration file for a specific category"""
    logger.debug(f"Loading channels for category: {category}")
    config = _load_config()

    if category not in config:
        logger.warning(f"Category '{category}' not found in configuration")
        return []

    channels = [_create_channel(channel, category) for channel in config[category]]
    logger.debug(f"Loaded {len(channels)} channels for category '{category}'")
    return channels


def load_all_channels() -> List[Channel]:
    """Load channels from the configuration file for all categories"""
    logger.info("Loading all channels from configuration")
    config = _load_config()

    all_channels = []
    for category, channels_in_category in config.items():
        # Skip non-list entries (like llm_strategies)
        if not isinstance(channels_in_category, list):
            continue

        logger.debug(
            f"Loading {len(channels_in_category)} channels from category '{category}'"
        )
        for channel in channels_in_category:
            all_channels.append(_create_channel(channel, category))
    logger.info(f"Loaded {len(all_channels)} channels in total")
    return all_channels


def get_category_colors() -> Dict[str, Dict[str, str]]:
    """Load and return the category color configurations with support for colors and styles."""
    config = _load_config()
    category_colors = config.get("category_colors", {})

    # Convert old format to new format for backward compatibility
    processed_colors = {}
    for category, color_config in category_colors.items():
        if isinstance(color_config, str):
            # Old format: just a color string
            processed_colors[category] = {"color": color_config, "style": "NORMAL"}
        elif isinstance(color_config, dict):
            # New format: dict with color and style
            processed_colors[category] = {
                "color": color_config.get("color", "WHITE"),
                "style": color_config.get("style", "NORMAL"),
            }
        else:
            # Fallback
            processed_colors[category] = {"color": "WHITE", "style": "NORMAL"}

    logger.debug(f"Loaded category colors: {processed_colors}")
    return processed_colors


def get_default_model_configs() -> Dict[str, Dict[str, Any]]:
    """Return default model configurations populated from environment variables."""
    return {
        "gemini": {
            "primary_model": _string_setting(
                os.getenv("GEMINI_PRIMARY_MODEL"),
                os.getenv("GEMINI_MODEL"),
                default="gemini-3.6-flash",
            ),
            "fallback_model": _string_setting(
                os.getenv("GEMINI_FALLBACK_MODEL"),
                default="gemini-3.5-flash",
            ),
            "thinking_level": _string_setting(
                os.getenv("GEMINI_THINKING_LEVEL"),
                default="none",
            ),
        },
        "ollama": {
            "model_name": _string_setting(
                os.getenv("OLLAMA_MODEL"),
                default=DEFAULT_OLLAMA_MODEL,
            ),
            "model_name_pl": _string_setting(
                os.getenv("OLLAMA_MODEL_PL"),
                default="",
            ),
            "base_url": _string_setting(
                os.getenv("OLLAMA_BASE_URL"),
                default="http://localhost:11434",
            ),
            "think": _string_setting(
                os.getenv("OLLAMA_THINK"),
                default="false",
            ),
        },
        "openrouter": {
            "model_name": _string_setting(
                os.getenv("OPENROUTER_MODEL"),
                default="nvidia/nemotron-3-ultra-550b-a55b:free",
            ),
            "base_url": _string_setting(
                os.getenv("OPENROUTER_BASE_URL"),
                default="https://openrouter.ai/api/v1/chat/completions",
            ),
        },
        "perplexity": {
            "model_name": _string_setting(
                os.getenv("PERPLEXITY_MODEL"),
                default="sonar-pro",
            ),
            "base_url": _string_setting(
                os.getenv("PERPLEXITY_BASE_URL"),
                default="https://api.perplexity.ai/chat/completions",
            ),
        },
    }


def get_llm_strategy_config(category: str = None) -> Dict[str, Any]:
    """
    Get LLM strategy configuration based on category.

    Args:
        category: The content category to get LLM strategy for (if None, returns default config)

    Returns:
        Dict containing LLM strategy configuration
    """
    config = _load_config()
    strategies_config = config.get("llm_strategies", {})

    # Default fallback strategy
    default_config = {
        "strategy_by_length": {
            k: v.copy() for k, v in DEFAULT_STRATEGY_BY_LENGTH.items()
        },
        "model_configs": get_default_model_configs(),
    }

    # If channels.yaml has default strategies_config, merge it
    if "default" in strategies_config:
        yaml_default = strategies_config["default"]
        if "strategy_by_length" in yaml_default:
            default_config["strategy_by_length"].update(
                yaml_default["strategy_by_length"]
            )
        if "length_thresholds" in yaml_default:
            default_config["length_thresholds"] = yaml_default[
                "length_thresholds"
            ].copy()
        if "model_configs" in yaml_default:
            for m_type, m_cfg in yaml_default["model_configs"].items():
                if m_type in default_config["model_configs"]:
                    default_config["model_configs"][m_type].update(m_cfg)
                else:
                    default_config["model_configs"][m_type] = m_cfg

    # If no category provided or category not found, return default
    if not category or category not in strategies_config:
        return default_config

    # Get category-specific config from YAML if present
    category_config = strategies_config.get(category, {})

    # Deep copy default_config
    merged_config = {
        "strategy_by_length": {
            k: v.copy() for k, v in default_config["strategy_by_length"].items()
        },
        "model_configs": {
            k: v.copy() for k, v in default_config["model_configs"].items()
        },
    }
    if "length_thresholds" in default_config:
        merged_config["length_thresholds"] = default_config["length_thresholds"].copy()

    # Deep merge strategy_by_length
    if "strategy_by_length" in category_config:
        for length_key, length_strategies in category_config[
            "strategy_by_length"
        ].items():
            merged_config["strategy_by_length"][length_key] = length_strategies

    # Merge length_thresholds
    if "length_thresholds" in category_config:
        if "length_thresholds" not in merged_config:
            merged_config["length_thresholds"] = {}
        merged_config["length_thresholds"].update(category_config["length_thresholds"])

    # Deep merge model_configs
    if "model_configs" in category_config:
        for model, model_config in category_config["model_configs"].items():
            if model in merged_config["model_configs"]:
                merged_config["model_configs"][model].update(model_config)
            else:
                merged_config["model_configs"][model] = model_config

    return merged_config


def get_llm_model_config(model_type: str, category: str = None) -> Dict[str, Any]:
    """
    Get configuration for a specific LLM model type based on category.

    Args:
        model_type: Type of the model ('gemini', 'perplexity', 'ollama', 'openrouter')
        category: The content category (if None, uses default config)

    Returns:
        Dict containing model configuration
    """
    strategy_config = get_llm_strategy_config(category)
    model_configs = strategy_config.get("model_configs", {})

    if isinstance(model_configs, dict) and model_type in model_configs:
        return model_configs[model_type]

    # Fallback to default model configs if not in strategy_config
    defaults = get_default_model_configs()
    return defaults.get(model_type, {})


def get_transcript_length_category(transcript_length: int, category: str = None) -> str:
    """
    Determine length category of transcript based on its length and content category.

    Args:
        transcript_length: Length of the transcript in characters
        category: Content category to get thresholds for

    Returns:
        str: 'short', 'medium', or 'long'
    """
    strategy_config = get_llm_strategy_config(category)
    thresholds = strategy_config.get("length_thresholds", {})

    short_max = _positive_int_setting(
        os.getenv("LLM_SHORT_MAX_WORDS"),
        os.getenv("TRANSCRIPT_SHORT_MAX_WORDS"),
        thresholds.get("short_max"),
        default=DEFAULT_SHORT_MAX_WORDS,
    )
    medium_max = _positive_int_setting(
        os.getenv("LLM_MEDIUM_MAX_WORDS"),
        os.getenv("TRANSCRIPT_MEDIUM_MAX_WORDS"),
        thresholds.get("medium_max"),
        default=DEFAULT_MEDIUM_MAX_WORDS,
    )

    if short_max > medium_max:
        logger.warning(
            f"Invalid transcript length thresholds: short_max={short_max} "
            f"is greater than medium_max={medium_max}. Using defaults."
        )
        short_max = DEFAULT_SHORT_MAX_WORDS
        medium_max = DEFAULT_MEDIUM_MAX_WORDS

    if transcript_length <= short_max:
        return "short"
    elif transcript_length <= medium_max:
        return "medium"
    else:
        return "long"


def get_llm_strategy_for_transcript(transcript: str, category: str = None) -> Dict[str, Any]:
    """
    Get recommended LLM strategy based on transcript length and category.

    Args:
        transcript: The transcript text
        category: Content category

    Returns:
        Dict with 'primary' and 'fallback' keys, each containing {'provider': str, 'model_type': str}
        model_type is 'primary' or 'fallback' for gemini, not needed for ollama
    """
    transcript_word_count = len(transcript.split())
    length_category = get_transcript_length_category(transcript_word_count, category)

    strategy_config = get_llm_strategy_config(category)
    length_strategies = strategy_config.get("strategy_by_length", {})

    strategy = length_strategies.get(length_category, {})

    if not strategy:
        logger.warning(
            f"No LLM strategy found for {length_category} transcripts in category {category}"
        )
        strategy = DEFAULT_STRATEGY_BY_LENGTH.get(
            length_category,
            {
                "primary": {
                    "provider": "gemini",
                    "model_type": "primary",
                },
                "fallback": {"provider": "gemini", "model_type": "fallback"},
            },
        )

    return strategy


def reset_config_cache(reset_stats: bool = False) -> None:
    """
    Reset the configuration cache to force reloading from disk on next access.

    Args:
        reset_stats: If True, also reset cache statistics
    """
    global _config_cache, _config_last_modified, _cache_stats
    _config_cache = None
    _config_last_modified = 0

    if reset_stats:
        _cache_stats = {"hits": 0, "misses": 0, "last_hit": None, "last_miss": None}
        logger.debug("Configuration cache and statistics have been reset")
    else:
        logger.debug("Configuration cache has been reset")


def configure_config_cache(max_age_seconds: int = 300) -> None:
    """
    Configure cache parameters.

    Args:
        max_age_seconds: Maximum age of cache in seconds before forced refresh (default: 300s/5min)
                         Set to 0 to disable age-based invalidation.
    """
    global _cache_max_age
    _cache_max_age = max_age_seconds
    logger.debug(f"Config cache max age set to {max_age_seconds} seconds")


def get_config_cache_stats() -> Dict[str, Any]:
    """
    Get statistics about the configuration cache.

    Returns:
        Dict containing cache statistics: hits, misses, hit ratio, last hit time, last miss time
    """
    total = _cache_stats["hits"] + _cache_stats["misses"]
    hit_ratio = _cache_stats["hits"] / total if total > 0 else 0

    return {
        "hits": _cache_stats["hits"],
        "misses": _cache_stats["misses"],
        "hit_ratio": f"{hit_ratio:.2f}",
        "last_hit": _cache_stats["last_hit"],
        "last_miss": _cache_stats["last_miss"],
        "cache_age": time.time() - _config_last_modified
        if _config_last_modified > 0
        else None,
        "max_age": _cache_max_age,
        "is_cached": _config_cache is not None,
    }


def get_category_color_style(category: str) -> str:
    """Get the combined colorama color and style for a specific category.

    Args:
        category: The category name to get color/style for

    Returns:
        str: Combined colorama color and style codes
    """
    import colorama

    category_colors = get_category_colors()
    default_config = category_colors.get(
        "default", {"color": "WHITE", "style": "NORMAL"}
    )

    # Get config for the specific category, fallback to Uncategorized, then default
    color_config = category_colors.get(
        category, category_colors.get("Uncategorized", default_config)
    )

    # Get colorama attributes
    color = getattr(colorama.Fore, color_config["color"].upper(), colorama.Fore.WHITE)
    style = getattr(
        colorama.Style, color_config["style"].upper(), colorama.Style.NORMAL
    )

    return color + style
