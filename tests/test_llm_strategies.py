"""
Tests for the LLM strategies module.
"""

import os
import unittest
from unittest.mock import MagicMock, patch

from google.genai import types

from yt2md.llm_strategies import GeminiStrategy, LLMStrategy, OllamaStrategy


class TestLLMStrategy(unittest.TestCase):
    """Test cases for the LLMStrategy class."""

    def test_process_model_response_with_description_first_chunk(self):
        """Test processing a response with a description line in the first chunk."""
        text = (
            "DESCRIPTION: This is a test description\nSome content here\nMore content"
        )
        processed_text, description = LLMStrategy.process_model_response(
            text, is_first_chunk=True
        )

        self.assertEqual(description, "This is a test description")
        self.assertEqual(processed_text, "Some content here\nMore content")

    def test_process_model_response_without_description_first_chunk(self):
        """Test processing a response without a description line in the first chunk."""
        text = "Some content here\nMore content"
        processed_text, description = LLMStrategy.process_model_response(
            text, is_first_chunk=True
        )

        self.assertEqual(description, "")
        self.assertEqual(processed_text, text)

    def test_process_model_response_opis_description(self):
        """Test processing a response with 'OPIS:' prefix for description."""
        text = "OPIS: This is a test description in Polish\nSome content here\nMore content"
        processed_text, description = LLMStrategy.process_model_response(
            text, is_first_chunk=True
        )

        self.assertEqual(description, "This is a test description in Polish")
        self.assertEqual(processed_text, "Some content here\nMore content")

    def test_process_model_response_not_first_chunk(self):
        """Test processing a response that is not the first chunk (no description extraction)."""
        text = "DESCRIPTION: This should be ignored\nSome content here\nMore content"
        processed_text, description = LLMStrategy.process_model_response(
            text, is_first_chunk=False
        )

        self.assertEqual(description, "")
        self.assertEqual(processed_text, text)

    def test_process_model_response_empty_text(self):
        """Test processing an empty response."""
        text = ""
        processed_text, description = LLMStrategy.process_model_response(
            text, is_first_chunk=True
        )

        self.assertEqual(description, "")
        self.assertEqual(processed_text, "")

    def test_process_model_response_multiline_before_description(self):
        """Test processing a response with content before the description line."""
        text = "Some header\nAnother line\nDESCRIPTION: This is a description\nActual content starts here"
        processed_text, description = LLMStrategy.process_model_response(
            text, is_first_chunk=True
        )

        self.assertEqual(description, "This is a description")
        self.assertEqual(processed_text, "Actual content starts here")


class TestOllamaStrategy(unittest.TestCase):
    """Test cases for Ollama-specific request and context behavior."""

    @staticmethod
    def _mock_ollama_response(content: str, status_code: int = 200, text: str = ""):
        response = MagicMock()
        response.status_code = status_code
        response.text = text
        response.json.return_value = {"message": {"role": "assistant", "content": content}}
        response.raise_for_status = MagicMock()
        return response

    def test_ollama_uses_chat_endpoint_with_num_ctx_and_think_false_by_default(self):
        """Ollama payload should call /api/chat, include num_ctx, messages, and think=False by default."""
        with patch.dict(os.environ, {"OLLAMA_NUM_CTX": "4096"}, clear=True):
            with patch("yt2md.llm_strategies.get_llm_model_config", return_value={}):
                with patch("yt2md.llm_strategies.requests.post") as mock_post:
                    mock_post.return_value = self._mock_ollama_response(
                        "DESCRIPTION: Demo\nProcessed content"
                    )

                    strategy = OllamaStrategy()
                    text, description = strategy.analyze_transcript(
                        "short transcript",
                        model_name="gemma4:12b",
                        base_url="http://localhost:11434",
                        output_language="Polish",
                        category="Fitness",
                        max_retries=1,
                    )

        self.assertEqual(text, "Processed content")
        self.assertEqual(description, "Demo")

        called_url = mock_post.call_args[0][0]
        self.assertEqual(called_url, "http://localhost:11434/api/chat")

        payload = mock_post.call_args[1]["json"]
        self.assertEqual(payload["options"]["num_ctx"], 4096)
        self.assertEqual(payload["options"]["temperature"], 0.3)
        self.assertIs(payload["think"], False)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertIn(
            "Return only the requested Markdown output", payload["messages"][0]["content"]
        )
        self.assertEqual(payload["messages"][1]["role"], "user")
        self.assertIn("short transcript", payload["messages"][1]["content"])

    def test_ollama_think_option_configuration(self):
        """Verify OLLAMA_THINK supports true, false, level strings, and none (omit)."""
        cases = [
            ("true", True),
            ("false", False),
            ("low", "low"),
            ("none", None),
        ]
        for env_val, expected in cases:
            with self.subTest(OLLAMA_THINK=env_val):
                with patch.dict(os.environ, {"OLLAMA_THINK": env_val}, clear=True):
                    with patch("yt2md.llm_strategies.get_llm_model_config", return_value={}):
                        with patch("yt2md.llm_strategies.requests.post") as mock_post:
                            mock_post.return_value = self._mock_ollama_response(
                                "DESCRIPTION: Demo\nBody"
                            )
                            strategy = OllamaStrategy()
                            strategy.analyze_transcript(
                                "short transcript",
                                model_name="gemma4:12b",
                                base_url="http://localhost:11434",
                                max_retries=1,
                            )
                payload = mock_post.call_args[1]["json"]
                if expected is None:
                    self.assertNotIn("think", payload)
                else:
                    self.assertEqual(payload["think"], expected)

    def test_ollama_retries_without_think_when_model_does_not_support_thinking(self):
        """If Ollama returns 400 'does not support thinking', retry without `think` and remember it."""
        unsupported_resp = self._mock_ollama_response(
            "", status_code=400, text='{"error":"registry.ollama.ai/library/model does not support thinking"}'
        )
        ok_resp_1 = self._mock_ollama_response("DESCRIPTION: Demo\nFirst chunk")
        ok_resp_2 = self._mock_ollama_response("Second chunk")

        transcript = (
            "Alpha beta gamma delta epsilon zeta eta theta. "
            "Iota kappa lambda mu nu xi omicron pi. "
            "Rho sigma tau upsilon phi chi psi omega."
        )
        with patch.dict(os.environ, {}, clear=True):
            with patch("yt2md.llm_strategies.get_llm_model_config", return_value={}):
                with patch("yt2md.llm_strategies.requests.post") as mock_post:
                    mock_post.side_effect = [unsupported_resp, ok_resp_1, ok_resp_2, ok_resp_2]

                    strategy = OllamaStrategy()
                    text, desc = strategy.analyze_transcript(
                        transcript,
                        model_name="SpeakLeash/bielik-11b-v3.2-instruct",
                        base_url="http://localhost:11434",
                        output_language="Polish",
                        max_retries=1,
                        num_ctx=4096,
                        chunk_size=20,
                    )

        self.assertEqual(desc, "Demo")
        self.assertIn("First chunk", text)
        # First call had think=False, retry call omitted think, and later chunks also omitted think
        self.assertIn("think", mock_post.call_args_list[0][1]["json"])
        self.assertNotIn("think", mock_post.call_args_list[1][1]["json"])
        self.assertNotIn("think", mock_post.call_args_list[2][1]["json"])

    def test_ollama_selects_model_by_language(self):
        """OLLAMA_MODEL_PL should be used for Polish and OLLAMA_MODEL for other languages."""
        env = {
            "OLLAMA_MODEL": "gemma4:12b",
            "OLLAMA_MODEL_PL": "SpeakLeash/bielik-11b-v3.2-instruct",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch("yt2md.llm_strategies.get_llm_model_config", return_value={}):
                with patch("yt2md.llm_strategies.requests.post") as mock_post:
                    mock_post.return_value = self._mock_ollama_response(
                        "DESCRIPTION: Demo\nBody"
                    )
                    strategy = OllamaStrategy()
                    strategy.analyze_transcript(
                        "tekst po polsku",
                        output_language="Polish",
                        base_url="http://localhost:11434",
                        max_retries=1,
                    )
                    pl_payload = mock_post.call_args[1]["json"]

                    strategy.analyze_transcript(
                        "text in english",
                        output_language="English",
                        base_url="http://localhost:11434",
                        max_retries=1,
                    )
                    en_payload = mock_post.call_args[1]["json"]

        self.assertEqual(pl_payload["model"], "SpeakLeash/bielik-11b-v3.2-instruct")
        self.assertEqual(en_payload["model"], "gemma4:12b")

    def test_ollama_env_overrides_config_for_machine_tuning(self):
        """Machine-specific env values should beat shared config defaults."""
        env = {
            "OLLAMA_NUM_CTX": "6144",
            "OLLAMA_CHUNK_TOKENS": "20",
            "OLLAMA_PREVIOUS_CONTEXT_TOKENS": "8",
            "OLLAMA_OVERLAP_TOKENS": "8",
            "OLLAMA_TEMPERATURE": "0.2",
            "OLLAMA_TOP_P": "0.8",
            "OLLAMA_TOP_K": "32",
            "OLLAMA_SYSTEM_PROMPT": "local machine system prompt",
            "OLLAMA_MAX_RETRIES": "1",
        }
        config = {
            "num_ctx": 8192,
            "chunk_tokens": 5000,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "system_prompt": "shared config system prompt",
        }
        transcript = (
            "Alpha beta gamma delta epsilon zeta eta theta. "
            "Iota kappa lambda mu nu xi omicron pi. "
            "Rho sigma tau upsilon phi chi psi omega."
        )

        with patch.dict(os.environ, env, clear=True):
            with patch("yt2md.llm_strategies.get_llm_model_config", return_value=config):
                with patch("yt2md.llm_strategies.requests.post") as mock_post:
                    mock_post.side_effect = [
                        self._mock_ollama_response("DESCRIPTION: Demo\nFirst"),
                        self._mock_ollama_response("Second"),
                        self._mock_ollama_response("Third"),
                    ]

                    strategy = OllamaStrategy()
                    strategy.analyze_transcript(
                        transcript,
                        model_name="gemma4:12b",
                        base_url="http://localhost:11434",
                        output_language="Polish",
                        category="Fitness",
                    )

        self.assertGreater(mock_post.call_count, 1)
        payload = mock_post.call_args_list[0][1]["json"]
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][0]["content"], "local machine system prompt")
        self.assertEqual(payload["options"]["num_ctx"], 6144)
        self.assertEqual(payload["options"]["temperature"], 0.2)
        self.assertEqual(payload["options"]["top_p"], 0.8)
        self.assertEqual(payload["options"]["top_k"], 32)

    def test_ollama_continuation_context_is_bounded(self):
        """Later chunks should not receive the full previous response."""
        transcript = (
            "Alpha beta gamma delta epsilon zeta eta theta. "
            "Iota kappa lambda mu nu xi omicron pi. "
            "Rho sigma tau upsilon phi chi psi omega. "
            "Training nutrition sleep recovery mobility strength."
        )
        first_response = (
            "DESCRIPTION: Demo\n"
            "first-response-start "
            + " ".join(f"context{i}" for i in range(60))
            + " first-response-tail"
        )
        responses = [
            self._mock_ollama_response(first_response),
            self._mock_ollama_response("second chunk output"),
            self._mock_ollama_response("third chunk output"),
            self._mock_ollama_response("fourth chunk output"),
        ]

        with patch.dict(os.environ, {}, clear=True):
            with patch("yt2md.llm_strategies.get_llm_model_config", return_value={}):
                with patch("yt2md.llm_strategies.requests.post") as mock_post:
                    mock_post.side_effect = responses

                    strategy = OllamaStrategy()
                    strategy.analyze_transcript(
                        transcript,
                        model_name="gemma4:12b",
                        base_url="http://localhost:11434",
                        output_language="Polish",
                        category="Fitness",
                        max_retries=1,
                        num_ctx=4096,
                        chunk_size=20,
                        previous_context_tokens=8,
                        overlap_tokens=8,
                    )

        self.assertGreater(mock_post.call_count, 1)
        second_payload = mock_post.call_args_list[1][1]["json"]
        second_prompt = second_payload["messages"][1]["content"]

        self.assertIn("Recent formatted output context", second_prompt)
        self.assertIn("Immediate previous transcript tail", second_prompt)
        self.assertNotIn("first-response-start", second_prompt)
        self.assertIn("first-response-tail", second_prompt)


class TestGeminiStrategy(unittest.TestCase):
    """Test cases for Gemini chunking, continuation context, thinking config, and logging."""

    @staticmethod
    def _mock_gemini_response(
        text: str,
        prompt_tokens: int | None = None,
        output_tokens: int | None = None,
        thoughts_tokens: int | None = None,
    ):
        response = MagicMock()
        response.text = text
        if any(v is not None for v in (prompt_tokens, output_tokens, thoughts_tokens)):
            usage = MagicMock()
            usage.prompt_token_count = prompt_tokens
            usage.candidates_token_count = output_tokens
            usage.thoughts_token_count = thoughts_tokens
            response.usage_metadata = usage
        else:
            response.usage_metadata = None
        return response

    def test_gemini_single_chunk_for_8300_word_transcript_by_default(self):
        """An ~8,300-word transcript should be processed in a single Gemini call by default."""
        transcript = " ".join(["slowo"] * 8300)
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = self._mock_gemini_response(
            "DESCRIPTION: Podsumowanie\n# Wynik\nTreść",
            prompt_tokens=15000,
            output_tokens=10500,
            thoughts_tokens=200,
        )

        with patch.dict(os.environ, {}, clear=True):
            with patch("yt2md.llm_strategies.get_llm_model_config", return_value={}):
                with patch("google.genai.Client", return_value=mock_client):
                    strategy = GeminiStrategy()
                    text, desc = strategy.analyze_transcript(
                        transcript,
                        api_key="test-key",
                        model_name="gemini-helium",
                        output_language="Polish",
                        category="Fitness",
                    )

        self.assertEqual(mock_client.models.generate_content.call_count, 1)
        self.assertEqual(desc, "Podsumowanie")
        self.assertIn("# Wynik", text)

    def test_gemini_env_overrides_chunk_budget_and_max_output_tokens(self):
        """Gemini strategy should honor GEMINI_CHUNK_TOKENS and GEMINI_MAX_OUTPUT_TOKENS."""
        transcript = " ".join(
            f"Sentence {i} covers player stats and match analysis." for i in range(30)
        )
        env = {
            "GEMINI_CHUNK_TOKENS": "80",
            "GEMINI_MAX_OUTPUT_TOKENS": "32000",
            "GEMINI_PREVIOUS_CONTEXT_TOKENS": "10",
            "GEMINI_OVERLAP_TOKENS": "10",
        }
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            self._mock_gemini_response("DESCRIPTION: Desc\nChunk 1 start " + " ".join(f"mid{i}" for i in range(40)) + " chunk1-end"),
            self._mock_gemini_response("Chunk 2 body"),
            self._mock_gemini_response("Chunk 3 body"),
            self._mock_gemini_response("Chunk 4 body"),
            self._mock_gemini_response("Chunk 5 body"),
            self._mock_gemini_response("Chunk 6 body"),
        ]

        with patch.dict(os.environ, env, clear=True):
            with patch("yt2md.llm_strategies.get_llm_model_config", return_value={}):
                with patch("google.genai.Client", return_value=mock_client):
                    strategy = GeminiStrategy()
                    strategy.analyze_transcript(
                        transcript,
                        api_key="test-key",
                        model_name="gemini-helium",
                        output_language="Polish",
                        category="Fitness",
                    )

        self.assertGreater(mock_client.models.generate_content.call_count, 1)
        first_call = mock_client.models.generate_content.call_args_list[0].kwargs
        second_call = mock_client.models.generate_content.call_args_list[1].kwargs

        self.assertEqual(first_call["config"].max_output_tokens, 32000)
        self.assertIn("Recent formatted output context", second_call["contents"])
        self.assertIn("Immediate previous transcript tail", second_call["contents"])
        self.assertIn("chunk1-end", second_call["contents"])
        self.assertNotIn("Chunk 1 start", second_call["contents"])

    def test_gemini_thinking_level_low_off_and_none(self):
        """Verify thinking_level mapping: low -> LOW, off -> budget=0, none -> omitted."""
        cases = [
            ("low", lambda cfg: cfg.thinking_config is not None and cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW),
            ("off", lambda cfg: cfg.thinking_config is not None and cfg.thinking_config.thinking_budget == 0),
            ("none", lambda cfg: cfg.thinking_config is None),
        ]

        for level_value, check in cases:
            with self.subTest(thinking_level=level_value):
                mock_client = MagicMock()
                mock_client.models.generate_content.return_value = (
                    self._mock_gemini_response("DESCRIPTION: D\nBody")
                )
                with patch.dict(
                    os.environ, {"GEMINI_THINKING_LEVEL": level_value}, clear=True
                ):
                    with patch(
                        "yt2md.llm_strategies.get_llm_model_config", return_value={}
                    ):
                        with patch("google.genai.Client", return_value=mock_client):
                            strategy = GeminiStrategy()
                            strategy.analyze_transcript(
                                "Short transcript text.",
                                api_key="test-key",
                                model_name="gemini-helium",
                            )
                sent_cfg = mock_client.models.generate_content.call_args.kwargs["config"]
                self.assertTrue(check(sent_cfg), f"Unexpected thinking_config for {level_value}: {sent_cfg.thinking_config}")

    def test_gemini_logs_plan_and_usage_metadata(self):
        """Gemini strategy should log chunk count plan and response token usage."""
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = self._mock_gemini_response(
            "DESCRIPTION: D\nBody",
            prompt_tokens=1234,
            output_tokens=567,
            thoughts_tokens=89,
        )

        with patch.dict(os.environ, {"GEMINI_THINKING_LEVEL": "low"}, clear=True):
            with patch("yt2md.llm_strategies.get_llm_model_config", return_value={}):
                with patch("google.genai.Client", return_value=mock_client):
                    with patch("yt2md.llm_strategies.logger") as mock_logger:
                        strategy = GeminiStrategy()
                        strategy.analyze_transcript(
                            "Short transcript text.",
                            api_key="test-key",
                            model_name="gemini-helium",
                        )

        info_messages = [
            call.args[0] for call in mock_logger.info.call_args_list if call.args
        ]
        self.assertTrue(
            any("chunks=1" in msg and "thinking=low" in msg for msg in info_messages),
            f"Expected processing plan log in {info_messages}",
        )
        self.assertTrue(
            any("in=1234, out=567, thoughts=89" in msg for msg in info_messages),
            f"Expected usage metadata log in {info_messages}",
        )


class TestConfigEnvResolution(unittest.TestCase):
    """Test LLM model configuration resolution from environment variables."""

    def test_gemini_config_reads_env(self):
        """Gemini configuration should prioritize environment variables."""
        from yt2md.config import get_llm_model_config

        env = {
            "GEMINI_PRIMARY_MODEL": "gemini-custom-primary",
            "GEMINI_FALLBACK_MODEL": "gemini-custom-fallback",
            "GEMINI_THINKING_LEVEL": "high",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch("yt2md.config._load_config", return_value={}):
                config = get_llm_model_config("gemini")
                self.assertEqual(config["primary_model"], "gemini-custom-primary")
                self.assertEqual(config["fallback_model"], "gemini-custom-fallback")
                self.assertEqual(config["thinking_level"], "high")

    def test_gemini_config_defaults(self):
        """Gemini configuration should fall back to standard defaults."""
        from yt2md.config import get_llm_model_config

        with patch.dict(os.environ, {}, clear=True):
            with patch("yt2md.config._load_config", return_value={}):
                config = get_llm_model_config("gemini")
                self.assertEqual(config["primary_model"], "gemini-3.6-flash")
                self.assertEqual(config["fallback_model"], "gemini-3.5-flash")
                self.assertEqual(config["thinking_level"], "none")

    def test_openrouter_config_reads_env(self):
        """OpenRouter configuration should prioritize environment variables."""
        from yt2md.config import get_llm_model_config

        env = {
            "OPENROUTER_MODEL": "custom/model:free",
            "OPENROUTER_BASE_URL": "https://custom.openrouter.ai/v1",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch("yt2md.config._load_config", return_value={}):
                config = get_llm_model_config("openrouter")
                self.assertEqual(config["model_name"], "custom/model:free")
                self.assertEqual(config["base_url"], "https://custom.openrouter.ai/v1")

    def test_strategy_by_length_defaults_without_yaml_config(self):
        """Default strategy by length should be provided even when channels.yaml has no llm_strategies."""
        from yt2md.config import get_llm_strategy_for_transcript

        with patch.dict(os.environ, {}, clear=True):
            with patch("yt2md.config._load_config", return_value={}):
                short_strategy = get_llm_strategy_for_transcript("short text", "IT")
                self.assertEqual(short_strategy["primary"]["provider"], "ollama")
                self.assertEqual(short_strategy["fallback"]["provider"], "gemini")

                medium_words = " ".join(["word"] * 2000)
                med_strategy = get_llm_strategy_for_transcript(medium_words, "IT")
                self.assertEqual(med_strategy["primary"]["provider"], "gemini")
                self.assertEqual(med_strategy["fallback"]["provider"], "gemini")

                long_words = " ".join(["word"] * 3000)
                long_strategy = get_llm_strategy_for_transcript(long_words, "IT")
                self.assertEqual(long_strategy["primary"]["provider"], "gemini")
                self.assertEqual(long_strategy["fallback"]["provider"], "openrouter")

    def test_resolve_ollama_model_by_language_and_precedence(self):
        """resolve_ollama_model should pick OLLAMA_MODEL_PL for Polish, fallback to OLLAMA_MODEL, and honor overrides."""
        from yt2md.config import resolve_ollama_model

        env = {
            "OLLAMA_MODEL": "gemma4:12b",
            "OLLAMA_MODEL_PL": "SpeakLeash/bielik-11b-v3.2-instruct",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch("yt2md.config._load_config", return_value={}):
                self.assertEqual(
                    resolve_ollama_model(output_language="Polish"),
                    "SpeakLeash/bielik-11b-v3.2-instruct",
                )
                self.assertEqual(
                    resolve_ollama_model(output_language="pl-PL"),
                    "SpeakLeash/bielik-11b-v3.2-instruct",
                )
                self.assertEqual(
                    resolve_ollama_model(output_language="English"),
                    "gemma4:12b",
                )
                self.assertEqual(
                    resolve_ollama_model(
                        output_language="Polish", explicit_model="custom:model"
                    ),
                    "custom:model",
                )

        # Config models_by_language fallback when env var is not set
        cfg = {
            "model_name": "gemma4:12b",
            "models_by_language": {
                "pl": "SpeakLeash/bielik-11b-v3.2-instruct",
                "en": "qwen3.5:9b",
            },
        }
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                resolve_ollama_model(output_language="Polish", ollama_config=cfg),
                "SpeakLeash/bielik-11b-v3.2-instruct",
            )
            self.assertEqual(
                resolve_ollama_model(output_language="English", ollama_config=cfg),
                "qwen3.5:9b",
            )
            self.assertEqual(
                resolve_ollama_model(output_language="German", ollama_config=cfg),
                "gemma4:12b",
            )


if __name__ == "__main__":
    unittest.main()
