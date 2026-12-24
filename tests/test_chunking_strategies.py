"""
Tests for transcript chunking strategies.
"""

import unittest

from yt2md.chunking import (
    ChunkingStrategyFactory,
    TokenBudgetChunkingStrategy,
    clip_text_to_token_budget,
    estimate_token_count,
)


class TestTokenBudgetChunkingStrategy(unittest.TestCase):
    """Test cases for estimated-token chunking."""

    def test_sentence_chunks_stay_within_budget(self):
        text = " ".join(
            f"Sentence {i} has several words about training recovery."
            for i in range(20)
        )
        strategy = TokenBudgetChunkingStrategy(max_tokens=35)

        chunks = strategy.chunk_text(text)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(estimate_token_count(chunk), 35)

    def test_long_unpunctuated_text_is_split(self):
        text = " ".join(f"word{i}" for i in range(120))
        strategy = TokenBudgetChunkingStrategy(max_tokens=30)

        chunks = strategy.chunk_text(text)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(estimate_token_count(chunk), 30)

    def test_clip_text_to_token_budget_prefers_tail(self):
        text = " ".join(f"word{i}" for i in range(40))

        clipped = clip_text_to_token_budget(text, 10, from_end=True)

        self.assertLessEqual(estimate_token_count(clipped), 10)
        self.assertIn("word39", clipped)
        self.assertNotIn("word0", clipped)

    def test_balanced_sentence_chunks_avoid_tiny_tail(self):
        sentences = [
            f"Sentence {i} discusses Barcelona tactics and pressing intensity."
            for i in range(10)
        ]
        text = " ".join(sentences)
        # Budget fits 9 sentences (~135 tokens) so greedy would produce 9 + 1.
        first_nine_tokens = estimate_token_count(" ".join(sentences[:9]))
        greedy = TokenBudgetChunkingStrategy(
            max_tokens=first_nine_tokens, balance_chunks=False
        ).chunk_text(text)
        balanced = TokenBudgetChunkingStrategy(
            max_tokens=first_nine_tokens, balance_chunks=True
        ).chunk_text(text)

        self.assertEqual(len(greedy), 2)
        self.assertEqual(len(balanced), 2)
        # Greedy produces a tiny 1-sentence tail; balanced splits evenly (~5 + 5).
        self.assertLess(len(greedy[1].split()), len(balanced[1].split()))
        self.assertEqual(" ".join(balanced).split(), text.split())
        for chunk in balanced:
            self.assertLessEqual(estimate_token_count(chunk), first_nine_tokens)

    def test_balanced_unpunctuated_text_avoids_tiny_tail(self):
        words = [f"word{i}" for i in range(105)]
        text = " ".join(words)
        # Budget fits 100 words so greedy would leave a 5-word tail.
        hundred_word_budget = estimate_token_count(" ".join(words[:100]))
        greedy = TokenBudgetChunkingStrategy(
            max_tokens=hundred_word_budget, balance_chunks=False
        ).chunk_text(text)
        balanced = TokenBudgetChunkingStrategy(
            max_tokens=hundred_word_budget, balance_chunks=True
        ).chunk_text(text)

        self.assertEqual(len(greedy), 2)
        self.assertEqual(len(balanced), 2)
        self.assertLess(len(greedy[1].split()), 15)
        self.assertGreater(len(balanced[1].split()), 40)
        self.assertEqual(" ".join(balanced).split(), words)
        for chunk in balanced:
            self.assertLessEqual(estimate_token_count(chunk), hundred_word_budget)

    def test_factory_passes_balance_chunks_for_token_strategy(self):
        strategy = ChunkingStrategyFactory.get_strategy(
            "token", max_tokens=500, balance_chunks=True
        )
        self.assertIsInstance(strategy, TokenBudgetChunkingStrategy)
        self.assertTrue(strategy.balance_chunks)
        self.assertEqual(strategy.max_tokens, 500)


if __name__ == "__main__":
    unittest.main()
