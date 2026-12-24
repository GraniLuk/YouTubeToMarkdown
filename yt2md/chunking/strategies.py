"""
Strategies for chunking text content.

This module implements different approaches to dividing long text into manageable chunks.
"""

import re
from abc import ABC, abstractmethod
from typing import List


class ChunkingStrategy(ABC):
    """Abstract base class for text chunking strategies."""

    @abstractmethod
    def chunk_text(self, text: str) -> List[str]:
        """
        Split the text into manageable chunks.

        Args:
            text: The input text to split into chunks

        Returns:
            List[str]: A list of text chunks
        """
        pass


class WordChunkingStrategy(ChunkingStrategy):
    """Strategy for chunking text by word count."""

    def __init__(self, chunk_size: int = 25000):
        """
        Initialize the word chunking strategy.

        Args:
            chunk_size: Maximum number of words per chunk
        """
        self.chunk_size = chunk_size

    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into chunks based on word count.

        Args:
            text: The input text to split

        Returns:
            List[str]: List of text chunks
        """
        words = text.split()
        chunks = [
            " ".join(words[i : i + self.chunk_size])
            for i in range(0, len(words), self.chunk_size)
        ]
        return chunks


def estimate_token_count(text: str) -> int:
    """Conservative token estimate for local context budgeting."""
    normalized = " ".join(text.split())
    if not normalized:
        return 0

    words = normalized.split()
    char_estimate = (len(normalized) + 3) // 4
    word_estimate = (len(words) * 13 + 9) // 10
    return max(1, char_estimate, word_estimate)


def clip_text_to_token_budget(
    text: str, max_tokens: int, *, from_end: bool = True
) -> str:
    """Clip text to an estimated token budget, preserving whole words."""
    normalized = " ".join(text.split())
    if max_tokens <= 0 or not normalized:
        return ""
    if estimate_token_count(normalized) <= max_tokens:
        return normalized

    words = normalized.split()
    low = 0
    high = len(words)
    best_count = 0

    while low <= high:
        mid = (low + high) // 2
        selected = words[-mid:] if from_end and mid else words[:mid]
        candidate = " ".join(selected)
        if estimate_token_count(candidate) <= max_tokens:
            best_count = mid
            low = mid + 1
        else:
            high = mid - 1

    if best_count == 0:
        return words[-1] if from_end else words[0]
    selected = words[-best_count:] if from_end else words[:best_count]
    return " ".join(selected)


class TokenBudgetChunkingStrategy(ChunkingStrategy):
    """Sentence-aware chunking by estimated token budget."""

    _BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")

    def __init__(self, max_tokens: int = 4000, balance_chunks: bool = False):
        """
        Initialize the token budget chunking strategy.

        Args:
            max_tokens: Maximum estimated tokens per chunk
            balance_chunks: When True and splitting into multiple chunks, distribute
                content evenly across the minimum number of chunks to avoid tiny
                trailing orphan chunks.
        """
        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")
        self.max_tokens = max_tokens
        self.balance_chunks = balance_chunks

    @staticmethod
    def _estimate_from_counts(char_count: int, word_count: int) -> int:
        if char_count <= 0:
            return 0
        char_estimate = (char_count + 3) // 4
        word_estimate = (word_count * 13 + 9) // 10
        return max(1, char_estimate, word_estimate)

    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into chunks based on estimated token count.

        Args:
            text: The input text to split

        Returns:
            List[str]: List of text chunks
        """
        raw_units = self._split_units(text)
        if not raw_units:
            return []

        units: List[str] = []
        for unit in raw_units:
            if estimate_token_count(unit) > self.max_tokens:
                units.extend(self._split_oversized_unit(unit))
            else:
                units.append(unit)

        greedy_chunks = self._pack_units_greedy(units)
        if not self.balance_chunks or len(greedy_chunks) <= 1:
            return greedy_chunks

        return self._pack_units_balanced(units, len(greedy_chunks), greedy_chunks)

    def _pack_units_greedy(self, units: List[str]) -> List[str]:
        chunks: List[str] = []
        current_units: List[str] = []
        current_chars = 0
        current_words = 0

        for unit in units:
            unit_chars = len(unit)
            unit_words = len(unit.split())
            next_chars = current_chars + (1 if current_units else 0) + unit_chars
            next_words = current_words + unit_words
            if (
                current_units
                and self._estimate_from_counts(next_chars, next_words) > self.max_tokens
            ):
                chunks.append(" ".join(current_units))
                current_units = [unit]
                current_chars = unit_chars
                current_words = unit_words
            else:
                current_units.append(unit)
                current_chars = next_chars
                current_words = next_words

        if current_units:
            chunks.append(" ".join(current_units))

        return chunks

    def _pack_units_balanced(
        self, units: List[str], num_chunks: int, fallback_chunks: List[str]
    ) -> List[str]:
        unit_meta = [(len(u), len(u.split()), estimate_token_count(u)) for u in units]
        n = len(units)
        suffix_tokens = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            suffix_tokens[i] = suffix_tokens[i + 1] + unit_meta[i][2]

        chunks: List[str] = []
        idx = 0

        for chunk_idx in range(num_chunks):
            remaining_chunks = num_chunks - chunk_idx
            if remaining_chunks == 1:
                if idx < n:
                    chunks.append(" ".join(units[idx:]))
                break

            ideal_target = suffix_tokens[idx] / remaining_chunks
            max_end = n - (remaining_chunks - 1)
            current_units: List[str] = []
            current_chars = 0
            current_words = 0

            while idx < max_end:
                unit = units[idx]
                u_chars, u_words, _ = unit_meta[idx]
                next_chars = current_chars + (1 if current_units else 0) + u_chars
                next_words = current_words + u_words
                candidate_tokens = self._estimate_from_counts(next_chars, next_words)

                if current_units and candidate_tokens > self.max_tokens:
                    break

                if current_units:
                    current_tokens = self._estimate_from_counts(
                        current_chars, current_words
                    )
                    if current_tokens >= ideal_target or abs(
                        candidate_tokens - ideal_target
                    ) > abs(current_tokens - ideal_target):
                        break

                current_units.append(unit)
                current_chars = next_chars
                current_words = next_words
                idx += 1

            if current_units:
                chunks.append(" ".join(current_units))

        if chunks and all(estimate_token_count(c) <= self.max_tokens for c in chunks):
            return chunks
        return fallback_chunks

    def _split_units(self, text: str) -> List[str]:
        normalized = text.strip()
        if not normalized:
            return []
        parts = self._BOUNDARY_RE.split(normalized)
        return [" ".join(part.split()) for part in parts if part.strip()]

    def _split_oversized_unit(self, unit: str) -> List[str]:
        words = unit.split()
        greedy_chunks = self._pack_words_greedy(words)
        if not self.balance_chunks or len(greedy_chunks) <= 1:
            return greedy_chunks

        num_chunks = len(greedy_chunks)
        total_tokens = estimate_token_count(unit)
        target_tokens = total_tokens / num_chunks

        chunks: List[str] = []
        idx = 0
        n = len(words)

        for chunk_idx in range(num_chunks):
            remaining_chunks = num_chunks - chunk_idx
            if remaining_chunks == 1:
                if idx < n:
                    chunks.append(" ".join(words[idx:]))
                break

            max_end = n - (remaining_chunks - 1)
            current_words: List[str] = []
            current_chars = 0

            while idx < max_end:
                word = words[idx]
                next_chars = current_chars + (1 if current_words else 0) + len(word)
                next_word_count = len(current_words) + 1
                candidate_tokens = self._estimate_from_counts(
                    next_chars, next_word_count
                )

                if current_words and candidate_tokens > self.max_tokens:
                    break

                if current_words:
                    current_tokens = self._estimate_from_counts(
                        current_chars, len(current_words)
                    )
                    if current_tokens >= target_tokens or abs(
                        candidate_tokens - target_tokens
                    ) > abs(current_tokens - target_tokens):
                        break

                current_words.append(word)
                current_chars = next_chars
                idx += 1

            if current_words:
                chunks.append(" ".join(current_words))

        if chunks and all(estimate_token_count(c) <= self.max_tokens for c in chunks):
            return chunks
        return greedy_chunks

    def _pack_words_greedy(self, words: List[str]) -> List[str]:
        chunks: List[str] = []
        current_words: List[str] = []
        current_chars = 0

        for word in words:
            next_chars = current_chars + (1 if current_words else 0) + len(word)
            next_word_count = len(current_words) + 1
            if (
                current_words
                and self._estimate_from_counts(next_chars, next_word_count)
                > self.max_tokens
            ):
                chunks.append(" ".join(current_words))
                current_words = [word]
                current_chars = len(word)
            else:
                current_words.append(word)
                current_chars = next_chars

        if current_words:
            chunks.append(" ".join(current_words))

        return chunks


# Default strategy name
DEFAULT_STRATEGY = "word"


class ChunkingStrategyFactory:
    """Factory class to create chunking strategies."""

    @staticmethod
    def get_strategy(
        strategy_type: str = DEFAULT_STRATEGY, **kwargs
    ) -> ChunkingStrategy:
        """
        Get the appropriate chunking strategy based on type.

        Args:
            strategy_type: Type of chunking strategy (e.g., "word")
            **kwargs: Additional parameters for the strategy, such as chunk_size

        Returns:
            ChunkingStrategy: The corresponding strategy implementation
        """
        strategy_name = strategy_type.lower()
        if strategy_name == "word":
            chunk_size = kwargs.get("chunk_size", 250)
            return WordChunkingStrategy(chunk_size=chunk_size)
        elif strategy_name in ("token", "token_budget"):
            max_tokens = kwargs.get("max_tokens", kwargs.get("chunk_size", 4000))
            balance_chunks = bool(kwargs.get("balance_chunks", False))
            return TokenBudgetChunkingStrategy(
                max_tokens=max_tokens, balance_chunks=balance_chunks
            )
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy_type}")
