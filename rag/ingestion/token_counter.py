from functools import lru_cache

from transformers import AutoTokenizer


DEFAULT_TOKENIZER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# MiniLM embeddings truncate at 256 tokens, even when the raw tokenizer
# advertises a larger model_max_length.
EMBEDDING_MAX_TOKENS = 256


class TokenCounter:
    """Count MiniLM tokens, including special tokens and without truncation."""

    def __init__(self, model_name: str = DEFAULT_TOKENIZER_MODEL) -> None:
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_tokens = EMBEDDING_MAX_TOKENS

    def count(self, text: str) -> int:
        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False,
            )
        )

    def split_to_limit(
        self,
        text: str,
        max_tokens: int | None = None,
        overlap: int = 0,
    ) -> list[str]:
        limit = max_tokens or self.max_tokens
        if limit <= 2:
            raise ValueError("max_tokens must leave room for special tokens.")
        if overlap < 0:
            raise ValueError("overlap must be >= 0.")
        if overlap >= limit:
            raise ValueError("overlap must be smaller than max_tokens.")

        if self.count(text) <= limit:
            return [text]

        token_ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
        )
        budget = limit - 2
        step = max(1, budget - overlap)
        windows: list[str] = []
        start = 0

        while start < len(token_ids):
            piece = token_ids[start : start + budget]
            decoded = self.tokenizer.decode(piece, skip_special_tokens=True).strip()
            if decoded:
                windows.append(decoded)
            if start + budget >= len(token_ids):
                break
            start += step

        return windows or [text]


@lru_cache(maxsize=1)
def get_token_counter() -> TokenCounter:
    return TokenCounter()
