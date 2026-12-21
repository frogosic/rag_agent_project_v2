import logging
import re

from rag.config.content_types import ContentTypeConfig
from rag.domain.documents import Chunk, Section
from rag.ingestion.ids import make_chunk_id
from rag.ingestion.token_counter import TokenCounter, get_token_counter

logger = logging.getLogger(__name__)


def embedding_token_limit(counter: TokenCounter | None = None) -> int:
    return (counter or get_token_counter()).max_tokens


def enforce_chunk_limits(
    chunks: list[Chunk],
    config: ContentTypeConfig,
    counter: TokenCounter | None = None,
) -> list[Chunk]:
    """Split any chunk that exceeds the tokenizer-aware embedding limit."""
    counter = counter or get_token_counter()
    max_tokens = min(config.chunking.max_tokens, counter.max_tokens)
    overlap = config.chunking.overlap

    if overlap >= max_tokens:
        raise ValueError(
            f"chunking.overlap={overlap} must be smaller than max_tokens={max_tokens}."
        )

    limited: list[Chunk] = []
    for chunk in chunks:
        pieces = counter.split_to_limit(
            chunk.text,
            max_tokens=max_tokens,
            overlap=overlap,
        )
        if len(pieces) == 1 and pieces[0] == chunk.text:
            chunk.metadata["token_count"] = counter.count(chunk.text)
            limited.append(chunk)
            continue

        for ordinal, piece in enumerate(pieces):
            limited.append(
                Chunk(
                    id=make_chunk_id(
                        section_id=chunk.section_id,
                        ordinal=ordinal,
                        text=piece,
                    ),
                    document_id=chunk.document_id,
                    section_id=chunk.section_id,
                    ordinal=ordinal,
                    text=piece,
                    metadata={
                        **chunk.metadata,
                        "chunk_ordinal": ordinal,
                        "chunk_strategy": f"{chunk.metadata.get('chunk_strategy', 'chunk')}_token_split",
                        "token_count": counter.count(piece),
                    },
                )
            )

    return limited


class SingleChunker:
    """Creates one chunk per section, then relies on the tokenizer limit pass."""

    def chunk(self, sections: list[Section], config: ContentTypeConfig) -> list[Chunk]:
        chunks: list[Chunk] = []

        for section in sections:
            text: str = section.text.strip()

            if not text:
                logger.debug("Skipping empty section: %s", section.id)
                continue

            chunks.append(
                Chunk(
                    id=make_chunk_id(section_id=section.id, ordinal=0, text=text),
                    document_id=section.document_id,
                    section_id=section.id,
                    ordinal=0,
                    text=text,
                    metadata={
                        **section.metadata,
                        "chunk_ordinal": 0,
                        "chunk_strategy": "single",
                    },
                )
            )

        return chunks


class ParagraphChunker:
    """Splits each section into paragraph-based chunks."""

    _PARAGRAPH_SPLIT_RE: re.Pattern[str] = re.compile(r"\n\s*\n+")

    def __init__(self, counter: TokenCounter | None = None) -> None:
        self.counter = counter or get_token_counter()

    def chunk(self, sections: list[Section], config: ContentTypeConfig) -> list[Chunk]:
        chunks: list[Chunk] = []
        max_tokens = min(config.chunking.max_tokens, self.counter.max_tokens)
        overlap = config.chunking.overlap

        for section in sections:
            paragraphs = [
                paragraph.strip()
                for paragraph in self._PARAGRAPH_SPLIT_RE.split(section.text)
                if paragraph.strip()
            ]

            current_parts: list[str] = []
            chunk_ordinal = 0

            for paragraph in paragraphs:
                candidate_parts = current_parts + [paragraph]
                candidate_text = "\n\n".join(candidate_parts).strip()

                if current_parts and self.counter.count(candidate_text) > max_tokens:
                    chunk_text = "\n\n".join(current_parts).strip()
                    chunks.append(
                        self._build_chunk(
                            section=section,
                            ordinal=chunk_ordinal,
                            text=chunk_text,
                            strategy="paragraph",
                        )
                    )
                    chunk_ordinal += 1
                    current_parts = self._overlap_prefix(chunk_text, overlap)
                    if current_parts and self.counter.count(
                        "\n\n".join(current_parts + [paragraph])
                    ) > max_tokens:
                        current_parts = []

                current_parts.append(paragraph)

            if current_parts:
                chunk_text = "\n\n".join(current_parts).strip()
                chunks.append(
                    self._build_chunk(
                        section=section,
                        ordinal=chunk_ordinal,
                        text=chunk_text,
                        strategy="paragraph",
                    )
                )

        return chunks

    def _overlap_prefix(self, text: str, overlap: int) -> list[str]:
        if overlap <= 0:
            return []

        token_ids = self.counter.tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
        )
        if not token_ids:
            return []

        prefix_ids = token_ids[-overlap:]
        prefix = self.counter.tokenizer.decode(
            prefix_ids,
            skip_special_tokens=True,
        ).strip()
        return [prefix] if prefix else []

    def _build_chunk(
        self,
        section: Section,
        ordinal: int,
        text: str,
        strategy: str,
    ) -> Chunk:
        return Chunk(
            id=make_chunk_id(section_id=section.id, ordinal=ordinal, text=text),
            document_id=section.document_id,
            section_id=section.id,
            ordinal=ordinal,
            text=text,
            metadata={
                **section.metadata,
                "chunk_ordinal": ordinal,
                "chunk_strategy": strategy,
            },
        )


class SectionWindowChunker:
    """Chunks sections while preserving section boundaries."""

    def __init__(self, counter: TokenCounter | None = None) -> None:
        self.counter = counter or get_token_counter()
        self._paragraph_chunker = ParagraphChunker(counter=self.counter)

    def chunk(self, sections: list[Section], config: ContentTypeConfig) -> list[Chunk]:
        chunks: list[Chunk] = []
        max_tokens = min(config.chunking.max_tokens, self.counter.max_tokens)

        for section in sections:
            token_count = self.counter.count(section.text)

            if token_count <= max_tokens:
                chunks.append(
                    Chunk(
                        id=make_chunk_id(
                            section_id=section.id,
                            ordinal=0,
                            text=section.text,
                        ),
                        document_id=section.document_id,
                        section_id=section.id,
                        ordinal=0,
                        text=section.text,
                        metadata={
                            **section.metadata,
                            "chunk_ordinal": 0,
                            "chunk_strategy": "section_window",
                            "token_count": token_count,
                        },
                    )
                )
                continue

            logger.debug(
                "Section exceeds max_tokens; falling back to paragraph chunking: "
                "section_id=%s token_count=%s max_tokens=%s",
                section.id,
                token_count,
                max_tokens,
            )

            section_chunks = self._paragraph_chunker.chunk([section], config)

            for chunk in section_chunks:
                chunk.metadata["chunk_strategy"] = "section_window_paragraph_fallback"

            chunks.extend(section_chunks)

        return chunks


def get_chunker(
    chunker_name: str,
) -> SingleChunker | ParagraphChunker | SectionWindowChunker:
    if chunker_name == "single":
        return SingleChunker()

    if chunker_name == "paragraph":
        return ParagraphChunker()

    if chunker_name == "section_window":
        return SectionWindowChunker()

    raise ValueError(f"Unknown chunker: {chunker_name}")
