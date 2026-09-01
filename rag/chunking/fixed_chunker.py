from langchain_core.documents import Document

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


def chunk_documents_fixed(
    documents,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
):
    """
    Naive fixed-size chunking with character overlap.
    No section-awareness, no recursive separator logic.
    Used as a baseline to compare against text_chunker.py's
    hybrid section-aware + recursive approach.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    final_chunks = []

    for document in documents:
        text = document.page_content
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                final_chunks.append(
                    Document(
                        page_content=chunk_text,
                        metadata=dict(document.metadata),
                    )
                )

            start += chunk_size - chunk_overlap

    return final_chunks
