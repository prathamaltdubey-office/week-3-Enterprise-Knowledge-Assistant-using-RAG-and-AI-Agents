from rag.generation.rag_generator import RAGGenerator
from rag.retrieval.retriever import SemanticRetriever


class RAGChain:
    """Complete Retrieval-Augmented Generation pipeline."""

    def __init__(
        self,
        top_k: int = 7,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> None:
        """
        Initialize the RAG pipeline.

        Args:
            top_k: Number of document chunks to retrieve.
            chunk_size: Chunk size used by the retriever.
            chunk_overlap: Overlap between chunks.
        """

        self.retriever = SemanticRetriever(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        self.generator = RAGGenerator()

        self.top_k = top_k

    def answer(
        self,
        question: str,
        source: str | None = None,
    ) -> dict:
        """
        Retrieve relevant documents and generate an answer.

        Args:
            question: User's question.

        Returns:
            Dictionary containing the answer and sources.
        """

        if not question.strip():
            raise ValueError("question cannot be empty")

        # 1. Retrieve relevant chunks
        results = self.retriever.search(
            query=question,
            top_k=self.top_k,
            source=source,
        )

        # 2. Build context from retrieved chunks
        context_parts = []

        sources = []

        for result in results:
            document = result["document"]

            source = document.metadata.get(
                "source",
                "unknown",
            )

            content = document.page_content

            context_parts.append(f"Source: {source}\n" f"Content:\n{content}")

            if source not in sources:
                sources.append(source)

        context = "\n\n".join(context_parts)

        # 3. Generate grounded answer
        answer = self.generator.generate(
            question=question,
            context=context,
        )

        # 4. Return answer + sources
        return {
            "answer": answer,
            "sources": sources,
        }
