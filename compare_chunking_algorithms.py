# compare_chunking_algorithms.py
import faiss
import numpy as np

from rag.chunking.fixed_chunker import chunk_documents_fixed as chunk_fixed
from rag.chunking.text_chunker import chunk_documents as chunk_hybrid
from rag.embeddings.embedder import DocumentEmbedder
from rag.ingestion.document_loader import load_all_documents

DOCUMENTS_PATH = "documents"

EVALUATION_QUERIES = [
    {
        "query": "What factors are associated with customer churn?",
        "expected_source": "documents\\sample.txt",
        "expected_keywords": [
            "customer tenure",
            "contract type",
            "monthly charges",
            "internet service",
            "additional services",
        ],
    },
    {
        "query": "Which customers generally have higher churn risk?",
        "expected_source": "documents\\sample.txt",
        "expected_keywords": [
            "month-to-month",
            "higher churn risk",
            "long-term contracts",
        ],
    },
    {
        "query": "How can companies reduce customer churn?",
        "expected_source": "documents\\sample.md",
        "expected_keywords": ["customer retention", "retention programs"],
    },
    {
        "query": "What are the key features of the SmartHome Hub?",
        "expected_source": "documents\\sample.pdf",
        "expected_keywords": [
            "Universal Compatibility",
            "AI-Powered Assistant",
            "Enhanced Security",
        ],
    },
    {
        "query": "What is the projected smart home market size?",
        "expected_source": "documents\\sample.pdf",
        "expected_keywords": ["$135.3 billion", "11.6%"],
    },
    {
        "query": "What is SmartTech's market share?",
        "expected_source": "documents\\sample.pdf",
        "expected_keywords": ["SmartTech Co.", "35%"],
    },
    {
        "query": "What is the marketing strategy for the SmartHome Hub?",
        "expected_source": "documents\\sample.pdf",
        "expected_keywords": [
            "Digital Marketing",
            "Trade Shows",
            "Retail Partnerships",
        ],
    },
    {
        "query": "What are the next steps for the SmartHome Hub?",
        "expected_source": "documents\\sample.pdf",
        "expected_keywords": [
            "Finalize production agreements",
            "pre-order website",
            "official launch event",
        ],
    },
]

STRATEGIES = {
    "hybrid_section_aware": chunk_hybrid,
    "naive_fixed_size": chunk_fixed,
}


def build_index(embeddings):
    embeddings = np.asarray(embeddings, dtype="float32")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def evaluate(index, chunks, embedder, top_k):
    successful_queries = 0

    for item in EVALUATION_QUERIES:
        query_embedding = np.asarray(
            [embedder.embed_query(item["query"])], dtype="float32"
        )
        distances, indices = index.search(query_embedding, top_k)

        retrieved_sources = []
        retrieved_text = ""

        for idx in indices[0]:
            if idx == -1:
                continue
            doc = chunks[idx]
            retrieved_sources.append(doc.metadata.get("source"))
            retrieved_text += " " + doc.page_content

        retrieved_text = retrieved_text.lower()

        source_hit = item["expected_source"] in retrieved_sources
        content_hit = any(
            kw.lower() in retrieved_text for kw in item["expected_keywords"]
        )

        if source_hit and content_hit:
            successful_queries += 1

    return successful_queries / len(EVALUATION_QUERIES)


def main():
    documents = load_all_documents(DOCUMENTS_PATH)
    embedder = DocumentEmbedder()

    print("=" * 70)
    print("CHUNKING ALGORITHM COMPARISON")
    print("=" * 70)

    results = []

    for name, chunker_fn in STRATEGIES.items():
        chunks = chunker_fn(documents, chunk_size=500, chunk_overlap=50)
        embeddings = embedder.embed_documents(chunks)
        index = build_index(embeddings)

        print(f"\nStrategy: {name}")
        print(f"Chunks: {len(chunks)}")

        row = {"name": name, "chunks": len(chunks)}
        for k in [3, 5, 7]:
            recall = evaluate(index, chunks, embedder, top_k=k)
            row[f"recall@{k}"] = recall
            print(f"  Recall@{k}: {recall * 100:.2f}%")

        results.append(row)

    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)
    print(f"{'Strategy':<22}{'Chunks':<10}{'R@3':<10}{'R@5':<10}{'R@7':<10}")
    print("-" * 70)
    for r in results:
        print(
            f"{r['name']:<22}{r['chunks']:<10}"
            f"{r['recall@3'] * 100:.2f}%    "
            f"{r['recall@5'] * 100:.2f}%    "
            f"{r['recall@7'] * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
