import faiss
import numpy as np

from rag.chunking.fixed_chunker import chunk_documents_fixed as chunk_fixed
from rag.chunking.text_chunker import chunk_documents as chunk_hybrid
from rag.embeddings.embedder import DocumentEmbedder
from rag.ingestion.document_loader import load_all_documents

# TODO: replace with your real 8 questions from docs/retrieval_evaluation.md
EVAL_SET = [
    {
        "question": "What are the key features of the SmartHome Hub?",
        "expected_keywords": [
            "universal compatibility",
            "AI-powered assistant",
            "enhanced security",
        ],
    },
    # ... add remaining 7 questions with their expected keywords
]

STRATEGIES = {
    "hybrid_section_aware": chunk_hybrid,
    "naive_fixed_size": chunk_fixed,
}


def build_index_for_strategy(chunker_fn, chunk_size=500, chunk_overlap=50):
    documents = load_all_documents("documents")
    chunks = chunker_fn(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    embedder = DocumentEmbedder()
    embeddings = np.asarray(embedder.embed_documents(chunks), dtype="float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index, chunks, embedder


def search(index, chunks, embedder, query, top_k):
    query_embedding = np.asarray([embedder.embed_query(query)], dtype="float32")
    distances, indices = index.search(query_embedding, top_k)

    results = []
    for idx in indices[0]:
        if idx == -1:
            continue
        results.append(chunks[idx])
    return results


def recall_at_k(index, chunks, embedder, k):
    hits = 0
    for item in EVAL_SET:
        retrieved = search(index, chunks, embedder, item["question"], top_k=k)
        retrieved_text = " ".join(doc.page_content for doc in retrieved).lower()

        if any(kw.lower() in retrieved_text for kw in item["expected_keywords"]):
            hits += 1

    return hits / len(EVAL_SET)


def run_comparison():
    results = {}

    for name, chunker_fn in STRATEGIES.items():
        print(f"\nBuilding index for strategy: {name}")
        index, chunks, embedder = build_index_for_strategy(chunker_fn)

        strategy_results = {"num_chunks": len(chunks)}
        for k in [3, 5, 7]:
            recall = recall_at_k(index, chunks, embedder, k)
            strategy_results[f"recall@{k}"] = recall
            print(f"  Recall@{k}: {recall:.2%}")

        results[name] = strategy_results

    print("\n" + "=" * 60)
    print("CHUNKING STRATEGY COMPARISON SUMMARY")
    print("=" * 60)
    for name, res in results.items():
        print(f"\n{name} (chunks: {res['num_chunks']})")
        for k in [3, 5, 7]:
            print(f"  Recall@{k}: {res[f'recall@{k}']:.2%}")

    return results


if __name__ == "__main__":
    run_comparison()
