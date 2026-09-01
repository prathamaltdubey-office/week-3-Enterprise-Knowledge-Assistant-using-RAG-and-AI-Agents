# Retrieval and Generation Evaluation Report

## 1. Overview

The Enterprise Knowledge Assistant uses a Retrieval-Augmented Generation
(RAG) pipeline to retrieve relevant information from enterprise documents
before generating an answer.

Three aspects of the pipeline were evaluated, in the following order:

1. Chunking strategy — how documents are split before indexing.
2. Retrieval depth — how many chunks (K) are retrieved per query.
3. Generation quality — whether the final answer is accurate and grounded.

All evaluations use a shared 8-question dataset covering customer churn,
customer retention, and SmartHome Hub product information, each with
predefined expected keywords and expected source documents.

---

## 2. Evaluation Metric

Recall@K was used to evaluate retrieval performance.

Recall@K measures whether the relevant document information was retrieved
within the top K retrieved results. A query is scored as a hit only when
both the expected source document appears in the top K results AND at
least one expected keyword is present in the retrieved content.

Higher Recall@K indicates that the retriever is more likely to retrieve
the information required to answer the user's question.

---

## 3. Chunking Strategy Comparison

Before tuning retrieval depth, two different chunking strategies were
compared, since the chunking method determines what the retriever has
available to search over.

### Strategies Tested

- **Hybrid (section-aware + recursive):** Splits PDF documents along
  known section headers, falling back to recursive character splitting
  for oversized sections. Used as the primary strategy.
- **Naive fixed-size:** Splits text into fixed-width windows with
  character overlap, with no structural awareness.

Both were tested at chunk_size=500, chunk_overlap=50.

### Results

| Strategy | Chunks | Recall@3 | Recall@5 | Recall@7 |
|---|---:|---:|---:|---:|
| Hybrid (section-aware + recursive) | 11 | 62.50% | 75.00% | 100.00% |
| Naive fixed-size | 9 | 75.00% | 100.00% | 100.00% |

### Observations

At lower retrieval depths (K=3, K=5), the naive fixed-size chunker
outperformed the hybrid section-aware chunker on this evaluation set.
Both strategies converge to 100% recall at K=7.

A likely explanation: the hybrid chunker's section-aware splitting
produces fewer, more topically-narrow chunks, and section boundaries can
separate a keyword from its surrounding context — reducing keyword
co-occurrence within a single retrieved chunk. The naive chunker's
fixed-width windows may coincidentally keep expected keywords together
more often on this small document set.

### Limitations

This comparison uses the same 8-question evaluation set as the main
retrieval evaluation. Given the small sample size, these results should
be treated as indicative rather than conclusive — a larger, more diverse
document set and query set would be needed to generalize which strategy
performs better in production.

### Decision

The hybrid section-aware chunker was retained as the primary strategy
for the production pipeline, since chunking-strategy effects converge
at higher K and the structural approach is expected to generalize better
across more varied enterprise documents. The naive strategy's stronger
performance at low K is documented above as a finding for future tuning.

---

## 4. Retrieval Depth Evaluation (Recall@K)

Using the hybrid chunking strategy, the retrieval system was evaluated
at three retrieval depths.

| Retrieval Depth | Recall |
|---|---:|
| Recall@3 | 62.50% |
| Recall@5 | 75.00% |
| Recall@7 | 100.00% |

Recall increased as the number of retrieved documents increased:

- Recall@3: 62.50%
- Recall@5: 75.00%
- Recall@7: 100.00%

### Retrieval Optimization

Using only three retrieved results resulted in a Recall@3 of 62.50%.
Increasing the retrieval depth to five results improved recall to
75.00%. Increasing the retrieval depth to seven results achieved
100.00% recall.

**Best retrieval depth: K = 7**

---

## 5. Generation Evaluation

With chunking and retrieval depth finalized, the end-to-end generation
pipeline was evaluated using the same 8-question dataset.

An answer was considered successful when at least 50% of the expected
keywords were present in the generated response.

### Results

| Metric | Result |
|---|---:|
| Total queries | 8 |
| Successful queries | 8 |
| Failed queries | 0 |
| Generation Success Rate | 100.00% |

Every evaluated query achieved a content score of 1.00.

### Example Evaluation

**Query:** What are the key features of the SmartHome Hub?

**Expected information:** Universal compatibility, AI-powered assistant,
enhanced security.

**Result:** All expected keywords were found in the generated answer.

**Content Score: 1.00 — PASS**

---

## 6. Grounded Response Evaluation

The RAG system was also tested with a question that was not covered by
the enterprise documents.

**Example:** What is the population of Mars?

The system responded that the information was not available in the
provided documents rather than inventing an answer.

This demonstrates that the generation pipeline is grounded in the
retrieved document context and can reject unsupported questions.

---

## 7. Summary

| Stage | Result |
|---|---|
| Best chunking strategy (K=3/5) | Naive fixed-size (75% / 100%) |
| Chosen production strategy | Hybrid section-aware |
| Best retrieval depth | K = 7 (100% recall) |
| Generation success rate | 8 / 8 (100%) |
| Grounded refusal test | Passed |

---

## 8. Conclusion

The evaluation proceeded in the order the pipeline was actually built:
chunking strategy first, then retrieval depth, then generation quality.

Comparing chunking strategies showed that a naive fixed-size approach
outperformed a structure-aware hybrid approach at shallow retrieval
depths, though both converge at K=7 — a result worth further
investigation with a larger dataset, and a candidate for tuning the
section-header logic.

Tuning retrieval depth showed recall improving from 62.50% at K=3 to
100% at K=7, leading to K=7 being selected for production use.

The generation evaluation achieved a 100% success rate across the eight
test questions, and the additional out-of-context test confirmed the
system avoids fabricating information when the requested information is
absent from the enterprise document collection.

Together, these results demonstrate a systematically tuned and
evaluated RAG pipeline — from chunking strategy, through retrieval
depth, to grounded generation.