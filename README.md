# Enterprise Knowledge Assistant — RAG & Agentic AI

## Week 3 — RAG Pipeline and Agentic AI

**Candidate:** Pratham Dubey  
**Role:** ML/AI Engineer  
**Project:** Customer Churn Prediction — Enterprise AI Extension  
**Week:** 3  

---

# 1. Project Overview

This project extends the Customer Churn Prediction system with two GenAI capabilities:

1. **Retrieval-Augmented Generation (RAG)**
2. **Agentic AI with multiple tools**

The goal is to build an enterprise-style knowledge assistant that can:

- Search internal enterprise documents.
- Retrieve relevant information using semantic similarity.
- Generate answers grounded in retrieved documents.
- Perform calculations.
- Read local files.
- Search the web.
- Search Wikipedia.
- Execute Python operations when required.
- Maintain conversation state across multiple interactions.
- Select and combine multiple tools for a single user request.
- Recover gracefully from tool errors.

The project uses open-source/local AI models through **Ollama**, avoiding dependency on a hosted proprietary LLM API.

---

# 2. High-Level Architecture

```text
                         USER
                           |
                           v
                  Enterprise AI Assistant
                           |
             +-------------+-------------+
             |                           |
             v                           v
          RAG PIPELINE              AI AGENT
             |                           |
             |                    +------+------+
             |                    |             |
             v                    v             v
        Documents              Tool Selection  Memory
       TXT / MD / PDF                |
             |                       |
             v             +---------+---------+
        Document Loader    |         |         |
             |             v         v         v
             v         Calculator  RAG      Web Search
        Chunking                   Tool
             |                       |
             v                       |
        Embeddings                   |
             |                       |
             v                       |
          FAISS <--------------------+
             |
             v
      Semantic Retrieval
             |
             v
       Retrieved Context
             |
             v
        Local LLM
      Llama 3 8B
             |
             v
      Grounded Answer
````

---

# 3. Technologies Used

## Programming

* Python
* Pandas
* NumPy

## Machine Learning / NLP

* Scikit-learn
* Sentence Transformers
* FAISS

## Generative AI

* Ollama
* Llama 3 8B
* Qwen 2.5 7B
* LangChain
* LangGraph

## Document Processing

* PyPDF
* Markdown/Text loaders

## Testing

* Pytest
* Pytest-Cov

## Development / Code Quality

* Black
* Ruff
* isort

---

# 4. Project Structure

```text
week-3/
│
├── agent/
│   ├── __init__.py
│   ├── agent.py
│   ├── graph.py
│   ├── state.py
│   │
│   ├── memory/
│   │   ├── __init__.py
│   │   └── memory.py
│   │
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── calculator.py
│   │   ├── document_retriever.py
│   │   ├── file_reader.py
│   │   ├── python_repl.py
│   │   ├── web_search.py
│   │   └── wikipedia.py
│   │
│   └── tests/
│       ├── __init__.py
│       ├── test_agent.py
│       ├── test_error_recovery.py
│       ├── test_memory.py
│       ├── test_multi_step.py
│       ├── test_rag_vs_agent.py
│       ├── test_tools.py
│       └── test_tracing.py
│
├── rag/
│   ├── ingestion/
│   │   ├── document_loader.py
│   │   └── test_loader.py
│   │
│   ├── chunking/
│   │   ├── text_chunker.py
│   │   └── test_chunker.py
│   │
│   ├── embeddings/
│   │   ├── embedder.py
│   │   └── test_embedder.py
│   │
│   ├── vectorstore/
│   │   ├── faiss_store.py
│   │   ├── index.faiss
│   │   └── test_vectorstore.py
│   │
│   ├── retrieval/
│   │   ├── retriever.py
│   │   └── test_retriever.py
│   │
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── llm.py
│   │   ├── prompt.py
│   │   ├── rag_chain.py
│   │   ├── rag_generator.py
│   │   ├── test_generator.py
│   │   ├── test_llm.py
│   │   └── test_rag_chain.py
│   │
│   └── evaluation/
│       ├── chunking_experiment.py
│       ├── evaluate_generation.py
│       └── evaluate_retrieval.py
│
├── documents/
│   ├── sample.md
│   ├── sample.pdf
│   └── sample.txt
│
├── notebooks/
│   ├── customer_churn_eda.ipynb
│   └── enterprise_knowledge_assistant_demo.ipynb
│
├── reports/
│   └── model_metrics.csv
│
├── docs/
│   ├── agent_workflow.md
│   ├── api-integration.md
│   ├── rag_vs_agent.md
│   └── retrieval_evaluation.md
│
├── build_index.py
├── requirements.txt
└── README.md
```

---

# 5. RAG Pipeline

The RAG pipeline follows the standard:

```text
Documents
    ↓
Ingestion
    ↓
Chunking
    ↓
Embeddings
    ↓
FAISS Vector Store
    ↓
Semantic Retrieval
    ↓
Context Construction
    ↓
LLM
    ↓
Grounded Answer
```

---

# 6. Document Ingestion

The system supports:

* `.txt`
* `.md`
* `.pdf`

The document loader is implemented in:

```text
rag/ingestion/document_loader.py
```

The loader uses:

* `TextLoader` for TXT and Markdown files.
* `PyPDFLoader` for PDF files.

The loader validates:

* File existence.
* File extension.
* Supported document types.

Example:

```python
documents = load_all_documents("documents")
```

This produces LangChain `Document` objects containing:

```text
page_content
metadata
```

The metadata contains information such as the document source.

---

# 7. Chunking Strategy

Chunking is implemented in:

```text
rag/chunking/text_chunker.py
```

The project uses:

```text
RecursiveCharacterTextSplitter
```

Default configuration:

```text
Chunk size: 500
Chunk overlap: 50
```

For PDF documents, the project also implements **section-aware chunking**.

Known logical sections include:

```text
Introduction
Objectives
Key Features
Market Analysis
Competitor Analysis
Marketing Strategy
Conclusion
Next Steps
```

This helps preserve semantically related content.

For example:

```text
PDF page
   ↓
Detect section
   ↓
Keep small section together
   ↓
Split large section recursively
```

For TXT and Markdown documents, recursive character-based splitting is used.

---

# 8. Why Chunking Matters

If documents are not chunked properly, retrieval quality can decrease.

Very small chunks can:

* Lose context.
* Separate related information.
* Increase the number of vectors.

Very large chunks can:

* Contain unrelated information.
* Reduce retrieval precision.
* Increase the amount of context sent to the LLM.

Therefore, chunk size and overlap were experimentally evaluated.

---

# 9. Chunking Experiments

The following strategies were tested:

| Strategy      | Chunk Size | Overlap | Chunks | Recall@3 |
| ------------- | ---------: | ------: | -----: | -------: |
| Small         |        200 |      30 |     20 |   62.50% |
| Medium        |        300 |      50 |     13 |   62.50% |
| Large         |        500 |      50 |     11 |   62.50% |
| Large-Overlap |        500 |     100 |     11 |   62.50% |
| XL            |        600 |     100 |     11 |   62.50% |
| XXL           |        800 |     100 |     11 |   62.50% |

### Observation

All tested strategies produced the same Recall@3 of:

```text
62.50%
```

Therefore, increasing chunk size or overlap did not improve Recall@3 on the current small evaluation dataset.

The project therefore keeps:

```text
chunk_size = 500
chunk_overlap = 50
```

as the default configuration.

This is an important engineering observation:

> A larger chunk size does not automatically mean better retrieval. The optimal configuration should be determined experimentally using an evaluation dataset.

---

# 10. Embeddings

Embeddings are implemented in:

```text
rag/embeddings/embedder.py
```

The project uses:

```text
all-MiniLM-L6-v2
```

from Sentence Transformers.

The embedding model converts text into numerical vectors.

For example:

```text
"Which customers have higher churn risk?"
                 ↓
        Embedding Model
                 ↓
       Numerical Vector
```

Documents and queries are embedded into the same vector space.

This allows semantic similarity search.

---

# 11. Why Embeddings Are Needed

Keyword search looks for exact words.

Semantic search looks for meaning.

For example:

```text
Query:
"Which customers are likely to leave?"
```

A document containing:

```text
"Customers with month-to-month contracts have higher churn risk."
```

can still be retrieved even if the exact phrase "likely to leave" is not present.

This is one of the main advantages of semantic retrieval.

---

# 12. FAISS Vector Store

The project uses:

```text
FAISS
```

for vector similarity search.

The index is stored at:

```text
rag/vectorstore/index.faiss
```

The index is built using:

```text
build_index.py
```

The build process is:

```text
Documents
    ↓
Chunking
    ↓
Embeddings
    ↓
FAISS
    ↓
index.faiss
```

The index stores the numerical representation of document chunks for fast similarity search.

---

# 13. Building the FAISS Index

The project includes:

```text
build_index.py
```

The script builds the index using:

```python
chunk_size=500
chunk_overlap=50
```

Run:

```powershell
python .\build_index.py
```

Example output:

```text
======================================================================
FAISS INDEX BUILT
======================================================================
Number of vectors: ...
Number of chunks: ...
Vector dimension: ...
```

---

# 14. Semantic Retrieval

Retrieval is implemented in:

```text
rag/retrieval/retriever.py
```

The main class is:

```python
SemanticRetriever
```

It performs the following:

```text
User Query
    ↓
Query Embedding
    ↓
FAISS Similarity Search
    ↓
Top-K Chunks
    ↓
Relevant Documents
```

The default retrieval configuration is:

```text
chunk_size = 500
chunk_overlap = 50
top_k = 7
```

---

# 15. Retrieval Evaluation

Retrieval evaluation is implemented in:

```text
rag/evaluation/evaluate_retrieval.py
```

The evaluation dataset contains:

```text
8 test queries
```

Each query defines:

* Expected source.
* Expected keywords.

A retrieval hit requires:

1. The expected document source appears in the retrieved results.
2. At least one expected keyword appears in the retrieved content.

This makes the evaluation **content-aware**, rather than checking only whether the correct document was returned.

---

# 16. Retrieval Results

The evaluated retrieval depths were:

| Retrieval Depth |  Recall |
| --------------- | ------: |
| Recall@3        |  62.50% |
| Recall@5        |  75.00% |
| Recall@7        | 100.00% |

Best result:

```text
Recall@7 = 100%
```

Therefore:

```text
top_k = 7
```

is currently used by the RAG chain.

---

# 17. Running Retrieval Evaluation

Run:

```powershell
python -m rag.evaluation.evaluate_retrieval
```

Expected result:

```text
======================================================================
RETRIEVAL PERFORMANCE COMPARISON
======================================================================
Recall@3: 62.50%
Recall@5: 75.00%
Recall@7: 100.00%
======================================================================

Best retrieval depth: Recall@7
```

---

# 18. RAG Generation

Generation is implemented in:

```text
rag/generation/rag_generator.py
```

The project uses:

```text
Ollama
Llama 3 8B
```

Configuration:

```python
ChatOllama(
    model="llama3:8b",
    temperature=0.2,
    base_url="http://localhost:11434",
)
```

The LLM does not directly search the document collection.

Instead:

```text
Question
   ↓
Retriever
   ↓
Relevant Chunks
   ↓
Context
   ↓
LLM
   ↓
Answer
```

---

# 19. Grounded Generation

The RAG prompt explicitly instructs the LLM to:

* Use only the provided document context.
* Avoid outside knowledge.
* Avoid inventing facts.
* Say when information is unavailable.
* Support factual claims using the retrieved context.
* Avoid fake citations.

This reduces hallucination risk.

The important design principle is:

> The retriever provides the evidence and the LLM converts that evidence into a natural-language answer.

---

# 20. Complete RAG Chain

The complete pipeline is implemented in:

```text
rag/generation/rag_chain.py
```

The `RAGChain` performs four major steps.

### Step 1 — Retrieve

```python
results = self.retriever.search(
    query=question,
    top_k=self.top_k,
)
```

### Step 2 — Build Context

Retrieved document chunks are converted into a context string.

Example:

```text
Source: documents\sample.pdf

Content:
Competitor Analysis
Company Market Share...
```

### Step 3 — Generate

The context is passed to the local LLM.

### Step 4 — Return Answer and Sources

The RAG chain returns:

```python
{
    "answer": answer,
    "sources": sources
}
```

Therefore, the final response contains both:

```text
Answer
Sources
```

---

# 21. Agentic AI

The agent implementation is located at:

```text
agent/agent.py
```

The agent uses:

```text
LangChain
LangGraph
Ollama
Qwen 2.5 7B
```

Model configuration:

```text
qwen2.5:7b
```

The agent is created using:

```python
create_agent(...)
```

This allows the model to decide which tools are required for a user request.

---

# 22. Available Agent Tools

The agent currently has six tools.

```text
1. Calculator
2. Wikipedia
3. DuckDuckGo Web Search
4. Python REPL
5. File Reader
6. Document Retriever
```

Architecture:

```text
                    User
                     |
                     v
                   Agent
                     |
          +----------+----------+
          |          |          |
          v          v          v
      Calculator   RAG Tool   Web Search
          |
          +----------+----------+
                     |
                  Python
                     |
                  Wikipedia
                     |
                File Reader
```

---

# 23. Calculator Tool

The calculator is used when the user asks for mathematical calculations.

Example:

```text
Calculate 35% of $135.3 billion.
```

The agent can call:

```text
calculator
```

instead of asking the LLM to perform the calculation itself.

This is important because deterministic tools are generally more reliable for exact calculations.

---

# 24. Document Retriever Tool

The document retriever connects the agent to the RAG retrieval system.

Implementation:

```text
agent/tools/document_retriever.py
```

It uses:

```python
SemanticRetriever()
```

and retrieves:

```text
top_k = 5
```

relevant chunks.

This creates a bridge between:

```text
Agent
  ↓
Document Retriever Tool
  ↓
RAG Retrieval
  ↓
FAISS
  ↓
Enterprise Documents
```

---

# 25. Why an Agent Is Used

A traditional RAG system follows a relatively fixed flow:

```text
Question
   ↓
Retrieve
   ↓
Generate
```

An agent is more flexible.

The agent can decide:

```text
"What does the user need?"
          |
          +--> Calculation?
          |
          +--> Enterprise document?
          |
          +--> Web search?
          |
          +--> Wikipedia?
          |
          +--> File?
          |
          +--> Python?
```

Therefore:

> RAG is primarily a retrieval-and-generation pipeline, while an agent can dynamically decide which tools or capabilities to use.

---

# 26. Multi-Tool Agent Execution

The project demonstrates multi-step tool usage.

Example question:

```text
What is SmartTech Co.'s market share according to the
SmartHome Hub document, and calculate what 35% of the
projected $135.3 billion smart home market would be?
```

The agent selected:

```text
1. document_retriever
2. calculator
```

The document retriever returned:

```text
SmartTech Co. = 35%
```

The calculator computed:

```text
0.35 × 135,300,000,000
=
47,355,000,000
```

Final answer:

```text
SmartTech Co.'s market share is 35%.

35% of the projected $135.3 billion market is
approximately $47.355 billion.
```

This demonstrates that the agent can combine multiple tools to answer one request.

---

# 27. Agent Memory

The agent uses:

```text
InMemorySaver
```

for conversation state.

A:

```text
thread_id
```

identifies a conversation.

Example:

```python
config={
    "configurable": {
        "thread_id": "enterprise-session"
    }
}
```

The same thread ID represents the same conversation.

This allows the agent to maintain conversation history for follow-up questions.

---

# 28. Agent Error Recovery

Error handling was explicitly tested.

Three cases were tested:

### Test 1

```text
Calculate 100 divided by 0.
```

The calculator returned:

```text
Error calculating expression: division by zero
```

The agent responded gracefully instead of crashing.

---

### Test 2

```text
Read the file does_not_exist.txt.
```

The file reader returned:

```text
Error: file not found: does_not_exist.txt
```

The agent explained that the file could not be found.

---

### Test 3

```text
Search Wikipedia for an empty query.
```

The Wikipedia tool returned:

```text
Error: search query cannot be empty.
```

The agent responded appropriately.

---

# 29. Agent Execution Tracing

The project contains:

```text
agent/tests/test_tracing.py
```

The tracing test prints:

* User message.
* Agent decision.
* Tool calls.
* Tool arguments.
* Tool results.
* Final response.
* Total tool calls.

Example:

```text
STEP 1
Message type: human

STEP 2
Message type: ai
Tool calls:
  - document_retriever
  - calculator

STEP 3
Message type: tool
Tool name: document_retriever

STEP 4
Message type: tool
Tool name: calculator

STEP 5
Message type: ai
Agent content:
...
```

This provides visibility into the agent's execution flow.

---

# 30. Running Agent Tracing

Run:

```powershell
python -m agent.tests.test_tracing
```

The test successfully demonstrated:

```text
Total messages: 5
Total tool calls: 2
```

---

# 31. Running Error Recovery Test

Run:

```powershell
python -m agent.tests.test_error_recovery
```

The test validates that the agent can gracefully handle tool-level errors.

---

# 32. Running All Tests

The project was tested using:

```powershell
pytest -q
```

Result:

```text
34 passed, 1 warning
```

The warning is related to the current `langchain-community` document loader dependency and does not cause test failure.

Final test status:

```text
34 PASSED
```

---

# 33. Test Coverage Areas

The test suite covers:

```text
RAG
├── Document loading
├── Chunking
├── Embeddings
├── Vector store
├── Retrieval
└── Generation

Agent
├── Agent execution
├── Tool execution
├── Memory
├── Multi-step execution
├── RAG vs Agent
├── Error recovery
└── Tracing
```

---

# 34. Requirements

Install dependencies using:

```powershell
pip install -r requirements.txt
```

Important dependencies include:

```text
langchain
langchain-community
langchain-core
langchain-ollama
langchain-huggingface
sentence-transformers
faiss-cpu
pypdf
langgraph
wikipedia
duckduckgo-search
pytest
```

---

# 35. Ollama Setup

The project uses local Ollama models.

The RAG generator uses:

```text
llama3:8b
```

The agent uses:

```text
qwen2.5:7b
```

Make sure Ollama is running locally.

The configured Ollama endpoint is:

```text
http://localhost:11434
```

Required models:

```powershell
ollama pull llama3:8b
ollama pull qwen2.5:7b
```

---

# 36. Build the RAG Index

From the project root:

```powershell
python .\build_index.py
```

This creates/updates:

```text
rag/vectorstore/index.faiss
```

---

# 37. Run Retrieval Evaluation

```powershell
python -m rag.evaluation.evaluate_retrieval
```

Expected result:

```text
Recall@3: 62.50%
Recall@5: 75.00%
Recall@7: 100.00%
```

---

# 38. Run Chunking Experiment

```powershell
python -m rag.evaluation.chunking_experiment
```

This compares:

```text
Small
Medium
Large
Large-Overlap
XL
XXL
```

using content-aware Recall@3.

---

# 39. Run Tests

```powershell
pytest -q
```

Expected:

```text
34 passed
```

---

# 40. Run Agent Tracing

Use module execution from the project root:

```powershell
python -m agent.tests.test_tracing
```

Do not run:

```powershell
python .\agent\tests\test_tracing.py
```

when the project depends on importing the `agent` package from the project root.

---

# 41. Run Agent Error Recovery

```powershell
python -m agent.tests.test_error_recovery
```

---

# 42. Example RAG Question

```text
What are the key features of the SmartHome Hub?
```

The system:

```text
Question
   ↓
Embedding
   ↓
FAISS
   ↓
Relevant PDF chunks
   ↓
Context
   ↓
Llama 3
   ↓
Grounded answer
```

---

# 43. Example Agent Question

```text
What is SmartTech Co.'s market share according to the
SmartHome Hub document, and calculate what 35% of the
projected $135.3 billion smart home market would be?
```

The agent selects:

```text
Document Retriever
        +
Calculator
```

and combines the results.

---

# 44. RAG vs Agent

| Feature                | RAG                   | Agent             |
| ---------------------- | --------------------- | ----------------- |
| Document retrieval     | Yes                   | Yes, through tool |
| Semantic search        | Yes                   | Through RAG tool  |
| LLM generation         | Yes                   | Yes               |
| Dynamic tool selection | No                    | Yes               |
| Calculator             | No                    | Yes               |
| Web search             | No                    | Yes               |
| Wikipedia              | No                    | Yes               |
| File reader            | No                    | Yes               |
| Python execution       | No                    | Yes               |
| Multi-tool workflow    | No                    | Yes               |
| Conversation memory    | Not the primary focus | Yes               |
| Fixed pipeline         | Mostly                | Dynamic           |

---

# 45. Key Engineering Decisions

## Decision 1 — Local LLM

Used Ollama instead of a hosted proprietary API.

Benefits:

* Local execution.
* No API key required.
* Better control over data.
* Suitable for enterprise experimentation.

---

## Decision 2 — Sentence Transformers

Used:

```text
all-MiniLM-L6-v2
```

because it provides a lightweight semantic embedding model suitable for local experimentation.

---

## Decision 3 — FAISS

FAISS was selected for:

* Fast vector similarity search.
* Local execution.
* Simple integration.
* Good fit for a small enterprise knowledge base prototype.

---

## Decision 4 — Section-Aware PDF Chunking

PDF content was not treated exactly like plain text.

Known document sections are detected first.

This helps keep related content together.

---

## Decision 5 — Evaluation Before Optimization

Instead of assuming a chunk size or retrieval depth was optimal, experiments were performed.

Results showed:

```text
Recall@3 = 62.50%
Recall@5 = 75.00%
Recall@7 = 100.00%
```

Therefore, `top_k=7` was selected based on measured retrieval performance.

---

# 46. Limitations

This is an engineering prototype and has several limitations.

### 1. Small evaluation dataset

The retrieval evaluation currently uses:

```text
8 queries
```

Therefore, the reported Recall values should not be interpreted as production-scale benchmarks.

---

### 2. Small document collection

The current document collection contains only:

```text
TXT
Markdown
PDF
```

sample documents.

A production system would require a much larger and continuously updated knowledge base.

---

### 3. In-memory agent memory

The agent currently uses:

```text
InMemorySaver
```

which is not persistent across application restarts.

A production system could use persistent storage.

---

### 4. Local FAISS index

The current vector store is a local FAISS index.

For a larger production environment, a managed or persistent vector database could be considered.

---

### 5. Web Search Dependency

Web search requires external connectivity and therefore does not have the same deterministic behavior as the local RAG pipeline.

---

### 6. Current chunking experiment

All tested chunking strategies achieved:

```text
62.50% Recall@3
```

on the current evaluation set.

A larger and more diverse evaluation dataset would be required to identify finer differences between chunking strategies.

---

# 47. Production Improvements

If this prototype were taken to production, the next improvements would include:

```text
1. Larger evaluation dataset
2. Persistent agent memory
3. Production vector database
4. Authentication and authorization
5. API layer
6. Observability and tracing
7. Prompt/version management
8. Model versioning
9. Automated evaluation
10. Retrieval monitoring
11. Data freshness pipeline
12. Access control for enterprise documents
13. Better citation generation
14. Guardrails for tool execution
15. CI/CD integration
```

---

# 48. End-to-End Data Flow

The complete RAG data flow is:

```text
                    DOCUMENTS
               /       |       \
             TXT       MD       PDF
              \        |        /
               \       |       /
                v      v      v
              Document Loader
                     |
                     v
                  Chunking
                     |
                     v
               Embedding Model
            all-MiniLM-L6-v2
                     |
                     v
                  FAISS
                     |
                     |
USER QUESTION ------+
                     |
                     v
              Query Embedding
                     |
                     v
             Similarity Search
                     |
                     v
                Top-K Chunks
                     |
                     v
              Context Builder
                     |
                     v
               Llama 3 8B
                     |
                     v
             Grounded Response
```

---

# 49. End-to-End Agent Flow

```text
USER QUESTION
      |
      v
    AGENT
      |
      |--- Understand request
      |
      |--- Select tool(s)
      |
      +------> Calculator
      |
      +------> Document Retriever
      |              |
      |              v
      |            FAISS
      |              |
      |              v
      |          Documents
      |
      +------> Web Search
      |
      +------> Wikipedia
      |
      +------> File Reader
      |
      +------> Python REPL
      |
      v
Combine tool results
      |
      v
Final response
```

---

# 50. What This Project Demonstrates

This project demonstrates practical experience with:

```text
✓ Retrieval-Augmented Generation
✓ Semantic Search
✓ Vector Databases
✓ Embeddings
✓ Document Processing
✓ Chunking Strategies
✓ Retrieval Evaluation
✓ Local Open-Source LLMs
✓ Ollama
✓ LangChain
✓ LangGraph
✓ Tool Calling
✓ Agentic AI
✓ Multi-step Reasoning
✓ Conversation Memory
✓ Error Recovery
✓ Execution Tracing
✓ Automated Testing
```

---

# 51. Interview Summary

A concise explanation of the project:

> "In Week 3, I extended my customer churn ML project with an enterprise knowledge assistant using RAG and agentic AI. For RAG, I built a complete pipeline that ingests TXT, Markdown and PDF documents, performs section-aware and recursive chunking, generates embeddings using all-MiniLM-L6-v2, stores them in FAISS, retrieves relevant chunks using semantic similarity, and generates grounded responses using a locally hosted Llama 3 8B model through Ollama.
>
> I also evaluated retrieval quality using content-aware Recall@K. Recall@3 was 62.5%, Recall@5 was 75%, and Recall@7 reached 100%, so I selected top-k=7 based on the evaluation.
>
> On top of RAG, I built an agent using LangChain/LangGraph and Qwen 2.5 7B. The agent has tools for document retrieval, calculations, web search, Wikipedia, file reading and Python execution. It can dynamically select multiple tools for a single request and maintain conversation state using thread-based in-memory memory.
>
> I also tested multi-tool execution, error recovery and execution tracing. The complete test suite currently has 34 passing tests."

---

# 52. Important Interview Questions

## Q1. What is RAG?

RAG stands for Retrieval-Augmented Generation.

Instead of asking the LLM to answer only from its pretrained knowledge, the system first retrieves relevant information from an external knowledge source and provides that information to the LLM as context.

```text
Question
   ↓
Retrieve
   ↓
Context
   ↓
LLM
   ↓
Answer
```

---

## Q2. Why use RAG?

RAG allows an application to work with private or changing information without retraining the LLM every time the documents change.

It can also reduce hallucination by grounding answers in retrieved context.

---

## Q3. Why use embeddings?

Embeddings convert text into numerical vectors that represent semantic meaning.

This allows the system to find documents that are semantically similar to a query rather than relying only on exact keyword matching.

---

## Q4. Why FAISS?

FAISS provides efficient similarity search over vectors and is simple to run locally.

It is appropriate for the current prototype and small document collection.

---

## Q5. Why chunk documents?

LLMs and embedding models work better when documents are divided into meaningful pieces.

Chunking improves retrieval granularity and helps control the amount of context sent to the LLM.

---

## Q6. Why overlap?

Overlap preserves context between neighboring chunks.

For example:

```text
Chunk 1: A B C D E
Chunk 2:       D E F G H
```

The overlapping content reduces the chance of losing information that crosses chunk boundaries.

---

## Q7. What is Recall@K?

Recall@K measures whether the relevant information is retrieved within the top K results.

For this project:

```text
Recall@3 = 62.50%
Recall@5 = 75.00%
Recall@7 = 100.00%
```

---

## Q8. Why did you choose top_k=7?

Because retrieval experiments showed that:

```text
Recall@7 = 100%
```

on the current evaluation dataset.

Therefore, `top_k=7` was selected based on measured performance rather than an arbitrary value.

---

## Q9. What is an agent?

An agent is an LLM-powered system that can dynamically decide which tools or actions are required to solve a user's request.

---

## Q10. RAG vs Agent?

RAG is primarily a retrieval-and-generation pattern.

An agent is a decision-making layer that can select and combine multiple tools.

In this project:

```text
RAG = knowledge retrieval
Agent = tool selection + orchestration
```

---

## Q11. Give an example of multi-tool execution.

For this question:

```text
What is SmartTech Co.'s market share according to the
SmartHome Hub document, and calculate what 35% of the
projected $135.3 billion market would be?
```

the agent selected:

```text
Document Retriever
+
Calculator
```

The document retriever found:

```text
SmartTech Co. = 35%
```

and the calculator computed:

```text
35% × $135.3 billion
=
$47.355 billion
```

---

## Q12. How do you reduce hallucination?

The RAG generation prompt explicitly instructs the LLM to:

* Use only retrieved context.
* Avoid outside knowledge.
* Avoid inventing facts.
* State when information is unavailable.
* Avoid fake citations.

However, prompt-based grounding is not a complete guarantee, so production systems should also use evaluation, guardrails and monitoring.

---

## Q13. How did you test the system?

The project uses Pytest.

Current result:

```text
34 passed
```

Tests cover:

```text
Document loading
Chunking
Embeddings
Vector store
Retrieval
Generation
Agent execution
Tools
Memory
Multi-step execution
Error recovery
Tracing
```

---

## Q14. How does the agent handle errors?

Tools return controlled error messages instead of crashing the application.

For example:

```text
100 / 0
```

returns:

```text
Error calculating expression: division by zero
```

The agent can then explain the problem to the user.

---

# 53. Final Project Status

```text
RAG Pipeline                    COMPLETE
Document Ingestion              COMPLETE
Chunking                        COMPLETE
Embeddings                      COMPLETE
FAISS Vector Store              COMPLETE
Semantic Retrieval              COMPLETE
Retrieval Evaluation            COMPLETE
RAG Generation                  COMPLETE
Agent                           COMPLETE
Tool Calling                    COMPLETE
Multi-tool Execution            COMPLETE
Memory                          COMPLETE
Error Recovery                  COMPLETE
Execution Tracing               COMPLETE
Automated Tests                 34 PASSED
```

---

# 54. Final Results

## Retrieval

```text
Recall@3 = 62.50%
Recall@5 = 75.00%
Recall@7 = 100.00%
```

## Chunking

```text
Small          = 62.50%
Medium         = 62.50%
Large          = 62.50%
Large-Overlap  = 62.50%
XL             = 62.50%
XXL            = 62.50%
```

## Testing

```text
34 passed
1 warning
```

## Agent

```text
Multi-tool execution       ✓
Conversation memory        ✓
Error recovery             ✓
Execution tracing          ✓
RAG integration            ✓
```

---

# 55. Conclusion

This Week 3 implementation demonstrates an end-to-end enterprise-oriented GenAI architecture combining:

```text
RAG
+
Semantic Search
+
FAISS
+
Embeddings
+
Local LLM
+
Agentic AI
+
Tool Calling
+
Memory
+
Evaluation
+
Testing
```

The key architectural separation is:

```text
RAG
→ Finds and grounds knowledge.

Agent
→ Decides what action/tool is required.

LLM
→ Understands requests and generates responses.

Tools
→ Perform deterministic or external operations.
```

The system therefore moves beyond a simple chatbot toward a modular enterprise AI assistant capable of retrieving organizational knowledge and performing multiple types of tasks.
