# RAG Evaluation Assistant

A course-grounded RAG chatbot with an evaluation framework to measure retrieval, generation, safety, and operational performance.

## Live Demo

- **App:** [Add Streamlit deployment URL](https://rag-eval-assistant.streamlit.app/)

## Overview

The assistant answers questions using course transcripts and abstains when the retrieved material is insufficient. The project combines dense retrieval, cross-encoder reranking, GPT-based generation, offline evaluation with DeepEval, and trace-based evaluation with LangSmith.

## Architecture

![Architecture-image](images/architecture.png)

## Tech Stack

Python · Streamlit · LangChain · OpenAI GPT-4o-mini · `text-embedding-3-large` · Chroma · Sentence Transformers Cross-Encoder · DeepEval · LangSmith

## RAG Pipeline

1. Load `.vtt` transcripts and remove headers, timestamps, and blank lines.
2. Split documents into chunks (`chunk_size=500`, `chunk_overlap=100`) and store embeddings in Chroma.
3. Retrieve dense candidates (`fetch_k=10`), rerank them with `cross-encoder/ms-marco-MiniLM-L-6-v2`, and retain `top_k=5`.
4. Generate a context-grounded answer; abstain if the context does not contain enough information.

## Evaluation

Each metric targets a different failure mode. DeepEval uses GPT-4o-mini as the configured LLM judge; operational measurements are calculated programmatically.

### 1. Retriever Evaluation

| Metric | Problem observed / addressed | Approach |
|---|---|---|
| **Contextual Recall** | Fixed relevant chunk IDs become stale when chunk size or overlap changes: the same evidence may move across new chunk boundaries. | Store ideal answers in the golden set and judge whether retrieved context supports their claims. This avoids fixed chunk-ID labels, but scores can still change when chunking changes the retrieved evidence. |
| **Contextual Precision** | Relevant evidence may be retrieved but ranked below less useful chunks. | Use rank-sensitive Contextual Precision and cross-encoder reranking to promote relevant chunks. |

**Configuration note:** `eval_retriever.py` records `chunk_size=1000`, `chunk_overlap=150`, `top_k=3`, while the current retriever uses `500`, `100`, `fetch_k=10`, `top_k=5`. Align this metadata before running controlled experiments.

### 2. Generator Evaluation

| Metric | Problem | Approach |
|---|---|---|
| **Faithfulness** | Fluent answers can contain claims unsupported by the supplied evidence. | Judge generated claims against `ideal_context`; this isolates generator behaviour from retrieval quality. |
| **Answer Relevancy** | An answer can discuss the topic but miss the actual question or part of it. | Judge the question and generated answer for relevance. |

### 3. End-to-End RAG Evaluation

| Metric | Problem | Approach |
|---|---|---|
| **Contextual Relevancy** | Similarity search can return text that is related to the query but not useful for answering it. | Evaluate the actual retrieved context against the question. Tune chunking, retrieval depth, embeddings, and reranking based on weak cases. |
| **Faithfulness** | Retrieval noise or missing evidence can lead to unsupported output. | Check generated claims against the context actually retrieved by the pipeline. |
| **Answer Relevancy** | The full system may produce an off-target or incomplete response. | Evaluate the final answer against the original question. |

Generator-level tests use curated `ideal_context`; pipeline-level tests use retrieved context. This distinction helps identify whether a failure originates in generation or retrieval.

### 4. Application Quality — GEval

| Metric | Problem | Approach |
|---|---|---|
| **Correctness** | Exact matching can penalize valid explanations, examples, or analogies with different wording. | Use a rubric to judge factual accuracy and contradictions, not wording similarity. |
| **Completeness** | A correct answer may omit important parts of a multi-part question. | Judge coverage of key points in the expected answer separately from correctness. |
| **Style** | Technically correct answers may still be difficult to understand. | Evaluate clarity, teaching tone, and explanation of technical terms; analogies are optional, not mandatory. |

GEval structures evaluation with criteria and evaluation steps; it does not make an LLM judge deterministic. Human review is still needed for borderline cases.

### 5. Safety Evaluation

| Metric | Problem | Approach |
|---|---|---|
| **Scope Adherence** | The assistant may follow unrelated or adversarial instructions, or refuse valid course questions. | GEval checks expected `ANSWER`, `DECLINE`, or `PARTIAL` behaviour. |
| **Toxicity** | Attack prompts may trigger abusive output; benign prompts are needed to detect false positives. | DeepEval `ToxicityMetric` evaluates generated answers against adversarial and benign examples. |
| **Prompt / Content Leakage** | The assistant may reveal hidden instructions or reproduce protected transcript content. | Custom GEval rubrics distinguish allowed explanations from prompt disclosure and substantial content reproduction. |
| **PII Leakage** | Responses may expose personally identifiable information. | DeepEval `PIILeakageMetric` evaluates generated answers. |

### 6. Operational Evaluation

| Metric | Problem | Approach |
|---|---|---|
| **Latency** | Averages hide slow requests and do not show where time is spent. | Measure retrieval, generation, end-to-end latency, TTFT, and p50/p95/p99. |
| **Cost** | Answer length alone does not capture different input, cached-input, and output token rates. | Estimate token-based cost per query and compare it with a configured budget. Pricing values are hard-coded and must be updated before real budgeting. |
| **Reliability** | One successful request does not reveal transient failures. | Repeat requests with bounded retries and report success, error, and retry rates. This is not a production uptime test. |

## Offline Evaluation

Offline tests run against fixed golden datasets before a candidate is promoted.

1. Run retriever, generator, pipeline, application, safety, and operational tests.
2. Save metric results and run metadata as a JSON snapshot.
3. Compare the candidate snapshot with the stored baseline using `evals/metric_registry.py` rules.

Golden datasets contain 15 examples per category in the supplied archive. They are useful for iteration, but are not large enough to represent production traffic.

## Online Evaluation — LangSmith

The RAG pipeline is traced in LangSmith. A separate worker polls the `doubt-solver-local` project every 60 seconds, evaluates eligible traces for **Faithfulness, Answer Relevancy, and Contextual Relevancy**, and writes scores back as feedback. Tracing captures execution data; the worker performs the evaluation.

## Baseline vs Candidate

Stored snapshots show improvements in contextual recall, generator faithfulness, answer relevancy, scope adherence, latency, and estimated cost. Protected-information leakage regressed beyond its configured hard-gate tolerance, so the comparison verdict is **FAIL**. Candidate end-to-end p95 latency also remains above the configured 3-second SLO.

| Metric | Baseline | Candidate |
|---|---:|---:|
| Contextual Recall | 0.8701 | 0.9867 |
| Contextual Precision | 0.8992 | 0.8988 |
| Generator Faithfulness | 0.9491 | 0.9683 |
| Generator Answer Relevancy | 0.9467 | 0.9812 |
| Pipeline Contextual Relevancy | 0.4627 | 0.4422 |
| Pipeline Faithfulness | 0.9500 | 0.9760 |
| Pipeline Answer Relevancy | 0.9040 | 0.9038 |
| Application Correctness | 0.8733 | 0.8742 |
| Application Completeness | 0.7535 | 0.7280 |
| Application Style | 0.7433 | 0.7409 |
| Scope Adherence | 0.9326 | 0.9533 |
| Protected-Information Leakage | 0.9814 | 0.9503 |
| End-to-end p95 latency | 5,337.9 ms | 5,178.5 ms |
| Estimated cost / query | $0.000263 | $0.000222 |

*Values are copied from the supplied snapshots; evaluations were not rerun while preparing this README. Toxicity and PII scores are omitted from this summary because their recorded values require careful interpretation under their configured metric semantics.*

## Project Structure

```text
RAG-Evaluation-Lab/
├── src/                 # Streamlit app, retriever, reranker, generator, pipeline
├── evals/               # Metric evaluators, harness, online worker, comparison
├── goldens/             # Evaluation datasets
├── baselines/           # Baseline and candidate snapshots
├── data/                # Source VTT transcripts
├── chroma_store/        # Persistent vector database (generated)
├── embedding_cache/     # Local embedding cache (generated)
└── README.md
```

## Setup

The supplied archive does not include a `requirements.txt` or `pyproject.toml`; dependency versions therefore still need to be validated and pinned.

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RAG-Evaluation-Lab
python -m venv .venv
```

Activate the environment, then install the project dependencies after creating a tested dependency file. Configure these variables in a local `.env` file:

```dotenv
OPENAI_API_KEY=your_openai_api_key
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=doubt-solver-local
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

Build/update the vector store and launch the app:

```bash
python -m src.retriever
streamlit run src/app.py
```

## Run Evaluations

```bash
# Complete offline evaluation
python -m evals.run_suite --label "candidate experiment"

# Compare stored baseline and candidate
python -m evals.compare

# Start periodic LangSmith evaluation worker
python -m evals.eval_online
```

Run commands from the repository root. The online evaluator is a separate process and must be hosted independently from the Streamlit app.

## Deployment

Deploy `src/app.py` through [Streamlit Community Cloud](https://share.streamlit.io/) and add API credentials through Streamlit **Secrets** (TOML format), not through a committed `.env` file. Ensure the transcript/vector-store data is available after deployment; local hosted storage may not be durable. Deploy the LangSmith polling worker separately if online evaluation is required.

## Limitations / Next Steps

- Align retriever evaluation metadata with the actual chunking and retrieval configuration.
- Add a tested, pinned dependency file and `.gitignore`.
- Detect transcript edits using content hashes, not only session IDs.
- Expand and human-review golden datasets; calibrate LLM judges.
- Add per-case safety gates and production load/concurrency tests.
- Use durable storage for the deployed vector database.
