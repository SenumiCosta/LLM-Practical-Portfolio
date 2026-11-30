# Lab 05 Technical Report: Enhanced University RAG System

## 1. Background and Limitations of the Baseline System
Our baseline University RAG app (`rag_pipeline.py`) uses ChromaDB for dense vector search (`k=10`), reranks the results with `BAAI/bge-reranker-base`, and generates answers using `llama3.2:3b` running locally on Ollama. For simple questions from the student handbook it works fine, but while testing it we ran into a few clear problems:

- Exact module codes (like `CS302.3`) or short table entries can be missed by dense embeddings alone.
- Even when the retrieved chunks do not really answer the question, the model still tries to generate a response or adds general advice that is not in the PDF.
- There is no step to check whether the final answer actually matches the retrieved text.

## 2. What We Changed (Proposed System)
To improve on the baseline while keeping everything 100% local, we added two main parts (shown in `screenshots/architecture.png`):

### Advanced Retrieval (`advanced_rag.py`, `app.py`)
- Combined ChromaDB dense search with `BM25` keyword search using Reciprocal Rank Fusion (`k=60`), then reranked the top 15 results with `BAAI/bge-reranker-base` (keeping chunks scoring above `0.1`).
- Added sidebar toggles in Streamlit for Query Expansion, HyDE, Multi-hop retrieval, and Contextual Compression so we could test each technique separately and see the pipeline steps.
- Added multi-PDF upload with SHA-256 hash checks in `ingest.py` so duplicate PDFs are not re-indexed.

### Corrective RAG (`crag/corrective.py`, `app_crag.py`)
- Before generating an answer, the model grades each retrieved chunk as `yes` (1.0), `partial` (0.5), or `no` (0.0). If the chunks are weak, it rewrites the query and searches again with a larger `k`. If no relevant chunks are found, it abstains.
- After generating an answer, CRAG checks each sentence against the evidence using word-pair (bigram) overlap and an LLM check. If a claim fails verification, it regenerates once and abstains (`abstain_unverified`) if it still fails.

## 3. Evaluation Setup and Dataset
We tested Baseline RAG vs Corrective RAG using 11 questions saved in `evaluation/dataset.jsonl` and run with `evaluation/run_eval.py`. The supporting documents were the **University Student Handbook** and the **Week 5 Lecture Notes**.

The 11 questions include both normal answerable questions (module codes, degree aims, lecture topics) with reference answers, and out-of-scope questions (hostel fees, Quantum Machine Learning, Vice-Chancellor's phone number) to check if the model hallucinates. All results were saved to `results/summary.csv`, `results/per_question.csv`, and `results/comparison.png`.

## 4. Results and Findings

| Metric | Baseline | Corrective (CRAG) |
|---|---:|---:|
| Answer Accuracy | 0.857 | 0.571 |
| Hallucination on Unanswerable | 0.750 | 0.000 |
| False Abstention | 0.000 | 0.286 |
| Avg Latency | 6.3 s | 14.7 s |

From both the evaluation run and manual UI testing, we noticed four main things:

1. **CRAG traded accuracy for safety:** CRAG had `0.000` hallucinations on unanswerable questions, but accuracy dropped from `0.857` to `0.571` because it falsely abstained on `28.6%` of valid questions (q02 compiler design and q04 degree aim). In `screenshots/08_crag_false_abstain_2.png`, CRAG retrieved `CS302.3 Cryptography` and generated the exact right answer, yet the verifier marked it as not supported even though its own reason said *"The evidence states CS302.3"*.
2. **Higher latency:** Because CRAG calls the LLM several times per question (grading, rewriting, generating, verifying, regenerating), average response time went up from `6.3 s` to `14.7 s`.
3. **Mixed results on advanced retrieval techniques:** HyDE (`05_hyde.png`) worked well for conceptual lecture questions. However, contextual compression (`03_hybrid_compression.png`) cut the context from 3507 down to 271 characters and dropped the short table row containing `CS302.3`. Multi-hop (`06_multihop.png`) also failed because `llama3.2:3b` generated a refusal message instead of a follow-up query.
4. **Prompting limits:** With query expansion (`04_query_expansion.png`), the rewrites were good, but when failing rules were not in the handbook, the model still added generic advice (*"consult your academic advisor"*) instead of sticking strictly to the documents.

## 5. Limitations
- **Small model as judge:** Using `llama3.2:3b` to verify its own answers is unreliable. The model sometimes contradicts its own explanation when picking `yes` or `no` in JSON, and the bigram overlap check fails when word order changes (for example, `CS302.3 Cryptography` in the table vs `Cryptography is CS302.3` in the answer).
- **Flaws in automatic evaluation:** Looking at `results/per_question.csv` manually showed that the baseline's `0.750` hallucination score was misleading. On q05 and q07, the baseline actually refused (*"I don't have any information about the monthly hostel fee"* and *"does not mention Quantum Machine Learning"*), but `is_abstention()` only looked for exact phrases like `"no information"` and `"not mentioned"`. Also, `unsupported_answer_rate` used CRAG's own `verify_answer()` function, which gave CRAG an unfair advantage.
- **Small test set:** 11 questions were enough to spot real failure cases, but a bigger test set with more table-based and multi-document questions would give more reliable averages.

## 6. Possible Improvements
- Update contextual compression so short lines and module codes (plus the lines right next to them in tables) are not removed.
- Ask the CRAG verifier to write its reason before the `yes`/`no` label in JSON, or use a stronger model for verification.
- Evaluate answers with a separate judge or human check instead of simple keyword matching in `is_abstention()`.