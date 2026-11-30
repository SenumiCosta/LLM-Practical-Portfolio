# Lab 05: University RAG Pipeline and Corrective RAG

## Objective
In this lab I built a local RAG assistant that answers questions from university PDF documents using Ollama and ChromaDB. I then extended the app with multi-PDF upload, extra retrieval options from Lecture 5 (hybrid search, reranking, query expansion, HyDE, multi-hop, and contextual compression), and a Corrective RAG (CRAG) version for the group activity to test whether it reduces hallucinations.

## Architecture

```markdown [screenshots/architecture.png] ``` 
```markdown [results/comparison.png] ```


## Tools Used
- Ollama (`llama3.2:3b`, `qwen3-embedding:0.6b`)
- ChromaDB and `rank-bm25`
- `BAAI/bge-reranker-base` cross-encoder
- LangChain, PyMuPDF, and Streamlit (Python 3.12)

## How to Run

1. Set up the virtual environment and install packages:
```powershell
cd Lab-05-RAG-Pipeline
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Pull the models in Ollama:
```powershell
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

3. Put the university PDFs inside `data/` (or upload them from the Streamlit sidebar) and run ingestion:
```powershell
python ingest.py
```

4. Start the apps:
```powershell
# Main RAG + Advanced RAG app
python -m streamlit run app.py

# Corrective RAG app
python -m streamlit run app_crag.py
```

5. Run the evaluation script:
```powershell
python evaluation/run_eval.py
```

## What Was Built
- `ingest.py` reads the PDFs, cleans extra whitespace, splits them into 1000-character chunks (150 overlap), checks file hashes so the same PDF is not indexed twice, and stores the vectors in ChromaDB.
- `rag_pipeline.py` is the baseline pipeline. It retrieves the top 10 chunks from ChromaDB, reranks them with `bge-reranker-base` (threshold 0.1), and sends the top 3 chunks to `llama3.2:3b`.
- `advanced_rag.py` and `app.py` add the Lecture 5 features as sidebar toggles: hybrid search (ChromaDB + BM25 combined with RRF), query expansion, HyDE, multi-hop retrieval, and contextual compression. Users can also upload new PDFs directly from the sidebar.
- `crag/corrective.py` and `app_crag.py` implement Corrective RAG. Retrieved chunks are graded as `yes`, `partial`, or `no`. If the chunks are weak, the query is rewritten and retried. After generating an answer, each claim is checked against the evidence (word overlap + LLM check) and the system abstains if it cannot verify the answer.
- `evaluation/dataset.jsonl` and `evaluation/run_eval.py` test 11 questions (both answerable and unanswerable) on Baseline RAG vs CRAG.

## Results

### Baseline vs Corrective RAG (`results/summary.csv`)
| Metric | Baseline | Corrective (CRAG) |
|---|---:|---:|
| Answer Accuracy | 0.857 | 0.571 |
| Hallucination on Unanswerable | 0.750 | 0.000 |
| False Abstention | 0.000 | 0.286 |
| Avg Latency | 6.3 s | 14.7 s |

```markdown [screenshots/architecture.png] ``` 
```markdown [results/comparison.png] ```

> **Note:** Anyone can upload and test any PDF directly from the Streamlit sidebar. The benchmark in `evaluation/dataset.jsonl` was evaluated on the University Student Handbook and Week 5 Lecture Notes PDFs included in (Lab-05-RAG-Pipeline/evaluation/supporting_docs/)

### Screenshots
- `screenshots/01_upload.png` – Uploading and indexing the handbook PDF (37 chunks, 2 documents loaded).
- `screenshots/02_basic_rag.png` – Basic RAG finding the Cryptography module code (`CS302.3`, p.13).
- `screenshots/03_hybrid_compression.png` – Compression cut the context from 3507 to 271 characters and accidentally removed the short table row with `CS302.3`.
- `screenshots/04_query_expansion.png` – Query expansion created 3 good rewrites, though the model still gave generic advice ("consult your academic advisor") when fail rules were missing.
- `screenshots/05_hyde.png` – HyDE worked well on the Week 5 lecture question and pulled pages 17, 27, and 15.
- `screenshots/06_multihop.png` – Multi-hop failed because `llama3.2:3b` wrote a refusal sentence instead of a follow-up search query.
- `screenshots/07_not_found.png` – Unanswerable question about hostel fees was refused properly.
- `screenshots/08_crag_false_abstain_1.png` & `08_crag_false_abstain_2.png` – CRAG retrieved `CS302.3` and wrote the right answer, but the 3B verifier still rejected it.
- `screenshots/09_crag_abstain.png` – CRAG correctly abstained on the Vice-Chancellor's personal phone number.
- `screenshots/10_crag_answer.png` – CRAG verified and answered a valid handbook question.

More details on the testing and limitations are in [technical\_report.md](https://www.google.com/search?q=technical_report.md).

## Observations
- Adding more RAG steps did not always make answers better on a 3B model. HyDE helped on lecture questions, but contextual compression broke table lookups like `CS302.3`, and multi-hop struggled because the small model did not follow the query-splitting prompt properly.
- CRAG stopped hallucinations on unanswerable questions, but it became too strict. It rejected 2 correct answers (28.6% false abstention) and took more than twice as long per query (14.7 s vs 6.3 s).
- Checking `results/per_question.csv` by hand showed that the baseline's 0.75 hallucination score was mostly a bug in the evaluation script. The baseline actually said *"I don't have any information about the monthly hostel fee"* and *"does not mention Quantum Machine Learning"*, which are valid refusals, but `is_abstention()` only checked for phrases like `"no information"` and `"not mentioned"`.

## Learning Outcomes
- Built a working local RAG app with ChromaDB, Ollama, and Streamlit without using paid APIs.
- Practised hybrid retrieval (dense + BM25 + RRF), cross-encoder reranking, and CRAG verification.
- Saw first-hand how small models behave as judges and why automatic scores always need manual checking.
