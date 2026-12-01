# Final Reflection — PUSL3205 Practical Portfolio

## 1. Overview of Practical Journey
Across Labs 01 to 06, I worked through the progression of modern NLP and LLM systems—starting from traditional Bag-of-Words and TF-IDF classifiers (Lab 01), exploring everyday LLM prompting and limitations in class (Lab 02), building a character-level Transformer from scratch (Lab 03), fine-tuning a small language model with LoRA/QLoRA (Lab 04), designing a local RAG and Corrective RAG pipeline (Lab 05), and finally connecting local models to desktop tools, persistent memory, and Google Calendar APIs as AI agents (Lab 06).

## 2. Key Technical Lessons Learned

- **Representation and Data Quality Matter More Than Model Complexity (Labs 01 & 03):**
  In Lab 01, simple preprocessing choices—such as keeping negation words (*"not"*, *"no"*) instead of stripping them as stopwords, and fixing CSV quoting (`csv.QUOTE_NONE`)—had a bigger impact than switching classifiers. Building the tiny Transformer in Lab 03 made self-attention, positional encoding, and autoregressive loss curves concrete rather than abstract equations.
- **Fine-Tuning Trade-Offs on Limited Hardware (Lab 04):**
  Fine-tuning on a free Colab T4 GPU showed how LoRA/QLoRA makes adaptation feasible on consumer hardware, while also highlighting practical constraints such as dtype mismatches (`float32` vs 4-bit loading) and the risk of overfitting or formatting drift on small datasets.
- **Retrieval vs. Generation Failure Modes in RAG (Lab 05):**
  Extending the University RAG system with Lecture 5 techniques showed that adding more complexity does not automatically help a 3B model (`llama3.2:3b`). HyDE improved conceptual retrieval, whereas contextual compression accidentally stripped short PDF table rows (e.g., module code `CS302.3`), and multi-hop prompting failed when the small model refused instead of writing a sub-query. Corrective RAG (CRAG) eliminated hallucinations on unanswerable questions (`0.000`), but introduced a `28.6%` false abstention rate and more than doubled latency (`6.3 s` to `14.7 s`).
- **Evaluation Metrics Need Manual Verification (Lab 05):**
  Inspecting `results/per_question.csv` revealed that the baseline's `0.750` automatic hallucination score was inflated by strict string matching in `is_abstention()`, which missed natural refusals like *"I don't have any information..."*. This reinforced why automatic benchmarks must always be checked against real model outputs.
- **Tool-Calling Reliability and Security in Agents (Lab 06):**
  In Lab 06, `llama3.2:3b` handled single-tool calls well once system prompts were tightened, but showed edge-case quirks—such as printing JSON examples instead of calling `search_files` when a folder path contained `"and"`, or over-calling `check_today_schedule` before a second tool was bound. Integrating SQLite long-term memory, Lab 05's ChromaDB store, and OAuth 2.0 Google Calendar APIs also showed how important it is to keep secrets (`credentials.json`, `token.json`) out of version control.

## 3. Challenges and Overall Growth
The main challenge throughout the module was working within local 3B-model and free-tier GPU constraints, which forced careful debugging of prompts, chunking, and tool schemas rather than relying on larger cloud APIs. Maintaining separate feature branches and incremental commits on GitHub also improved how I organize experiments, document failures honestly, and keep code reproducible.

Overall, these practicals gave me a realistic understanding of when to use classical ML, fine-tuning, RAG, or tool-using agents—and why evaluation, grounding, and error analysis are just as important as building the pipeline itself.
