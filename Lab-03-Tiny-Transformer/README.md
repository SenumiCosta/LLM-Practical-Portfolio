# Lab 03: Developing a Tiny Transformer Language Model

## Objective
Build a small GPT-style (decoder-only) transformer from scratch in PyTorch, train it on the TinyStories dataset for next-character prediction, evaluate it with loss and perplexity, generate stories, and study how model settings affect performance.

## Tools
Python 3.10, PyTorch 2.14 (CPU), Hugging Face `datasets`, NumPy, Matplotlib, pandas, tiktoken

## Tasks and Implementation
Notebook: [`notebooks/lab03_tiny_transformer.ipynb`](notebooks/lab03_tiny_transformer.ipynb)

| Task | What was done |
|---|---|
| 1. Load dataset | Streamed 2,000 train and 200 validation stories from `roneneldan/TinyStories` (no full download) |
| 2. Preprocess | Character-level tokenization, vocabulary of 80 symbols |
| 3. Training data | Input/target sequences shifted by one character, block size 128, batch size 32 |
| 4. Architecture | Token + positional embeddings, masked multi-head self-attention, feed-forward, residual connections, pre-layer norm |
| 5. Initialize | 4 layers, 4 heads, 128-dim embeddings, 828,752 parameters, AdamW (lr 1e-3), cross-entropy loss |
| 6. Train | 3,000 iterations on CPU (~18 min) |
| 7. Monitor | Train/validation loss recorded every 300 iterations and plotted |
| 8. Evaluate | Validation loss and perplexity |
| 9. Generate | "Once upon a time" and other prompts at temperatures 0.5, 1.0 and 1.5 |
| 10. Experiments | Compared 1, 2 and 4 layers and 1, 2 and 4 heads at 900 iterations |
| 11. Save | Saved weights, config and vocabulary, then reloaded and tested |
| Extension | Compared English, Sinhala and Singlish tokenization with GPT-4 / GPT-4o tokenizers |

## Results and Evidence

![Loss curve](results/loss_curve.png)

| Metric | Value |
|---|---|
| Initial loss | 4.56 (random guess = ln 80 = 4.38) |
| Final train loss | 1.084 |
| Final validation loss | 1.046 |
| Validation perplexity | **2.85** (random baseline: 80) |

**Generated sample (temperature 0.5):**
> Once upon a time, there was a little girl who loved to take a name of special the great the man. He saw a friendly and called all the forever she went to the park...

More samples: [`results/generated_samples.txt`](results/generated_samples.txt)

**Experiments (900 iterations):**

| Layers | Heads | Params | Val loss | Time |
|---|---|---|---|---|
| 1 | 4 | 235K | 1.626 | 85 s |
| 2 | 2 | 433K | 1.472 | 138 s |
| 4 | 1 | 829K | 1.357 | 231 s |
| 4 | 4 | 829K | 1.359 | ~300 s |

**Tokenizer extension:**

| Tokenizer | English | Sinhala | Singlish |
|---|---|---|---|
| GPT-4 (cl100k_base) | 13 | 82 (6.3×) | 21 (1.6×) |
| GPT-4o (o200k_base) | 12 | 23 (1.9×) | 19 (1.6×) |

Saved model: `results/tiny_transformer.pt`

## Observations
- The model learned TinyStories vocabulary, names and grammar, but cannot produce a coherent story. Low perplexity (2.85) did not mean meaningful text.
- Temperature controls a clear trade-off: 0.5 gives repetitive but valid text, and 1.5 gives nonsense.
- Depth mattered much more than the number of attention heads at this scale.
- Training cost grows quickly. A model of under 1M parameters took about 18 minutes on CPU, which shows why LLM pre-training requires large GPU clusters.
- The dataset contains encoding errors (characters such as "â€™"), which become extra vocabulary symbols.
- **Tokenization unfairness:** a Sinhala sentence costs 6.3× more tokens than English with the GPT-4 tokenizer, because Sinhala characters are split into UTF-8 byte fragments. A character-level vocabulary built from English text cannot represent Sinhala at all.
- **Challenges:** the kernel restarted overnight and all in-memory results were lost. A checkpoint cell was added after training so results can be reloaded without retraining.

## Learning Outcomes
- Implemented every part of a decoder-only transformer myself and understood the role of each one (attention, masking, residuals, layer norm, positional embeddings).
- Understood next-token prediction as the pre-training objective of LLMs, and perplexity as a metric.
- Learned how depth, heads, training length and sampling temperature affect quality and cost.
- Learned that tokenizer design decides how efficiently, or whether at all, a model can handle a language. This is a key issue for Sinhala.

## References
- Vaswani, A. et al. (2017) 'Attention is all you need', *Advances in Neural Information Processing Systems*, 30.
- Eldan, R. and Li, Y. (2023) 'TinyStories: How small can language models be and still speak coherent English?', *arXiv preprint* arXiv:2305.07759.
- Petrov, A., La Malfa, E., Torr, P. and Bibi, A. (2023) 'Language model tokenizers introduce unfairness between languages', *Advances in Neural Information Processing Systems*, 36.
- Karpathy, A. (2023) *nanoGPT* [Source code]. Available at: https://github.com/karpathy/nanoGPT (the model structure follows this widely used educational design).

## AI Use Declaration
Claude (Anthropic) was used for technical guidance, debugging (kernel restart, missing packages), code generation with lecturer approval, and help writing documentation. All code was run by me, and all results come from my own runs.