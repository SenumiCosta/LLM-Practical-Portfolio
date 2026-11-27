# Lab 04: Fine-Tuning an LLM using LoRA / QLoRA

## Objective
Fine-tune a small instruction-tuned LLM on a domain-specific Q&A dataset using QLoRA, and compare the original and fine-tuned models on the same questions, including questions that were not in the training data.

## Tools and Environment
- Google Colab with a Tesla T4 GPU (14.6 GB)
- transformers, datasets, peft, trl (SFTTrainer), accelerate, bitsandbytes

## Tasks and Implementation
Notebook: [`notebooks/lab04_finetune.ipynb`](notebooks/lab04_finetune.ipynb)

| Step | What was done |
|---|---|
| 1. Libraries | Installed transformers, datasets, peft, trl, accelerate and bitsandbytes |
| 2. GPU | Tesla T4, 14.6 GB |
| 3. Model | `Qwen/Qwen2.5-0.5B-Instruct`, loaded in 4-bit (NF4) |
| 4. Dataset | 36 Q&A pairs about a fictional computer shop, "PixelPoint Computers" in Kandy ([`results/pixelpoint_qa.jsonl`](results/pixelpoint_qa.jsonl)) |
| 5. LoRA | r = 16, alpha = 32, dropout = 0.05, applied to all attention and MLP layers |
| 6. Training | TRL `SFTTrainer`, 8 epochs, batch size 4, learning rate 2e-4 |
| 7–8. Testing | 12 questions (5 paraphrased from training, 4 unseen, 3 in Singlish/Sinhala) asked to both models |

## Results and Evidence

| Metric | Value |
|---|---|
| Trainable parameters | 8,798,208 of 502,830,976 (1.75%) |
| Training time | 46 seconds (72 steps) |
| Peak GPU memory | 0.85 GB |
| Training loss | 2.59 → 0.064 |

![Training loss](screenshots/finetune_loss.png)

**Base vs fine-tuned (checked manually):**

| Group | Base | Fine-tuned |
|---|---|---|
| Seen (paraphrased) | 0 / 5 | 3 / 5 |
| Unseen | 0 / 4 | 2 / 4 |
| Singlish / Sinhala | 0 / 3 | 1 / 3 |
| Total | 0 / 12 | 6 / 12 |

The automatic keyword check gave base 2/12 and fine-tuned 7/12, but some of those were false positives.

**Example answers:**

| Question | Base | Fine-tuned |
|---|---|---|
| I'm a university student. Do I get any discount? | "We offer many discounts to students..." | "Yes. University students get a 5% discount..." ✓ |
| Do you have the HP Victus 16 in stock? | "Yes, we do have the HP Victus 16 in stock." ✗ | "I don't have live stock information. Please email support@pixelpoint.example..." ✓ |
| Who is the owner of the shop? | "I am the owner of PixelPoint Computers." ✗ | "The owner is Mr. Natarajan..." ✗ |
| How long is the warranty for a new laptop? | "2 to 5 years" ✗ | "6 months" ✗ |

Full results: [`results/comparison_results.csv`](results/comparison_results.csv)

![GPU info](screenshots/gpu_info.png)
![Comparison](screenshots/comparison.png)

## Observations
- QLoRA trained only 1.75% of the parameters in 46 s with under 1 GB of GPU memory.
- The base model made up answers instead of saying it didn't know.
- The fine-tuned model learned the style and some facts, but mixed up others and invented new details.
- A loss of 0.064 on 36 examples shows overfitting.
- Neither model handled Sinhala.
- The keyword metric gave some false positives, so manual checking was needed.
- Challenges: the T4 does not support bfloat16 operations, which caused two training errors. Loading the model in float32 and turning off fp16 fixed it.

## Learning Outcomes
- Learned how QLoRA works: the base model is frozen in 4-bit and only small LoRA adapters are trained.
- Used TRL's SFTTrainer to fine-tune with chat-format data.
- Learned that fine-tuning is better for changing style and behaviour than for adding facts. For facts that change, RAG is a better option.
- Learned that GPU type affects which precision settings work.
- Learned that simple automatic metrics can miss wrong answers, so human checking is important.

## References
- Hu, E.J. et al. (2022) 'LoRA: Low-rank adaptation of large language models', *International Conference on Learning Representations (ICLR)*.
- Dettmers, T., Pagnoni, A., Holtzman, A. and Zettlemoyer, L. (2023) 'QLoRA: Efficient finetuning of quantized LLMs', *Advances in Neural Information Processing Systems*, 36.
- Qwen Team (2024) *Qwen2.5 Technical Report*. arXiv:2412.15115.
- Hugging Face (2026) *TRL SFTTrainer documentation*. Available at: https://huggingface.co/docs/trl/sft_trainer

## AI Use Declaration
Claude (Anthropic) was used for technical guidance, debugging, code generation with lecturer approval, and help writing documentation. The shop in the dataset is fictional. All experiments were run by me, and all results come from my own runs.