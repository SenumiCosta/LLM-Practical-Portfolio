# LLM Practical Portfolio
PUSL3205 Large Language Models and Generative AI: laboratory portfolio

| Lab | Title | Folder |
|---|---|---|
| 01 | Sentiment Analysis Using Traditional ML | [Lab-01-Machine-Learning](Lab-01-Machine-Learning/) |
| 02 | LLMs in Everyday Life | coming soon |
| 03 | Tiny Transformer | coming soon |
| 04 | Fine-Tuning | coming soon |
| 05 | RAG Pipeline | coming soon |
| 06 | AI Agents | coming soon |

## Setup
    py -3.10 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt


| 04 | Fine-Tuning with LoRA/QLoRA | [Lab-04-Fine-Tune](Lab-04-Fine-Tune/) |

## Observations
- QLoRA trained only 1.75% of the parameters in 46 s with under 1 GB of GPU memory.
- The base model made up answers instead of saying it didn't know.
- The fine-tuned model learned the style and some facts, but mixed up others and invented new details.
- Loss of 0.064 on 36 examples shows overfitting.
- Neither model handled Sinhala.
- The keyword metric gave some false positives, so manual checking was needed.
- Challenges: the T4 does not support bfloat16 operations, which caused two training errors. Loading the model in float32 and turning off fp16 fixed it.
