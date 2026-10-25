## reddit-writer: Reddit-style comment generator

Fine-tuned Qwen2.5-1.5B-Instruct (QLoRA, rank 16) on 18,500 balanced comments from the Kaggle dataset "1 million Reddit comments from 40 subreddits" (CC0). Validation loss 3.20 -> 2.49. Trained in 98 minutes on an RTX 4050 6 GB.

### Run it (needs only Ollama, https://ollama.com/download)
1. Download `reddit-writer.q4_k_m.gguf` (0.99 GB) and `Modelfile` from this release into one folder.
2. In that folder: `ollama create reddit-writer -f Modelfile`
3. `ollama run reddit-writer "Write a Reddit comment for r/AskReddit."`

### Evaluation (10 subreddits x 4 prompts, same prompts for every model)
| Model | subreddit style match | length error (words) | diversity |
|---|---|---|---|
| qwen3.5:4b (stock) | 0.525 | 54.6 | 0.881 |
| reddit-writer (this release) | 0.425 | 33.8 | 0.879 |

The fine-tuned model writes at realistic Reddit length and register; the stock 4B stays on topic better. Full samples, data analysis and the plan are in the repository README and `outputs/`.
