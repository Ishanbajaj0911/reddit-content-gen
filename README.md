# Reddit-style content generator: plan, data analysis and model choice

**Repository:** https://github.com/Ishanbajaj0911/reddit-content-gen (private)  
**Model weights:** GitHub release `v0.1.0` on the same repository: `reddit-writer.q8_0.gguf` (1.6 GB, recommended) with `Modelfile`, or `reddit-writer.q4_k_m.gguf` (0.99 GB, light) with `Modelfile-light`.  
**Run it:** download both files into one folder, then `ollama create reddit-writer -f Modelfile` and `ollama run reddit-writer "Write a Reddit comment for r/AskReddit."`

Task: build a content-generation model from the Kaggle dataset
"1 million Reddit comments from 40 subreddits" (smagnan), served through Ollama.

Everything below was produced against the real 1,000,000-row Kaggle CSV (`kaggle_RC_2019-05.csv`)
on this laptop: RTX 4050 6 GB, 16 GB RAM, Ollama 0.40, Python 3.12 via uv.

---

## 1. What the dataset is

| Fact | Value |
|---|---|
| Rows | 1,000,000 (exactly 25,000 per subreddit, 40 subreddits) |
| Columns | `subreddit` (category), `body` (text), `controversiality` (0/1), `score` (upvotes minus downvotes) |
| Period | May 2019 only (from pushshift.io) |
| Nulls | none |
| Duplicate bodies | 28,271 (2.8%) |
| Non-ASCII text | 19% of comments (emoji, curly quotes, Russian in r/Pikabu) |
| HTML escaping | bodies are HTML-escaped (`&gt;`, `&amp;`); the converter unescapes them |
| Licence | CC0 |
| Size | 71 MB zip on Kaggle, 109 MB as Parquet |

There is no timestamp, author, thread, or parent-comment column. That rules out "reply to this post"
training. The model can learn **subreddit-conditioned voice**, not conversation.

Subreddits: AskReddit, AmItheAsshole, Animemes, ChapoTrapHouse, FortNiteBR, Market76, MortalKombat,
Pikabu, RoastMe, Showerthoughts, SquaredCircle, The_Donald, apexlegends, asoiaf, aww, dankmemes,
freefolk, funny, gameofthrones, gaming, gonewild, hockey, leagueoflegends, marvelstudios, memes, movies,
nba, news, nfl, pics, politics, relationship_advice, soccer, teenagers, todayilearned, trashy,
unpopularopinion, videos, wallstreetbets, worldnews.

## 2. What the analysis found (full tables in `outputs/profile.md`, charts in `outputs/*.png`)

**Comments are short.** Median 15 words, mean 29. A third are under 10 words, under 5% exceed 100 words.
Consequence: a 1,024-token training context is plenty, and the generator must be told a target length
or it will drift toward one-liners.

| words percentile | 5% | 25% | 50% | 75% | 90% | 95% | 99% |
|---|---|---|---|---|---|---|---|
| | 4 | 8 | 15 | 32 | 65 | 96 | 203 |

**Score is a usable quality signal but heavy-tailed.** Median score 2, mean 11.5, max 35,619.
9% are at or below zero, 13% reach 10 or more, 3% reach 50 or more. Use `score >= 5` as the
"someone liked this" filter and weight sampling by sqrt(score). Do not train on the raw tail.

**Noise is low but real.** 4% contain a URL, 5% use Markdown, 2% are quote-replies, 1.8% look
like bots. All of these are filtered out in `scripts/02_prepare_sft.py`.

**Subreddits differ a lot in voice.** Median length ranges from 3 words (Pikabu) to 35
(AmItheAsshole, relationship_advice). Mean score ranges from 1 (Market76) to 30 (AskReddit).
That spread is exactly what the model should learn, so the subreddit name goes into every prompt.

**Three subreddits should be dropped, four flagged.**

| Subreddit | Problem | Decision |
|---|---|---|
| Pikabu | Russian-language community; an English generator should not train on it | drop |
| Market76 | Fallout 76 trade listings, 18% URLs, mean score 1 | drop |
| gonewild | NSFW, mean score 1.4 | drop |
| The_Donald, ChapoTrapHouse | both later quarantined/banned political communities, high toxicity | drop if output is for a brand; keep only for research |
| dankmemes | 27% of comments are links | keep, URL filter removes most |
| worldnews, news | 9-10% controversial | keep, but run a toxicity filter |

**Source-file caveat.** A public OpenML copy of this dataset (id 43504) exists but strips every
non-ASCII character, which destroys r/Pikabu and curly apostrophes. Use the Kaggle CSV. Note that
many Reddit users simply do not type apostrophes ("dont", "thats"); that is real style, not damage.

**Fine-tuning pool after filters:** 176,849 comments (8-300 words, no URL/bot/quote, score >= 5).
Balanced to 1,500 per subreddit across 37 subreddits, that gives **53,835 train / 1,665 validation
examples**, already built in `data/sft/`.

## 3. Step-by-step plan

Each step has a script in `scripts/`. Steps 0 to 3 and 6 run on the laptop. Step 4 runs on Kaggle's free GPU.

**Step 0. Environment (done).**
`uv sync` installs pandas, pyarrow, matplotlib, scikit-learn, ollama, datasets. Ollama is installed.
```powershell
uv sync
ollama pull qwen3.5:4b
```

**Step 1. Convert and profile (done).**
```powershell
uv run python scripts/00_arff_to_parquet.py C:\Users\ibaja\Downloads\archive\kaggle_RC_2019-05.csv data/reddit.parquet
uv run python scripts/01_profile.py data/reddit.parquet      # writes outputs/profile.md + charts
```

**Step 2. Build the instruction dataset (done, from the Kaggle CSV).**
Each example: system style card, user "Write a Reddit comment for r/X" (half the time with an idea
hint taken from the first sentence), assistant = the real comment. Filters, dedupe, balanced sampling.
```powershell
uv run python scripts/02_prepare_sft.py data/reddit.parquet data/sft --per-sub 1500 --min-score 5
# add --exclude "gonewild,Pikabu,Market76,The_Donald,ChapoTrapHouse" for brand-safe output
```

**Step 3. Baseline without training: few-shot prompting in Ollama.**
Six real high-score comments from the target subreddit go into the system prompt. This is the bar
the fine-tuned model must beat, and for many use-cases it is already good enough.
```powershell
uv run python scripts/03_baseline_ollama.py data/reddit.parquet --sub AskReddit --n 3
uv run python scripts/03_baseline_ollama.py data/reddit.parquet --model gemma3:4b --sub gaming --topic "a game that aged badly"
```

**Step 4. QLoRA fine-tune on Kaggle (about 1.5 to 2.5 h on a T4).**
Do not train on the 6 GB laptop GPU. On Kaggle the dataset is already attached and the GPU is free
(30 h/week). Upload `data/sft/` as a private Kaggle dataset, open a GPU T4 notebook, run
`pip install -U unsloth trl datasets`, paste `scripts/04_finetune_unsloth.py`. Settings: 4-bit base,
LoRA rank 16 on all attention and MLP projections, sequence 1,024, effective batch 16, 1 epoch,
learning rate 2e-4, loss only on the assistant turn. It ends by writing a `q4_k_m` GGUF (about 2.5 GB).
Download it. Switch the base with `BASE_MODEL=unsloth/gemma-3-4b-it` or
`unsloth/Llama-3.2-3B-Instruct` (and change the two chat-template markers in `train_on_responses_only`).

**Step 4b. Local fine-tune on the laptop (done).** Two runs, both with `scripts/07_finetune_local.py`:
a 0.5B pipeline check (plain LoRA, 6k examples, 17 min) and the real local model, Qwen2.5-1.5B-Instruct
with QLoRA (4-bit base, 18.5k balanced examples, 98 min). Each is merged, converted with
`tools/llama.cpp/convert_hf_to_gguf.py`, and imported into Ollama (`scripts/09_post_train_chain.sh`
automates convert -> import -> smoke test -> evaluation -> app check).
```powershell
uv run python scripts/07_finetune_local.py --base models/Qwen2.5-0.5B-Instruct --max-train 6000                      # check
uv run python scripts/07_finetune_local.py --base models/Qwen2.5-1.5B-Instruct --load-4bit --per-sub 500 --bs 2 --accum 8 --max-len 384 --out outputs/local_lora_1p5b
bash scripts/09_post_train_chain.sh
```

**Step 5. Import into Ollama on the laptop.**
```powershell
.\scripts\05_import_ollama.ps1 -Gguf .\outputs\gguf\unsloth.Q4_K_M.gguf
ollama run reddit-writer "Write a Reddit comment for r/Showerthoughts."
```

**Step 6. Evaluate: stock vs fine-tuned, same prompts.**
A TF-IDF + logistic-regression classifier trained on real comments guesses the subreddit of each
generated comment (style fidelity), plus length error and distinct-2 diversity, then prints samples.
```powershell
uv run python scripts/06_evaluate.py data/reddit.parquet --models qwen3.5:4b reddit-writer --n 10
```
Target: fine-tuned model clearly above the stock model on subreddit accuracy, length error under
10 words, distinct-2 not lower than the stock model. Then have two people blind-rate 50 pairs.

**Step 7. Ship.** `app.py` is a Streamlit UI over the generation engine in `generator.py`:
- plain-language model labels, subreddits grouped by category with a one-line description each, and the
  real median comment length shown for the chosen subreddit;
- best-of-N generation: several drafts per request, each scored for topic match (literal keyword overlap
  plus a semantic 0-10 rating by the general model), target length, and non-repetition; drafts with links,
  usernames, blocked terms or AI self-references are rejected; the best draft is shown with a copy button
  and the others in an expander;
- regenerate, save-to-history and CSV export.
```powershell
uv run streamlit run app.py                       # http://localhost:8501
uv run python scripts/11_eval_generator.py        # measures the engine on 20 user-style prompts
```

## 4. Which model

Constraints that decide it: 6 GB VRAM means a 4B-parameter model at 4-bit is the ceiling for
comfortable local inference (3.3 to 4 GB weights plus KV cache). Training happens on a 16 GB T4,
where QLoRA on a 4B model fits with the settings above.

| Model | Ollama tag | HF id for training | Weights (Q4) | Licence | Fit for this task |
|---|---|---|---|---|---|
| **Qwen3.5 4B** | `qwen3.5:4b` | `unsloth/Qwen3.5-4B` (a Base variant also exists) | 3.3 to 4.0 GB | Apache-2.0 | **Recommended.** Newest (Feb 2026), strongest 4B on general text, 256K context, Unsloth notebooks exist, same family at 0.8B/2B if you need smaller. Must be called with `think=False`. |
| Gemma 3 4B | `gemma3:4b` | `unsloth/gemma-3-4b-it` | 3.4 GB | Gemma licence | Runner-up. Very natural English prose, Kaggle notebook ready. Licence has use restrictions. |
| Llama 3.2 3B | `llama3.2:3b` | `unsloth/Llama-3.2-3B-Instruct` | 2.0 GB | Llama 3.2 licence | Fastest, most-tested Unsloth path (Colab and Kaggle notebooks). Slightly weaker writing. Pick if the 4B models feel slow. |
| Phi-4 mini 3.8B | `phi4-mini` | `microsoft/Phi-4-mini-instruct` | 2.5 GB | MIT | Good reasoning, but formal tone; poor match for casual Reddit voice. |
| Qwen3.5 2B / 0.8B | `qwen3.5:2b`, `qwen3.5:0.8b` | `unsloth/Qwen3.5-2B` | 1.3 to 3.1 GB | Apache-2.0 | Fallback if the 4B run goes out of memory, or for CPU-only deployment. |

**Verdict: fine-tune `unsloth/Qwen3.5-4B` with QLoRA on Kaggle, export GGUF q4_k_m, serve it in
Ollama as `reddit-writer`; keep stock `qwen3.5:4b` with few-shot prompting as the baseline.**
If the manager needs a permissive licence with no strings, Qwen3.5 (Apache-2.0) is also the safest.

## 4b. Results measured on this laptop (2026-10-25)

Three models were run in Ollama on the RTX 4050 and scored by `scripts/06_evaluate.py` on 10
subreddits x 4 prompts each (40 generations per model, zero-shot system prompt, same prompts for all).
`subreddit_acc` = share of generations that a TF-IDF classifier trained on real comments assigns to
the intended subreddit (style fidelity; chance is 0.025). `len_err` = mean absolute difference between
generated length and the real median length of that subreddit, in words. `distinct2` = lexical diversity.

| Model | What it is | subreddit_acc | len_err (words) | distinct2 |
|---|---|---|---|---|
| `qwen3.5:4b` | stock 4B, no training | **0.525** | 54.6 | **0.881** |
| `reddit-writer-small` | Qwen2.5-0.5B, LoRA, 6k examples (pipeline check) | 0.325 | 35.1 | 0.853 |
| `reddit-writer` | **Qwen2.5-1.5B, QLoRA, 18.5k examples, val loss 3.20 -> 2.49** | 0.425 | **33.8** | 0.879 |

Reading: fine-tuning taught the 1.5B model Reddit length and register (its comments are 20 words
closer to real length than the stock model, which writes essays), while the stock 4B is still better at
staying on the subreddit's topic because it is a much stronger base model. Neither local model beats
the other on everything. Full samples: `outputs/eval_results.md`; baseline few-shot samples:
`outputs/baseline_qwen3.5-4b.md`.

**Generation engine results (what a user of the app gets).** `scripts/11_eval_generator.py` runs 20
user-style prompts (subreddit + topic) through `generator.py` (best of 3 drafts, short length) and
scores the draft the app would show. Measured 2026-10-26:

| Mode | Topic keywords present | Topic relevance (judge >= 7/10) | Length in range | Style match | Rejected |
|---|---|---|---|---|---|
| General model + real examples | 95% | 95% | 100% | 45% | 0% |
| Fine-tuned reddit-writer | 80% | 100% | 95% | 55% | 0% |

Topic accuracy and length compliance exceed 90% in both modes once the engine picks the best of three
drafts. Style match (a classifier trained on real comments recognising the subreddit) stays near 50%:
it is the metric the base model's size limits, and only the 4B fine-tune is expected to move it.

**Final model delivered today: `reddit-writer`** (Ollama; shipped as GGUF q8_0 at 1.6 GB, recommended, and
Q4_K_M at 0.99 GB, light; files `outputs/reddit-writer.q8_0.gguf` and `outputs/reddit-writer.q4_k_m.gguf`, adapter in `outputs/local_lora_1p5b/adapter`). It is the
fine-tuned content generator that runs entirely on this laptop. For the highest-quality output right
now, the app also offers stock `qwen3.5:4b` with few-shot examples. The step that combines both
strengths is the Qwen3.5-4B QLoRA run on Kaggle (notebook ready, regenerated SFT data in `data/sft/`).

Known weakness found in testing: with the "starts from this idea" prompt the local models often echo
the idea and stop. Cause: half of the training prompts carried a hint that equalled the whole comment
when the comment was one sentence. `scripts/02_prepare_sft.py` now only adds a hint for multi-sentence
comments (24% of examples); the regenerated `data/sft/` should be used for the next training run.

Local training facts for the 6 GB card: QLoRA 1.5B at batch 2 x accumulation 8 x 384 tokens runs at
4.6 s/step and 5.8 GB; batch 4 spills to system memory and is 4x slower. 1 epoch over 18.5k examples
took 98 minutes.

## 5. Risks to raise with the manager

- Data is from May 2019: slang, memes and references are dated. Fine for style, bad for topical content.
- Contains toxic and political communities. Filter training data and filter outputs.
- Generated text imitates real users' comments. Do not post it to Reddit as if human-written.
- Political content is explicit (r/politics, r/The_Donald, r/ChapoTrapHouse). Decide with the manager whether those stay in.

## Project layout
```
scripts/00_arff_to_parquet.py   convert Kaggle CSV / OpenML ARFF -> Parquet
scripts/01_profile.py           EDA -> outputs/profile.md, outputs/*.png
scripts/02_prepare_sft.py       filters + balanced sampling -> data/sft/{train,val}.jsonl
scripts/03_baseline_ollama.py   few-shot generation with a stock Ollama model
scripts/04_finetune_unsloth.py  QLoRA on Kaggle/Colab, exports GGUF
scripts/05_import_ollama.ps1    GGUF -> ollama create reddit-writer
scripts/06_evaluate.py          stock vs fine-tuned metrics + samples
scripts/07_finetune_local.py    small-model LoRA on the laptop GPU (pipeline check)
scripts/08_to_gguf_and_import.ps1  merged HF checkpoint -> GGUF -> ollama create
notebooks/kaggle_finetune_qwen3.5_4b.ipynb  the real 4B run, ready to upload to Kaggle
app.py                          Streamlit generator UI
generator.py                    generation engine: best-of-N drafts, topic/length/safety scoring, judge
scripts/11_eval_generator.py    engine evaluation on user-style prompts -> outputs/eval_generator.md
data/reddit.parquet             1M rows from the Kaggle CSV, HTML-unescaped
data/sft/                       53,835 train / 1,665 val chat examples
outputs/profile.md, *.png       analysis results
```
