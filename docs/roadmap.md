# Roadmap

Every phase ends with an exit check. Don't start the next phase until the current check passes.

| # | Phase | Output | Exit check |
|---|-------|--------|------------|
| 1 | Environment setup | `slm.env.setup()`, notebook `00` | GPU found, Drive write/read works, repo installs in Colab |
| 2 | Dataset engineering | Cleaned text shards on Drive, train/val split | Stats report: document count, character count, duplicates removed |
| 3 | Custom BPE tokenizer | `slm.tokenizer`, saved vocab and merges | Round-trip `decode(encode(x)) == x` on the val set; compression ratio reported |
| 4 | Transformer architecture | `slm.model` (decoder-only GPT) | Overfits one batch to near-zero loss; param count matches config |
| 5 | Pretraining | Checkpoints on Drive, loss curves | Val loss falls steadily; resumes cleanly after a disconnect; samples are coherent |
| 6 | Fine-tuning | Instruction or task-tuned checkpoint | Beats the base model on the held-out task set |
| 7 | Evaluation | Eval report | Perplexity, task metrics, qualitative samples |
| 8 | API and deployment | Inference API + GitHub release | `curl` returns a generation |

## Colab constraints that shape the design

- **Sessions die.** Free Colab disconnects after idle time and caps session length. Save checkpoints to Drive every N steps, and make training resumable from the start (Phase 5).
- **T4 GPU (16 GB, no bf16).** Train in fp16 with `GradScaler`. Target size: about 5–10M parameters (currently 6.9M).
- **Drive I/O is slow.** Copy dataset shards to `/content/work` at the start of each session; read from there.
- **Code lives in git, not in notebooks.** Notebooks clone the repo, `pip install -e .`, and call functions from `src/slm`.
