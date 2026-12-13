# slm-project

A small language model built from scratch in PyTorch: custom BPE tokenizer, decoder-only Transformer, pretraining, fine-tuning, evaluation and an inference API.

**Platform:** Google Colab (training) · Google Drive (data and checkpoints) · Hugging Face Datasets (data sources) · GitHub (code)

## Layout

```
src/slm/        library code (imported by notebooks)
notebooks/      thin Colab notebooks, one per phase
configs/        model and training configs
docs/           roadmap and design notes
tests/          unit tests
```

Large files (datasets, checkpoints, tokenizer files) are kept in `MyDrive/slm-project/` on Google Drive, not in git.

## Quick start (Colab)

Open `notebooks/00_environment_setup.ipynb` in Colab and run all cells.

See [docs/roadmap.md](docs/roadmap.md) for the phase plan.
