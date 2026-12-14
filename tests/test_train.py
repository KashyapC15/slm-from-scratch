from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from slm.data import DataConfig, build  # noqa: E402
from slm.model import ModelConfig  # noqa: E402
from slm.tokenizer import Tokenizer  # noqa: E402
from slm.train import (  # noqa: E402
    BEST, SLOTS, TrainConfig, latest_checkpoint, load_model, load_tokens, lr_at, pretrain, tokenize_dataset, tokenizer_id,
    train_batch, val_batches,
)

CPU = torch.device("cpu")
MODEL = ModelConfig(vocab_size=32, context=16, d_model=16, n_layers=1, n_heads=2, d_ff=32)
CFG = TrainConfig(max_steps=20, batch_size=8, micro_batch=4, lr=1e-2, min_lr=1e-3, warmup_steps=4,
                  eval_every=5, eval_batches=2, log_every=5)


@pytest.fixture
def tokens():
    pattern = np.tile(np.arange(32, dtype=np.uint16), 60)  # predictable, so loss can fall
    return {"train": pattern, "val": pattern[:400]}


def run(tmp, tokens, cfg=CFG, **kw):
    return pretrain(MODEL, cfg, tokens, "tok", tmp / "ckpt", tmp / "work", CPU, torch.float32, **kw)


def weights(tmp):
    return latest_checkpoint(tmp / "ckpt")[0]["model"]


def test_resumed_run_is_identical_to_uninterrupted_run(tmp_path, tokens):
    whole = run(tmp_path / "a", tokens)
    run(tmp_path / "b", tokens, stop_at=7)  # between two scheduled checkpoints
    resumed = run(tmp_path / "b", tokens)
    assert resumed["resumes"] == [7] and whole["resumes"] == []
    assert [h["val"] for h in whole["history"]] == [h["val"] for h in resumed["history"]]
    a, b = weights(tmp_path / "a"), weights(tmp_path / "b")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_loss_falls_and_best_model_loads(tmp_path, tokens):
    state = run(tmp_path, tokens)
    vals = [h["val"] for h in state["history"]]
    assert state["step"] == 20 and [h["step"] for h in state["history"]] == [0, 5, 10, 15, 20]
    assert vals[-1] < vals[0] - 0.3 and state["best_val"] == min(vals)
    assert load_model(tmp_path / "ckpt" / BEST).num_params() == MODEL.num_params()


def test_falls_back_when_newest_checkpoint_is_cut_off(tmp_path, tokens):
    run(tmp_path, tokens, stop_at=10)  # leaves steps 5 and 10
    ckpt = tmp_path / "ckpt"
    newest = next(s for s in SLOTS if torch.load(ckpt / s)["step"] == 10)
    data = (ckpt / newest).read_bytes()
    (ckpt / newest).write_bytes(data[: len(data) // 2])
    ck, overwrite_next = latest_checkpoint(ckpt)
    assert ck["step"] == 5 and overwrite_next == newest
    state = run(tmp_path, tokens)
    assert state["step"] == 20 and state["resumes"] == [5]


def test_session_killed_mid_run_resumes_from_last_save(tmp_path, tokens, monkeypatch):
    import slm.train as t
    real = t.train_batch

    def dies(data, step, *a):
        if step == 13:
            raise KeyboardInterrupt
        return real(data, step, *a)

    monkeypatch.setattr(t, "train_batch", dies)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, tokens)
    monkeypatch.setattr(t, "train_batch", real)
    assert run(tmp_path, tokens)["resumes"] == [10]


def test_finished_run_does_not_train_again(tmp_path, tokens):
    first = run(tmp_path, tokens)
    assert run(tmp_path, tokens) == first


def test_refuses_to_mix_different_runs(tmp_path, tokens):
    run(tmp_path, tokens, stop_at=5)
    with pytest.raises(ValueError):
        run(tmp_path, tokens, replace(CFG, lr=5e-3))
    run(tmp_path, tokens, replace(CFG, micro_batch=8), stop_at=6)  # a memory setting may change


def test_gradient_accumulation_matches_one_big_batch(tmp_path, tokens):
    run(tmp_path / "a", tokens, stop_at=3)
    run(tmp_path / "b", tokens, replace(CFG, micro_batch=8), stop_at=3)
    a, b = weights(tmp_path / "a"), weights(tmp_path / "b")
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)


def test_batches(tokens):
    x, y = train_batch(tokens["train"], 3, CFG, 16, CPU)
    assert x.shape == (8, 16) and torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(x, train_batch(tokens["train"], 3, CFG, 16, CPU)[0])
    assert not torch.equal(x, train_batch(tokens["train"], 4, CFG, 16, CPU)[0])
    assert sum(len(a) for a, _ in val_batches(tokens["val"], CFG, 16, CPU)) == 8


def test_lr_schedule():
    assert lr_at(0, CFG) == pytest.approx(CFG.lr / 4)
    assert lr_at(4, CFG) == pytest.approx(CFG.lr)
    assert lr_at(CFG.max_steps, CFG) == pytest.approx(CFG.min_lr)


def test_shipped_config_loads():
    assert TrainConfig.from_json(Path(__file__).parents[1] / "configs" / "pretrain.json") == TrainConfig()


def test_tokenize_dataset(tmp_path):
    stories = [f"Once upon a time there was a cat number {i}." for i in range(8)]
    build(tmp_path / "d", tmp_path / "w", DataConfig(min_chars=5), {"val": stories[:2], "train": stories[2:]})
    tok = Tokenizer.train(stories, 300)
    meta = tokenize_dataset(tmp_path / "d", tok, tmp_path / "t", tmp_path / "w")
    data = load_tokens(tmp_path / "t", tmp_path / "local")
    assert len(data["train"]) == meta["tokens"]["train"]
    assert tok.decode(data["val"].tolist()) == "".join(s + "<|endoftext|>" for s in stories[:2])

    before = (tmp_path / "t" / "train.bin").stat().st_mtime_ns
    assert tokenize_dataset(tmp_path / "d", tok, tmp_path / "t", tmp_path / "w") == meta
    assert (tmp_path / "t" / "train.bin").stat().st_mtime_ns == before  # reused
    other = Tokenizer.train(stories, 280)
    assert tokenize_dataset(tmp_path / "d", other, tmp_path / "t", tmp_path / "w")["source"]["tokenizer"] == tokenizer_id(other)
