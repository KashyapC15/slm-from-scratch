import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from slm.model import GPT, IGNORE_INDEX, ModelConfig, RMSNorm, apply_rope, rope_table  # noqa: E402

CFG = ModelConfig(vocab_size=64, context=32, d_model=32, n_layers=2, n_heads=4, d_ff=64)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def batch(b=2, t=16):
    return torch.randint(0, CFG.vocab_size, (b, t), generator=torch.Generator().manual_seed(1))


def test_param_count_matches_formula(model):
    assert model.num_params() == CFG.num_params()


def test_shipped_config_is_in_target_range():
    cfg = ModelConfig.from_json(Path(__file__).parents[1] / "configs" / "model-14m.json")
    assert GPT(cfg).num_params() == cfg.num_params() == 13_767_552
    assert ModelConfig(**cfg.to_dict()) == cfg


def test_invalid_configs_rejected():
    with pytest.raises(ValueError):
        ModelConfig(d_model=32, n_heads=5)
    with pytest.raises(ValueError):
        ModelConfig(d_model=12, n_heads=4)


def test_initial_loss_is_uniform_guessing(model):
    x = batch(8, 32)
    logits, loss = model(x[:, :-1], x[:, 1:])
    assert logits.shape == (8, 31, CFG.vocab_size)
    assert loss.item() == pytest.approx(math.log(CFG.vocab_size), abs=0.3)


def test_model_cannot_see_the_future(model):
    x = batch()
    changed = x.clone()
    changed[:, 10:] = (changed[:, 10:] + 1) % CFG.vocab_size
    a, b = model(x)[0], model(changed)[0]
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5)
    assert not torch.allclose(a[:, 10:], b[:, 10:], atol=1e-3)


def test_attention_matches_written_out_formula(model):
    attn, x = model.blocks[0].attn, torch.randn(2, 8, CFG.d_model)
    cos, sin = model.cos[:8], model.sin[:8]
    head = CFG.d_model // CFG.n_heads
    q, k, v = (t.view(2, 8, CFG.n_heads, head).transpose(1, 2) for t in attn.qkv(x).chunk(3, -1))
    scores = apply_rope(q, cos, sin) @ apply_rope(k, cos, sin).transpose(-2, -1) / math.sqrt(head)
    scores = scores.masked_fill(torch.ones(8, 8).triu(1).bool(), -math.inf)
    expected = attn.out((scores.softmax(-1) @ v).transpose(1, 2).reshape(2, 8, -1))
    assert torch.allclose(attn(x, cos, sin), expected, atol=1e-5)


def test_rope_depends_only_on_distance():
    cos, sin = rope_table(8, 32, 10_000.0)
    q, k = torch.randn(8), torch.randn(8)
    dots = [apply_rope(q, cos[i], sin[i]) @ apply_rope(k, cos[i + 3], sin[i + 3]) for i in (0, 5, 20)]
    assert torch.allclose(torch.stack(dots), dots[0].expand(3), atol=1e-4)
    assert not torch.isclose(dots[0], q @ k, atol=1e-3)


def test_rmsnorm_does_not_overflow_in_fp16():
    out = RMSNorm(4)(torch.full((1, 4), 1000.0, dtype=torch.float16))
    assert out.dtype == torch.float16 and torch.allclose(out.float(), torch.ones(1, 4), atol=1e-2)


def test_ignored_targets_do_not_affect_loss(model):
    x = batch()
    y = x.roll(-1, 1)
    y[:, 8:] = IGNORE_INDEX
    assert torch.isclose(model(x, y)[1], model(x[:, :8], y[:, :8])[1], atol=1e-5)


def test_every_parameter_gets_a_gradient(model):
    x = batch()
    model(x, x.roll(-1, 1))[1].backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_overfits_one_batch_and_recites_it():
    torch.manual_seed(0)
    model, x = GPT(CFG), batch(4, 24)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss = model(x[:, :-1], x[:, 1:])[1]
        opt.zero_grad()
        loss.backward()
        opt.step()
    # the first token alone may be ambiguous, so prompt with four
    assert torch.equal(model.generate(x[:, :4], 20, temperature=0), x)


def test_generate(model):
    out = model.generate(batch(2, 4), CFG.context + 5)  # runs past the context window
    assert out.shape == (2, 4 + CFG.context + 5)
    first = model.generate(batch(1, 4), 1, temperature=0)[0, -1].item()
    assert model.generate(batch(1, 4), 10, temperature=0, stop_id=first).shape == (1, 5)
    assert model.train().generate(batch(), 1) is not None and model.training


def test_too_long_input_is_an_error(model):
    with pytest.raises(ValueError):
        model(batch(1, CFG.context + 1))
