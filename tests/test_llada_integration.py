from types import SimpleNamespace

import pytest
import torch

from probllada.adapter import Adapter
from probllada.assets import MODEL_DIR, UPSTREAM
from probllada.llada import generate


@pytest.mark.skipif(not (MODEL_DIR / "config.json").exists(), reason="pinned model metadata unavailable")
def test_native_llada_adapter():
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=True)
    if config.d_model != 4096 or config.n_layers != 32:
        raise ValueError("Unexpected native LLaDA checkpoint configuration")
    config.d_model = 16
    config.n_layers = 4
    config.mlp_hidden_size = 32
    config.n_heads = config.n_kv_heads = 2
    config.vocab_size = config.embedding_size = 32
    config.max_sequence_length = 16
    config.mask_token_id = 31
    config.pad_token_id = config.eos_token_id = 30
    torch.manual_seed(42)
    model = AutoModel.from_config(config, trust_remote_code=True, init_params=True).eval()
    adapter = Adapter(model)
    tokens = torch.tensor([[1, 2, 31, 31, 30]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 0]])
    editable = torch.tensor([[False, False, True, True, False]])
    with torch.inference_mode():
        native = model(tokens, attention_mask=attention_mask)
        zero = torch.zeros_like(adapter.hidden(tokens, attention_mask=attention_mask))
        unchanged, output_var, _ = adapter.propagate(tokens, zero, attention_mask=attention_mask)
        result = adapter.analyse(tokens, native.logits.argmax(-1), editable, count=8, seed=7,
                                 matched=True, attention_mask=attention_mask)
    assert torch.equal(unchanged.logits, native.logits)
    assert torch.equal(result["output"].logits, native.logits)
    assert output_var.count_nonzero() == 0
    assert result["final"].count_nonzero() > 0
    assert len(result["layer_scores"]) == 3


@pytest.mark.skipif(not (UPSTREAM / "llada" / "generate.py").exists(), reason="official generation source unavailable")
def test_official_generation_wrapper():
    class Predictor:
        device = torch.device("cpu")
        config = SimpleNamespace(mask_token_id=5, eos_token_id=4)

        def __call__(self, tokens, **kwargs):
            logits = torch.zeros((*tokens.shape, 6))
            logits[..., 3] = 1
            return SimpleNamespace(logits=logits)

    class Tokenizer:
        def convert_tokens_to_ids(self, token):
            return 4

        def decode(self, tokens, **kwargs):
            return " ".join(map(str, tokens))

    result = generate(Predictor(), Tokenizer(), torch.tensor([[1, 2]]), length=8, steps=4)
    assert result["generated_ids"] == [3] * 8
    assert result["text"] == " ".join(["3"] * 8)
    assert result["forward_count"] == 4
