"""Frozen LLaDA loading and the pinned official mask-predict generation loop."""

import importlib.util
import time

import torch

from .assets import MODEL_DIR, UPSTREAM


def load_checkpoint():
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Load the full LLaDA checkpoint only in GPU mode")
    if torch.cuda.get_device_properties(0).total_memory < 38 * 1024 ** 3:
        raise RuntimeError("This run requires an A100-class card with at least 38 GiB VRAM")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModel.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": 0},
    ).eval().requires_grad_(False)
    return model, tokenizer


def official_generate():
    path = UPSTREAM / "llada" / "generate.py"
    spec = importlib.util.spec_from_file_location("probllada_official_generate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate


def prompt_ids(tokenizer, model, question):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)


@torch.inference_mode()
def generate(model, tokenizer, prompt, *, length=64, steps=16, callback=None):
    elapsed_forward = []
    cuda = prompt.is_cuda

    class Measured:
        device = model.device
        config = model.config

        def __call__(self, tokens, **kwargs):
            if cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            output = model(tokens, **kwargs)
            if cuda:
                torch.cuda.synchronize()
            elapsed_forward.append(time.perf_counter() - start)
            if not torch.isfinite(output.logits).all():
                raise FloatingPointError(f"Nonfinite LLaDA logits at denoising step {len(elapsed_forward)}")
            if callback is not None:
                callback(len(elapsed_forward) - 1, tokens, output.logits)
            return output

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    mask = model.config.mask_token_id
    result = official_generate()(
        Measured(), prompt, steps=steps, gen_length=length, block_length=length,
        temperature=0, cfg_scale=0, remasking="low_confidence", mask_id=mask,
    )
    if not torch.equal(result[:, :prompt.shape[1]], prompt):
        raise RuntimeError("Official generation modified the prompt")
    generated = result[0, prompt.shape[1]:].tolist()
    if mask in generated:
        raise RuntimeError("Official generation left mask tokens in the output")
    stop = {model.config.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")}
    end = next((i for i, token in enumerate(generated) if token in stop), len(generated))
    return {
        "text": tokenizer.decode(generated[:end], skip_special_tokens=True), "generated_ids": generated,
        "latency_s": time.perf_counter() - start, "total_sequence_length": result.shape[-1],
        "forward_count": len(elapsed_forward), "forward_seconds": elapsed_forward,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None,
    }
