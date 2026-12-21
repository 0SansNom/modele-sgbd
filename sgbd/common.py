"""Shared helpers: model loading, corpus split, a transformer-block forward with MoE hooks."""
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

ROOT = Path(__file__).resolve().parent.parent
NAME = os.environ.get("SGBD_MODEL", "olmoe")
MODEL = ROOT / {"olmoe": "models/olmoe-mlx", "qwen3": "models/qwen3-30b-mlx"}[NAME]
DATA = ROOT / "data" if NAME == "olmoe" else ROOT / "data" / NAME
DATA.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))  # for make_corpus.PROMPTS


def load_model(lazy=False):
    """lazy=True: weights stay on disk until used, so a model larger than RAM can be opened."""
    model, tok = load(str(MODEL), lazy=lazy)
    return model, tok


def corpus(tok, split):
    """split: 'profile' (texts used to learn statistics) or 'eval' (held out)."""
    items = json.load(open(ROOT / "data" / "corpus.json"))
    from make_corpus import PROMPTS
    out = []
    for i, c in enumerate(items):
        held_out = i % 3 == 2  # one text per domain is kept for evaluation
        if (split == "eval") != held_out:
            continue
        prompt = c["prompt"] if NAME == "olmoe" else tok.apply_chat_template(
            [{"role": "user", "content": PROMPTS[i][1]}], add_generation_prompt=True,
            tokenize=False, enable_thinking=False)
        out.append({"domain": c["domain"],
                    "prompt_ids": tok.encode(prompt, add_special_tokens=False),
                    "text_ids": tok.encode(c["text"], add_special_tokens=False)})
    return out


def route(mlp, x_flat):
    """Router of one MoE block: top-k experts sorted by weight, and their weights."""
    w = mx.softmax(mlp.gate(x_flat).astype(mx.float32), axis=-1)
    idx = mx.argsort(-w, axis=-1)[..., : mlp.top_k]
    return idx, mx.take_along_axis(w, idx, axis=-1), w


def lookahead(model, l, h):
    """Predict the router of layer l+1 from the residual stream h available at layer l's MoE.

    Uses layer l+1's own norm and router on the current state: the residual stream
    changes little from one layer to the next, so this is a cheap, good guess.
    """
    nxt = model.model.layers[l + 1]
    x = nxt.post_attention_layernorm(h)
    return mx.softmax(nxt.mlp.gate(x.reshape(-1, x.shape[-1])).astype(mx.float32), axis=-1)
