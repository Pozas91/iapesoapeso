"""GPT-2's own embedding table: the same tokens as the tokenization video (cat 3797, kitten 42143,
car 1097), now as rows of 768 numbers. Needs `huggingface_hub`, `safetensors`, `numpy` and `tiktoken`;
the first run downloads GPT-2's weights (model.safetensors, about 550 MB) from Hugging Face."""

import numpy as np
import tiktoken
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


if __name__ == "__main__":
    weights = load_file(hf_hub_download("openai-community/gpt2", "model.safetensors"))
    table = weights["wte.weight"]  # word token embeddings: one row per token
    rows, dims = table.shape
    print(f"GPT-2 table: {rows:,} tokens x {dims} numbers = {rows * dims:,}")
    enc = tiktoken.get_encoding("gpt2")
    tokens = {w: enc.encode(f" {w}") for w in ("cat", "kitten", "dog", "car", "king", "queen")}
    assert all(len(t) == 1 for t in tokens.values()), tokens
    v = {w: table[t[0]] for w, t in tokens.items()}
    print("ids:", {w: t[0] for w, t in tokens.items()})
    print("  cat, first 5 of its 768 numbers:", ", ".join(f"{x:+.3f}" for x in v["cat"][:5]))
    for a, b in (("cat", "kitten"), ("cat", "dog"), ("cat", "car"), ("king", "queen")):
        print(f"  cos({a}, {b}) = {cosine(v[a], v[b]):.3f}")
    # the nearest rows to " cat", among all 50 257
    unit = table / np.linalg.norm(table, axis=1, keepdims=True)
    scores = unit @ (v["cat"] / np.linalg.norm(v["cat"]))
    nearest = [enc.decode([i]) for i in np.argsort(-scores)[1:7]]
    print("  nearest to ' cat':", nearest)
