"""Real word vectors (GloVe, 50 dimensions, trained on Wikipedia + Gigaword) and the famous analogy.
The file (66 MB) is downloaded once to ~/.cache/ia-desde-cero."""

import gzip
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz"
CACHE = Path.home() / ".cache" / "ia-desde-cero" / "glove-wiki-gigaword-50.gz"


def load(limit=100_000):
    """The `limit` most frequent words, as unit vectors (so a dot product is the cosine)."""
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, CACHE)
    words, rows = [], []
    with gzip.open(CACHE, "rt", encoding="utf-8") as f:
        next(f)  # header: number of words and dimensions
        for line, _ in zip(f, range(limit), strict=False):
            word, *values = line.rstrip().split(" ")
            words.append(word)
            rows.append(np.array(values, float))
    M = np.array(rows)
    return words, M / np.linalg.norm(M, axis=1, keepdims=True)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def nearest(target, words, M, exclude=(), n=3):
    scores = M @ (target / np.linalg.norm(target))
    order = [i for i in np.argsort(-scores) if words[i] not in exclude]
    return [(words[i], round(float(scores[i]), 3)) for i in order[:n]]


if __name__ == "__main__":
    words, M = load()
    v = {w: M[i] for i, w in enumerate(words)}
    print(f"{len(words):,} words x {M.shape[1]} dimensions")
    for a, b in [("cat", "dog"), ("cat", "kitten"), ("cat", "car"), ("king", "queen")]:
        print(f"  cos({a}, {b}) = {v[a] @ v[b]:.3f}")
    print("  nearest to cat:", nearest(v["cat"], words, M, exclude={"cat"}))
    target = v["king"] - v["man"] + v["woman"]
    print("king - man + woman, nearest:", nearest(target, words, M))
    print("  excluding the three input words:", nearest(target, words, M, exclude={"king", "man", "woman"}))
    for a, b, c in [("paris", "france", "spain"), ("madrid", "spain", "italy"), ("doctor", "man", "woman")]:
        t = v[a] - v[b] + v[c]
        print(f"{a} - {b} + {c}: {nearest(t, words, M)} | excluding inputs: {nearest(t, words, M, exclude={a, b, c})}")

    # one vector per word, whatever the sentence: the limits a later video starts from
    mean = {s: np.mean([v[w] for w in s.split()], axis=0) for s in ("dog bites man", "man bites dog")}
    print(f"mean vector of 'dog bites man' vs 'man bites dog': cosine {cosine(*mean.values()):.3f}")
    print("  nearest to bank:", nearest(v["bank"], words, M, exclude={"bank"}, n=5))
    print(f"  cos(bank, money) = {v['bank'] @ v['money']:.3f} | cos(bank, river) = {v['bank'] @ v['river']:.3f}")

    # the embedding table of a GPT is the same idea, learned together with the rest of the network
    for name, vocab, dims in (("GPT-2 small", 50_257, 768), ("GPT-3", 50_257, 12_288)):
        print(f"{name}: {vocab:,} tokens x {dims:,} dimensions = {vocab * dims:,} numbers")
