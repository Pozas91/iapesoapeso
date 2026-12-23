"""Byte pair encoding from scratch on a tiny Spanish corpus, and the real GPT tokenizers."""

from collections import Counter
from itertools import pairwise


def train(words, merges):
    """Learn `merges` fusions; `words` maps each word to its count."""
    # every word starts as its letters
    vocab = {tuple(w): n for w, n in words.items()}
    learned = []
    for step in range(1, merges + 1):
        pairs = Counter()
        for symbols, n in vocab.items():
            for pair in pairwise(symbols):
                pairs[pair] += n
        (a, b), count = pairs.most_common(1)[0]
        learned.append((a, b))
        vocab = {merge(symbols, a, b): n for symbols, n in vocab.items()}
        line = " ".join("·".join(s) for s in vocab)
        print(f"  {step}. {a} + {b} -> {a + b}  ({count} times)  {line}")
    return learned


def merge(symbols, a, b):
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def tokenize(word, learned):
    symbols = tuple(word)
    # apply the fusions in the order they were learned
    for a, b in learned:
        symbols = merge(symbols, a, b)
    return list(symbols)


if __name__ == "__main__":
    corpus = {"gato": 5, "gatos": 3, "gatito": 2, "pato": 4, "patos": 2}
    print("corpus:", corpus)
    learned = train(corpus, 4)
    for w in ("gatitos", "patito", "zapato"):
        print(f"  {w} -> {tokenize(w, learned)}")
