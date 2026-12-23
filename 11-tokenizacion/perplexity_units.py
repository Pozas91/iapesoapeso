"""The promise of video 05: perplexity per token cannot be compared between models that cut the text
differently. The simplest model (each piece with its frequency, no context) learns from chapter 1 of
the Lazarillo and is measured on chapter 2, cutting the text into letters, BPE pieces or words.
Per token the numbers look wildly different; per character (the same total loss divided by the same
number of characters) they can be compared.
Run:  python perplexity_units.py   (pure Python, under a minute)
"""

import math
import re
import sys
from collections import Counter
from pathlib import Path

from bpe import merge
from lazarillo_bpe import train_quiet

TEXT = Path(__file__).with_name("lazarillo.txt").read_text(encoding="utf-8").lower()
SPLIT = TEXT.find("tratado segundo")
TRAIN, TEST = TEXT[:SPLIT], TEXT[SPLIT:]


def words(text):
    return re.findall(r"[a-záéíóúüñ]+", text)


def unigram_loss(train_units, test_units):
    """Mean −ln p per test unit, p = (count + 1) / (total + V + 1): add-one, with room for unseen units."""
    counts = Counter(train_units)
    total, vocab = sum(counts.values()), len(counts) + 1
    loss = sum(-math.log((counts[u] + 1) / (total + vocab)) for u in test_units)
    return loss, len(test_units)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    train_w, test_w = words(TRAIN), words(TEST)
    chars = sum(len(w) + 1 for w in test_w)  # each word and its space marker
    learned, _, _ = train_quiet(Counter(train_w), 1000)

    def pieces(ws):
        out = []
        for w in ws:
            s = ("▁", *w)
            for a, b, _ in learned:
                s = merge(s, a, b)
            out.extend(s)
        return out

    cuts = {
        "letters": ([c for w in train_w for c in ("▁", *w)], [c for w in test_w for c in ("▁", *w)]),
        "BPE, 1000 fusions": (pieces(train_w), pieces(test_w)),
        "words": (train_w, test_w),
    }
    print(f"chapter 1: {len(train_w)} words to learn; chapter 2: {len(test_w)} words, {chars} characters to measure")
    seen = set(train_w)
    unseen = [w for w in test_w if w not in seen]
    print(
        f"  {len(unseen)} of the {len(test_w)} words of chapter 2 never appear in chapter 1 ({len(set(unseen))} different):"
    )
    print(
        "  the word model puts them all in one 'unknown' slot, without spelling them: its per-character loss is too kind"
    )
    for name, (tr, te) in cuts.items():
        loss, n = unigram_loss(tr, te)
        print(
            f"  {name:<18} {n:>6} tokens · total loss {loss:,.0f} · per token: loss {loss / n:.3f}, perplexity {math.exp(loss / n):8.1f}"
            f" · per character: loss {loss / chars:.3f}, perplexity {math.exp(loss / chars):.2f}"
        )
