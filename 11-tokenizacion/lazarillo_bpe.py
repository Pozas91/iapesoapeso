"""BPE trained on real Spanish: the first two chapters of the Lazarillo de Tormes (the text of the
exercises of video 05). Which pieces does it learn first, and how many pieces per word are left after
100, 1000 and 3000 fusions? Words keep a leading space marker, as GPT-2 does ("▁de").
Run:  python lazarillo_bpe.py   (pure Python, a few seconds)
"""

import re
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

from bpe import merge

TEXT = Path(__file__).with_name("lazarillo.txt").read_text(encoding="utf-8").lower()
WORDS = Counter(re.findall(r"[a-záéíóúüñ]+", TEXT))


def train_quiet(words, merges, report=()):
    """The same BPE as bpe.py, without printing every step; reports the pieces per word at `report`."""
    vocab = {("▁", *w): n for w, n in words.items()}
    learned, sizes = [], {}
    total_words = sum(words.values())
    for step in range(1, merges + 1):
        pairs = Counter()
        for symbols, n in vocab.items():
            for pair in pairwise(symbols):
                pairs[pair] += n
        if not pairs:
            break
        (a, b), count = pairs.most_common(1)[0]
        learned.append((a, b, count))
        vocab = {merge(symbols, a, b): n for symbols, n in vocab.items()}
        if step in report:
            pieces = sum(len(s) * n for s, n in vocab.items())
            sizes[step] = (pieces, pieces / total_words, sum(1 for s in vocab if len(s) == 1))
    return learned, vocab, sizes


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    total = sum(WORDS.values())
    letters = sum((len(w) + 1) * n for w, n in WORDS.items())
    print(
        f"Lazarillo, chapters 1–2: {total} words, {len(WORDS)} different; {letters} symbols as letters (+1 space marker each)"
    )
    print(f"most frequent words: {WORDS.most_common(10)}")
    learned, vocab, sizes = train_quiet(WORDS, 3000, report=(100, 1000, 3000))
    print("first 15 fusions:")
    for k, (a, b, c) in enumerate(learned[:15], 1):
        print(f"  {k:>2}. {a} + {b} -> {a + b}  ({c} times)")
    for step, (pieces, per_word, whole) in sizes.items():
        print(
            f"after {step:>4} fusions: {pieces} pieces, {per_word:.2f} per word; {whole} of {len(WORDS)} different words are a single piece"
        )
    for w in ("lazarillo", "ciego", "escudero", "longaniza", "jarro"):
        symbols = ("▁", *w)
        for a, b, _ in learned:
            symbols = merge(symbols, a, b)
        print(f"  {w} -> {' · '.join(symbols)}  (count {WORDS[w]})")
