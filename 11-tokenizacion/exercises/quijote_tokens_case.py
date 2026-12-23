"""Real case: the language tax of the video, measured on four whole chapters of Don Quixote.

The video compared one short paragraph, written twice. Here the text is the first four chapters of
Don Quixote in Spanish (Cervantes, 1605) and in John Ormsby's English translation (1885): the same
story, some 9,000 words in each language. Two questions:
  1. How many tokens does each language take with the GPT-2, GPT-4 (cl100k) and GPT-4o (o200k) lists?
  2. Is the tax about Spanish, or about the text the list was learned from? The BPE of the video,
     learned from the Lazarillo (Spanish), cuts both translations with 100, 1000 and 3000 fusions.
Run:  python quijote_tokens_case.py   (needs tiktoken, like ../gpt_tokens.py; under a minute)
"""

import re
import sys
from collections import Counter
from pathlib import Path

import tiktoken

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))  # bpe.py and lazarillo_bpe.py live one folder up

from bpe import merge  # noqa: E402
from lazarillo_bpe import WORDS as LAZARILLO_WORDS  # noqa: E402
from lazarillo_bpe import train_quiet  # noqa: E402

TEXTS = {
    "Spanish": (HERE / "quijote_es.txt").read_text(encoding="utf-8"),
    "English": (HERE / "quijote_en.txt").read_text(encoding="utf-8"),
}
ENCODINGS = ("gpt2", "cl100k_base", "o200k_base")
FUSIONS = (100, 1000, 3000)


def words(text):
    """Runs of letters, lowercased: «knight-errant's» counts as three words, as in ../lazarillo_bpe.py."""
    return re.findall(r"[^\W\d_]+", text.lower())


def bpe_pieces(word_counts, learned):
    """Total pieces when every word (with its leading space marker) is cut with the learned fusions."""
    total = 0
    for word, n in word_counts.items():
        symbols = ("▁", *word)
        for a, b, _ in learned:
            symbols = merge(symbols, a, b)
        total += len(symbols) * n
    return total


def count_tokens():
    """Tokens of each text with each GPT list; returns {(encoding, language): tokens}."""
    tokens = {}
    for name in ENCODINGS:
        enc = tiktoken.get_encoding(name)
        for language, text in TEXTS.items():
            tokens[name, language] = len(enc.encode(text))
    return tokens


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    counts = {language: Counter(words(text)) for language, text in TEXTS.items()}
    for language, text in TEXTS.items():
        n_words = sum(counts[language].values())
        print(
            f"{language}: {n_words} words ({len(counts[language])} different), {len(text)} characters, "
            f"{len(text.encode('utf-8'))} bytes"
        )

    print("\n1. The GPT lists")
    tokens = count_tokens()
    for name in ENCODINGS:
        es, en = tokens[name, "Spanish"], tokens[name, "English"]
        w_es, w_en = sum(counts["Spanish"].values()), sum(counts["English"].values())
        print(
            f"  {name:<12} Spanish {es:>6} ({es / w_es:.2f} per word) | English {en:>6} ({en / w_en:.2f} per word)"
            f" | ratio {es} / {en} = {es / en:.2f}"
        )

    print("\n2. The BPE of the video, learned from the Lazarillo (Spanish)")
    learned, _, _ = train_quiet(LAZARILLO_WORDS, max(FUSIONS))
    targets = {"Lazarillo (its own text)": LAZARILLO_WORDS, **{f"Quixote, {k}": v for k, v in counts.items()}}
    for fusions in (0, *FUSIONS):
        row = [bpe_pieces(wc, learned[:fusions]) / sum(wc.values()) for wc in targets.values()]
        cells = " · ".join(f"{label}: {r:.2f}" for label, r in zip(targets, row, strict=True))
        print(f"  {fusions:>4} fusions, pieces per word · {cells} · English / Spanish {row[2] / row[1]:.2f}")
    for w in ("caballero", "hidalgo", "knight", "gentleman", "the", "which"):
        symbols = ("▁", *w)
        for a, b, _ in learned:
            symbols = merge(symbols, a, b)
        print(f"  3000 fusions: {w} -> {' · '.join(symbols)}  (count in the Lazarillo {LAZARILLO_WORDS[w]})")
