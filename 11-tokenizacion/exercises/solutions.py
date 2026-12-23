"""Solutions to the exercises of video 11 (see exercises.md). Run:  python solutions.py   (under a minute)"""

import sys
import unicodedata
from collections import Counter

import tiktoken
from quijote_tokens_case import ENCODINGS, TEXTS, bpe_pieces, train_quiet, words


def strip_accents(text):
    """Drop every accent mark: «está» -> «esta», «año» -> «ano», «¿» and «¡» stay."""
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if unicodedata.category(c) != "Mn"))


def exercise_1():
    print("1. Without accents")
    es = TEXTS["Spanish"]
    plain = strip_accents(es)
    changed = sum(a != b for a, b in zip(es, plain, strict=True))
    print(f"   {changed} of {len(es)} characters lose their accent; bytes {len(es.encode())} -> {len(plain.encode())}")
    for name in ENCODINGS:
        enc = tiktoken.get_encoding(name)
        with_accents, without = len(enc.encode(es)), len(enc.encode(plain))
        english = len(enc.encode(TEXTS["English"]))
        print(
            f"   {name:<12} with accents {with_accents} · without {without} ({without - with_accents:+d})"
            f" · ratio to English {with_accents / english:.2f} -> {without / english:.2f}"
            f" · the accents are {with_accents - without} of the {with_accents - english} extra tokens"
            f" ({(with_accents - without) / (with_accents - english):.0%})"
        )
    gpt2 = tiktoken.get_encoding("gpt2")
    for w in (" corazón", " corazon", " años", " anos"):
        print(f"   gpt2 {w!r}: {[gpt2.decode_single_token_bytes(t) for t in gpt2.encode(w)]}")


def exercise_2():
    print("2. Numbers and dates")
    texts = (" 1605", " 1234567", " 12345678", " 1.234.567", " 3,14159", " 16 de enero de 1605")
    for name in ENCODINGS:
        enc = tiktoken.get_encoding(name)
        print(f"   {name}")
        for text in texts:
            print(f"     {text!r}: {len(enc.encode(text))} tokens {[enc.decode([t]) for t in enc.encode(text)]}")


def chapters(language):
    """Chapters I–II and III–IV of one translation."""
    text = TEXTS[language]
    cut = text.find("Capítulo III" if language == "Spanish" else "CHAPTER III")
    return text[:cut], text[cut:]


def exercise_3():
    print("3. The mirror: a list learned from English")
    halves = {language: chapters(language) for language in TEXTS}
    for trained_on in TEXTS:
        learned, _, _ = train_quiet(Counter(words(halves[trained_on][0])), 1000)
        row = []
        for measured_on in TEXTS:
            counts = Counter(words(halves[measured_on][1]))
            row.append(f"{measured_on} III–IV {bpe_pieces(counts, learned) / sum(counts.values()):.2f}")
        n = sum(Counter(words(halves[trained_on][0])).values())
        print(f"   learned from {trained_on} I–II ({n} words), 1000 fusions, pieces per word: " + " · ".join(row))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    exercise_1()
    exercise_2()
    exercise_3()
