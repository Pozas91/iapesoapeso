"""Solutions to the embedding exercises (exercises.md). Run:  python solutions.py   (under a minute)"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))  # analogies.py lives one folder up

from analogies import load, nearest

OPPOSITES = [("hot", "cold"), ("good", "bad"), ("big", "small"), ("day", "night"), ("up", "down"), ("rich", "poor")]
RELATED = [
    ("hot", "warm"),
    ("good", "excellent"),
    ("big", "huge"),
    ("day", "morning"),
    ("up", "above"),
    ("rich", "wealthy"),
]
GROUPS = [
    ["cat", "dog", "horse", "car"],
    ["red", "blue", "green", "table"],
    ["madrid", "paris", "rome", "italy"],
    ["apple", "orange", "banana", "lemon"],
]


def exercise_1(v):
    print("1. opposites and near-synonyms")
    for (a, b), (_, c) in zip(OPPOSITES, RELATED, strict=True):
        print(f"   {a}-{b}: {v(a) @ v(b):.3f}   {a}-{c}: {v(a) @ v(c):.3f}")
    for name, pairs in (("opposites", OPPOSITES), ("near-synonyms", RELATED)):
        print(f"   mean of the {name}: {np.mean([v(a) @ v(b) for a, b in pairs]):.3f}")


def exercise_2(v):
    print("2. the odd one out: the word least like the mean of its group")
    for group in GROUPS:
        mean = np.mean([v(w) for w in group], axis=0)
        mean /= np.linalg.norm(mean)
        scores = {w: round(float(v(w) @ mean), 3) for w in group}
        print(f"   {scores} -> {min(scores, key=scores.get)}")


def exercise_3(v, words, M):
    print("3. words with two meanings")
    for word, senses in (
        ("bat", ("ball", "animal")),
        ("mouse", ("rat", "computer")),
        ("apple", ("fruit", "microsoft")),
    ):
        print(f"   {word}: " + ", ".join(f"{s} {v(word) @ v(s):.3f}" for s in senses), end="; ")
        print("nearest:", nearest(v(word), words, M, exclude={word}, n=5))


if __name__ == "__main__":
    words, M = load()
    index = {w: i for i, w in enumerate(words)}

    def v(word):
        return M[index[word]]

    exercise_1(v)
    exercise_2(v)
    exercise_3(v, words, M)
