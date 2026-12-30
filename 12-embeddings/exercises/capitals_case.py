"""Real case: does «paris - france + spain = madrid» work, measured on hundreds of analogies?

The video tried two and both failed at first. Here 20 countries and their capitals give 20 x 19 = 380
analogies. Each one is scored in four ways:
  1. the nearest word of all 100,000, as it comes;
  2. the same, with the three words of the question forbidden (what the usual code does);
  3. a control that ignores the analogy: just the nearest word to the country asked about;
  4. a control that keeps only the capital given: the nearest word to country + capital.
Run:  python capitals_case.py   (needs numpy and the GloVe file of ../analogies.py; under a minute)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))  # analogies.py lives one folder up

from analogies import load

CAPITALS = {
    "spain": "madrid", "france": "paris", "italy": "rome", "germany": "berlin", "portugal": "lisbon",
    "greece": "athens", "austria": "vienna", "poland": "warsaw", "hungary": "budapest", "russia": "moscow",
    "england": "london", "ireland": "dublin", "norway": "oslo", "sweden": "stockholm", "finland": "helsinki",
    "egypt": "cairo", "japan": "tokyo", "china": "beijing", "cuba": "havana", "peru": "lima",
}  # fmt: skip


def first_word(target, words, M, forbidden=()):
    """The word whose vector points most like `target`, skipping the forbidden ones."""
    scores = M @ target
    for word in forbidden:
        scores[words.index(word)] = -np.inf
    return words[int(scores.argmax())]


def measure(words, M, pairs=CAPITALS):
    """Right answers of each way, how many analogies there are, and what the first way answers instead."""
    v = {w: M[words.index(w)] for pair in pairs.items() for w in pair}
    right, total, instead = dict.fromkeys(("free", "forbidden", "country", "sum"), 0), 0, {}
    for known, capital in pairs.items():
        for asked, answer in pairs.items():
            if asked == known:
                continue
            total += 1
            target = v[capital] - v[known] + v[asked]
            question = (capital, known, asked)
            free = first_word(target, words, M)
            right["free"] += free == answer
            if free != answer:
                kind = {asked: "the country asked about", capital: "the capital given"}.get(free, "another word")
                instead[kind] = instead.get(kind, 0) + 1
            right["forbidden"] += first_word(target, words, M, question) == answer
            right["country"] += first_word(v[asked], words, M, question) == answer
            right["sum"] += first_word(v[capital] + v[asked], words, M, question) == answer
    return right, total, instead


if __name__ == "__main__":
    words, M = load()
    right, total, instead = measure(words, M)
    print(f"{len(CAPITALS)} countries, {total} analogies, {len(words):,} possible answers")
    for way, label in (
        ("free", "capital - country + country, nothing forbidden"),
        ("forbidden", "the same, forbidding the three words of the question"),
        ("country", "control: nearest word to the country asked about"),
        ("sum", "control: capital + country asked about, no subtraction"),
    ):
        print(f"  {label}: {right[way]} of {total} ({right[way] / total:.0%})")
    print("  when nothing is forbidden and it fails, it answers:", instead)
