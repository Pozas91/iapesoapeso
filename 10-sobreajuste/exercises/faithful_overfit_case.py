"""Real case: the overfitting of the video on the Old Faithful geyser.

From the wait until an eruption (minutes), predict how long it lasts (minutes). The video drew its
points from a curve it knew, sin(πx), with noise of a known size (0.3², so no curve could go below
0.09). Real eruptions come with neither: nobody knows the true curve or how much of each duration is
noise. Only the points we keep aside can tell how well a curve does on eruptions it has not seen.

As in the video: 20 eruptions to learn from, 10 to validate and the other 242 play the new ones;
polynomials of degree 1 to 15 (one neuron whose inputs are 1, x, x², …), a single validation group
against 5-fold cross-validation, and L2. Then the same draw repeated 200 times, which the video could
not do: how often each way of choosing gets it right.
Run:  python faithful_overfit_case.py   (needs numpy, like ../overfitting.py; a few seconds)
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROWS = list(csv.DictReader(Path(__file__).with_name("faithful.csv").read_text(encoding="utf-8").splitlines()))
WAIT = np.array([float(r["espera"]) for r in ROWS])
DURATION = np.array([float(r["duracion"]) for r in ROWS])
# The wait goes from 43 to 96 minutes; the polynomials need it between −1 and 1, like the video's x
# (96^15 is about 5·10^29, and least squares cannot work with numbers that far apart).
CENTRE, HALF = (WAIT.min() + WAIT.max()) / 2, (WAIT.max() - WAIT.min()) / 2
X = (WAIT - CENTRE) / HALF
DEGREES = range(1, 16)
LAMBDAS = [0.0001, 0.001, 0.01, 0.1, 1]


def powers(x, degree):
    """The neuron's inputs: 1, x, x², …, x^degree."""
    return np.vander(x, degree + 1, increasing=True)


def fit(x, y, degree, lam=0.0):
    """Smallest mean squared error + lam · Σ w² (lam = 0: plain least squares)."""
    if lam == 0:
        return np.linalg.lstsq(powers(x, degree), y, rcond=None)[0]
    P = powers(x, degree)
    return np.linalg.solve(P.T @ P / len(x) + lam * np.eye(degree + 1), P.T @ y / len(x))


def mse(w, x, y):
    """Mean squared error: the average of (ŷ − y)², in minutes²."""
    return float(((powers(x, len(w) - 1) @ w - y) ** 2).mean())


def split(seed, n_train=20, n_val=10):
    """A random draw: n_train eruptions to learn from, n_val to validate, the rest are the new ones."""
    order = np.random.default_rng(seed).permutation(len(X))
    parts = order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :]
    return [(X[p], DURATION[p]) for p in parts]


def cross_validation(x, y, degree, lam=0.0, k=5):
    """Mean validation error over k rounds: each chunk validates once, the rest learn."""
    chunks = np.array_split(np.arange(len(x)), k)
    errors = []
    for c in chunks:
        rest = np.setdiff1d(np.arange(len(x)), c)
        errors.append(mse(fit(x[rest], y[rest], degree, lam), x[c], y[c]))
    return float(np.mean(errors))


def choose(train, val):
    """The degree each method picks: one validation group, or 5-fold CV over the 30 points pooled
    (and refitted on the 30). Returns the error on new eruptions of each choice."""
    (x, y), (xv, yv) = train, val
    by_val = min(DEGREES, key=lambda d: mse(fit(x, y, d), xv, yv))
    x30, y30 = np.concatenate([x, xv]), np.concatenate([y, yv])
    by_cv = min(DEGREES, key=lambda d: cross_validation(x30, y30, d))
    return by_val, by_cv, x30, y30


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(
        f"272 eruptions: wait {WAIT.min():.0f}–{WAIT.max():.0f} min, duration {DURATION.min():.1f}–{DURATION.max():.1f} min"
    )
    print(f"x = (wait − {CENTRE:.1f}) / {HALF:.1f}; e.g. 79 min → {(79 - CENTRE) / HALF:.3f}")
    (x, y), (xv, yv), (xn, yn) = split(0)
    print("\n1. draw 0: 20 to learn, 10 to validate, 242 new")
    for d in (1, 3, 9, 15):
        w = fit(x, y, d)
        print(
            f"   degree {d:>2}: its points {mse(w, x, y):.3f}, validation {mse(w, xv, yv):.3f}, new {mse(w, xn, yn):.3f}"
        )
    by_val, by_cv, x30, y30 = choose((x, y), (xv, yv))
    best = min(DEGREES, key=lambda d: mse(fit(x, y, d), xn, yn))
    print(f"   validation picks degree {by_val}: new {mse(fit(x, y, by_val), xn, yn):.3f}")
    print(f"   CV over the 30 picks degree {by_cv}: refitted on the 30, new {mse(fit(x30, y30, by_cv), xn, yn):.3f}")
    print(f"   best on the new ones (learning from the 20): degree {best}, {mse(fit(x, y, best), xn, yn):.3f}")
    waits = np.sort(np.round(x * HALF + CENTRE)).astype(int)
    print("   the 20 waits: " + ", ".join(map(str, waits)))
    gap = (45 - CENTRE) / HALF
    for d in (3, 15):
        w = fit(x, y, d)
        print(
            f"   degree {d:>2} after a 45-minute wait (no point between 43 and 54): {powers(np.array([gap]), d)[0] @ w:,.1f} min"
        )
    print(
        f"   new eruptions with a wait between 44 and 53 min: {((xn * HALF + CENTRE > 43) & (xn * HALF + CENTRE < 54)).sum()}"
    )
    print("\n2. L2 on degree 15, λ by cross-validation over the 30")
    for lam in LAMBDAS:
        print(
            f"   λ={lam:<6}: CV {cross_validation(x30, y30, 15, lam):.3f}, new {mse(fit(x30, y30, 15, lam), xn, yn):.3f}"
        )
    print("\n3. 200 draws")
    picks_val, picks_cv, new_val, new_cv, new_1, new_15, new_l2 = [], [], [], [], [], [], []
    for seed in range(200):
        (x, y), (xv, yv), (xn, yn) = split(seed)
        by_val, by_cv, x30, y30 = choose((x, y), (xv, yv))
        picks_val.append(by_val)
        picks_cv.append(by_cv)
        new_val.append(mse(fit(x, y, by_val), xn, yn))
        new_cv.append(mse(fit(x30, y30, by_cv), xn, yn))
        new_1.append(mse(fit(x30, y30, 1), xn, yn))
        new_15.append(mse(fit(x, y, 15), xn, yn))
        lam = min(LAMBDAS, key=lambda lam: cross_validation(x30, y30, 15, lam))
        new_l2.append(mse(fit(x30, y30, 15, lam), xn, yn))
    for name, picks in (("validation", picks_val), ("CV", picks_cv)):
        counts = np.bincount(picks, minlength=16)[1:]
        print(f"   {name} picks: " + ", ".join(f"{d}:{c}" for d, c in zip(DEGREES, counts) if c))
    for name, errs in (
        ("validation", new_val),
        ("CV", new_cv),
        ("always degree 1 (30)", new_1),
        ("always degree 15 (20)", new_15),
        ("degree 15 + L2 (30)", new_l2),
    ):
        errs = np.array(errs)
        print(
            f"   {name:<22} new: median {np.median(errs):.3f}, worst {errs.max():.3g}, over 0.5 in {(errs > 0.5).sum()}"
        )
