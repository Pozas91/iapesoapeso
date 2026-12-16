"""Solutions to the exercises of video 10 (see exercises.md). Run:  python solutions.py   (a few seconds)"""

import sys
import warnings

import numpy as np
from faithful_overfit_case import CENTRE, DURATION, HALF, LAMBDAS, WAIT, X, cross_validation, fit, mse, split


def exercise_1():
    print("1. Rescaling the wait")
    for wait in (43, 79, 96):
        print(f"   {wait} min → ({wait} − {CENTRE}) / {HALF} = {(wait - CENTRE) / HALF:.3f}")
    print(f"   96^15 = {96.0**15:.3g}; 43^15 = {43.0**15:.3g}; 1^15 = 1")
    (x, y), _, (xn, yn) = split(0)
    minutes, minutes_new = x * HALF + CENTRE, xn * HALF + CENTRE
    for degree in (3, 9, 15):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P = np.vander(minutes, degree + 1, increasing=True)
            w = np.linalg.lstsq(P, y, rcond=None)[0]
            rank = np.linalg.matrix_rank(P)
        own = float(((P @ w - y) ** 2).mean())
        new = float(((np.vander(minutes_new, degree + 1, increasing=True) @ w - yn) ** 2).mean())
        scaled = fit(x, y, degree)
        print(
            f"   degree {degree:>2} in minutes: rank {rank} of {degree + 1}, its points {own:.3f}, new {new:.4g}"
            f"  |  rescaled: its points {mse(scaled, x, y):.3f}, new {mse(scaled, xn, yn):.4g}"
        )


def exercise_2():
    print("2. Repeated waits")
    (x, y), _, _ = split(0)
    minutes = np.round(x * HALF + CENTRE).astype(int)
    print(f"   20 eruptions, {len(set(minutes))} different waits")
    total = 0.0
    for wait in sorted(set(minutes)):
        ys = y[minutes == wait]
        if len(ys) > 1:
            mean = ys.mean()
            squares = ((ys - mean) ** 2).sum()
            total += squares
            terms = " + ".join(f"({v:.3f} − {mean:.3f})²" for v in ys)
            print(f"   {wait} min: {', '.join(f'{v:.3f}' for v in ys)}; mean {mean:.3f}; {terms} = {squares:.4f}")
    print(f"   sum {total:.4f}; divided by 20: {total / 20:.4f}")
    print(f"   degree 15 on its 20 points: {mse(fit(x, y, 15), x, y):.4f}")
    by_wait = {w: DURATION[w == WAIT] for w in set(WAIT)}
    floor = sum(((v - v.mean()) ** 2).sum() for v in by_wait.values()) / len(WAIT)
    print(f"   all 272: {len(by_wait)} different waits; the mean of each wait leaves {floor:.3f}")


def exercise_3():
    print("3. More eruptions to learn from (the last 72 of a fixed order are the new ones)")
    order = np.random.default_rng(0).permutation(len(X))
    new = order[200:]
    xn, yn = X[new], DURATION[new]
    for n in (20, 50, 100, 200):
        learn = order[:n]
        x, y = X[learn], DURATION[learn]
        lam = min(LAMBDAS, key=lambda lam: cross_validation(x, y, 15, lam))
        cells = [f"degree {d} {mse(fit(x, y, d), xn, yn):.4g}" for d in (1, 3, 15)]
        cells.append(f"15 + L2 (λ={lam}) {mse(fit(x, y, 15, lam), xn, yn):.3f}")
        print(f"   {n:>3} to learn: " + ", ".join(cells))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    exercise_1()
    exercise_2()
    exercise_3()
