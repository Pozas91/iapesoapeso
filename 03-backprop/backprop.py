"""Backpropagation by hand: a 2-2-1 network with sigmoids that learns XOR.

Same error as in video 02: E = (ŷ − y)² per example and the MSE as the mean of the four.
Run `python backprop.py` to see the video's hand calculation and the training.
"""

import math
import random
from collections import Counter

X = [(0, 0), (0, 1), (1, 0), (1, 1)]
Y = [0, 1, 1, 0]

# Initial weights: small, with one decimal and different between neurons (if they were equal, it would never learn)
INITIAL = {
    "w11": 0.5,
    "w12": 0.6,
    "b1": 0.4,  # hidden neuron 1
    "w21": 0.3,
    "w22": 0.3,
    "b2": -0.2,  # hidden neuron 2
    "v1": 0.7,
    "v2": -0.5,
    "c": -0.8,  # output neuron
}


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def forward(p, x):
    """Forward pass: returns every intermediate value."""
    z1 = p["w11"] * x[0] + p["w12"] * x[1] + p["b1"]
    z2 = p["w21"] * x[0] + p["w22"] * x[1] + p["b2"]
    h1, h2 = sigmoid(z1), sigmoid(z2)
    zs = p["v1"] * h1 + p["v2"] * h2 + p["c"]
    return {"z1": z1, "z2": z2, "h1": h1, "h2": h2, "zs": zs, "s": sigmoid(zs)}


def backward(p, x, y):
    """Backward pass: chain rule from the error to every weight."""
    a = forward(p, x)
    dE_ds = 2 * (a["s"] - y)  # derivative of the error with respect to the output
    ds = dE_ds * a["s"] * (1 - a["s"])  # output δ: σ'(z) = σ(z)(1 − σ(z))
    d1 = ds * p["v1"] * a["h1"] * (1 - a["h1"])  # δ of hidden 1: the error flows back through v1
    d2 = ds * p["v2"] * a["h2"] * (1 - a["h2"])  # δ of hidden 2: the error flows back through v2
    g = {
        "v1": ds * a["h1"],
        "v2": ds * a["h2"],
        "c": ds,
        "w11": d1 * x[0],
        "w12": d1 * x[1],
        "b1": d1,
        "w21": d2 * x[0],
        "w22": d2 * x[1],
        "b2": d2,
    }
    return a, {"dE_ds": dE_ds, "ds": ds, "d1": d1, "d2": d2}, g


def mse(p):
    return sum((forward(p, x)["s"] - y) ** 2 for x, y in zip(X, Y)) / 4


def gradient(p):
    """Gradient of the MSE: the mean of the gradients of the four examples."""
    total = dict.fromkeys(p, 0.0)
    for x, y in zip(X, Y):
        for k, v in backward(p, x, y)[2].items():
            total[k] += v / 4
    return total


def train(p, eta=1.0, epochs=20000, tolerance=0.1, checkpoints=()):
    """Gradient descent with the four examples. Stops when every output is
    within `tolerance` of its target."""
    p = dict(p)
    history = {0: mse(p)}
    for epoch in range(1, epochs + 1):
        g = gradient(p)
        p = {k: p[k] - eta * g[k] for k in p}
        if epoch in checkpoints:
            history[epoch] = mse(p)
        if all(abs(forward(p, x)["s"] - y) < tolerance for x, y in zip(X, Y)):
            history[epoch] = mse(p)
            return p, epoch, history
    return p, None, history


GATES = {
    (0, 1, 1, 1): "OR",
    (0, 0, 0, 1): "AND",
    (1, 1, 1, 0): "NAND",
    (1, 0, 0, 0): "NOR",
    (0, 1, 1, 0): "XOR",
    (1, 0, 0, 1): "XNOR",
    (0, 0, 1, 0): "x1 and not x2",
    (0, 1, 0, 0): "x2 and not x1",
    (1, 0, 1, 1): "x1 or not x2",
    (1, 1, 0, 1): "x2 or not x1",
    (0, 0, 1, 1): "x1",
    (0, 1, 0, 1): "x2",
    (1, 1, 0, 0): "not x1",
    (1, 0, 1, 0): "not x2",
    (0, 0, 0, 0): "always 0",
    (1, 1, 1, 1): "always 1",
}


def gate(p, unit):
    """Logic gate a hidden neuron computes once trained (its output rounded to 0 or 1)."""
    return GATES[tuple(int(forward(p, x)[unit] > 0.5) for x in X)]


def table(p):
    for x, y in zip(X, Y):
        a = forward(p, x)
        error = (a["s"] - y) ** 2
        print(f"  {x} -> h1={a['h1']:.2f} h2={a['h2']:.2f} output={a['s']:.3f} (target {y})  squared error={error:.3f}")


if __name__ == "__main__":
    print("== The sigmoid ==")
    print(f"  e = {math.e:.3f}   e^5 = {math.exp(5):.0f}   e^-5 = {math.exp(-5):.3f}")
    print(
        f"  sigma(0) = 1 / (1 + e^0) = {sigmoid(0):.1f}   sigma'(0) = 0.5 * 0.5 = {sigmoid(0) * (1 - sigmoid(0)):.2f}"
    )
    print(f"  e^-0.9 = {math.exp(-0.9):.3f}   sigma(0.9) = 1 / {1 + math.exp(-0.9):.3f} = {sigmoid(0.9):.3f}")

    p = INITIAL
    print("\n== Before training ==")
    table(p)
    total = sum((forward(p, x)["s"] - y) ** 2 for x, y in zip(X, Y))
    print(f"  Sum of squared errors: {total:.4f}   MSE = {total:.4f} / 4 = {mse(p):.3f}")

    print("\n== By hand: example (1, 0), target 1 ==")
    x, y = (1, 0), 1
    a, d, g = backward(p, x, y)
    print(f"  z1 = {a['z1']:.2f} -> h1 = {a['h1']:.3f}")
    print(f"  z2 = {a['z2']:.2f} -> h2 = {a['h2']:.3f}")
    print(f"  zs = v1*h1 + v2*h2 + c = {p['v1'] * a['h1']:.4f} {p['v2'] * a['h2']:+.4f} {p['c']:+.1f} = {a['zs']:.3f}")
    print(f"  output = sigma({a['zs']:.3f}) = {a['s']:.3f}   error = {(a['s'] - y) ** 2:.3f}")
    print(f"  dE/ds = {d['dE_ds']:.3f}   delta_s = {d['ds']:.3f}")
    slope_s = a["s"] * (1 - a["s"])
    print(
        f"  gears for v1: h1 {a['h1']:.3f} x sigma'(zs) {slope_s:.3f} x dE/ds {d['dE_ds']:.3f} = {a['h1'] * slope_s * d['dE_ds']:.3f}"
    )
    print(f"  sigma'(z1) = h1 * (1 - h1) = {a['h1']:.3f} * {1 - a['h1']:.3f} = {a['h1'] * (1 - a['h1']):.3f}")
    print(f"  sigma'(z2) = h2 * (1 - h2) = {a['h2']:.3f} * {1 - a['h2']:.3f} = {a['h2'] * (1 - a['h2']):.3f}")
    print(f"  delta_1 = {d['d1']:.4f}   delta_2 = {d['d2']:.4f}")
    for k in ("v1", "v2", "c", "w11", "w12", "b1", "w21", "w22", "b2"):
        print(f"  dE/d{k} = {g[k]:+.4f}")
    eta = 1.0
    p1 = {k: p[k] - eta * g[k] for k in p}
    print(
        f"  v1: {p['v1']} - {eta} * ({g['v1']:.4f}) = {p1['v1']:.4f}   v2: {p['v2']} - {eta} * ({g['v2']:.4f}) = {p1['v2']:.4f}"
    )
    print(f"  w11: {p['w11']} - {eta} * ({g['w11']:.4f}) = {p1['w11']:.4f}")
    print(f"  One step (eta={eta}) with this example only: output {a['s']:.3f} -> {forward(p1, x)['s']:.3f}")

    print("\n== Training with the four examples (eta = 1) ==")
    final, epochs, history = train(p, eta=1.0, checkpoints=(1, 10, 100, 150, 200, 300, 500, 1000))
    for e, v in history.items():
        print(f"  epoch {e:>5}: MSE {v:.4f}")
    print(f"  Solved in {epochs} epochs")
    table(final)
    print("  Final weights:", {k: round(v, 2) for k, v in final.items()})
    # The output neuron reads the hidden ones term by term: v1*h1 + v2*h2 + c
    for x in X:
        a = forward(final, x)
        t1, t2 = final["v1"] * a["h1"], final["v2"] * a["h2"]
        print(f"  {x}: v1*h1 = {t1:+.2f}  v2*h2 = {t2:+.2f}  c = {final['c']:+.2f}  zs = {a['zs']:+.2f}")
    # One decimal for the sum said out loud (Short 24): every rounded term still adds up to the rounded zs
    a = forward(final, (1, 1))
    t1, t2 = final["v1"] * a["h1"], final["v2"] * a["h2"]
    print(
        f"  (1, 1) to one decimal: v1 {final['v1']:.1f}, v2 {final['v2']:.1f} x h2 {a['h2']:.2f} = {t2:.1f}, c {final['c']:.1f}:"
        f" {t1:.1f} {t2:+.1f} {final['c']:+.1f} = {a['zs']:+.1f}"
    )

    print("\n== Equal weights: the symmetry never breaks ==")
    equal = dict.fromkeys(INITIAL, 0.5)
    final_eq, epochs_eq, _ = train(equal, eta=1.0)
    print(f"  Solved? {epochs_eq}")
    table(final_eq)

    print("\n== Other initial weights, other gates (20 random starts, one decimal in [-1, 1]) ==")
    found = Counter()
    for seed in range(20):
        rnd = random.Random(seed)
        start = {k: round(rnd.uniform(-1, 1), 1) for k in INITIAL}
        trained, solved, _ = train(start, eta=1.0)
        if solved is None:
            print(f"  seed {seed:>2}: not solved in 20000 epochs")
            continue
        pair = tuple(sorted((gate(trained, "h1"), gate(trained, "h2"))))
        found[pair] += 1
        print(f"  seed {seed:>2}: solved in {solved:>4} epochs, hidden gates {pair[0]} + {pair[1]}")
    for pair, n in found.most_common():
        print(f"  {n} x {pair[0]} + {pair[1]}")
