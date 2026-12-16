"""Overfitting and how to curb it: the numbers of video 10.

Twenty noisy points from a smooth curve, ten more kept aside to validate, and 2000 new ones that play
the real world. Polynomials (one neuron whose inputs are 1, x, x², …) go from too rigid to learning
the noise; validation notices it (and k-fold cross-validation when there are few points); more data,
L2 (shrinks the weights) and L1 (switches powers off) curb it. Then a small network: trained for too
long it learns the noise too, and L2 (weight decay), stopping early or dropout curb it.
Run:  python overfitting.py      (the network part takes a couple of minutes)
"""

import sys

import numpy as np

NOISE = 0.3


def curve(x):
    return np.sin(np.pi * x)


def data(n, rng):
    x = rng.uniform(-1, 1, n)
    return x, curve(x) + rng.normal(0, NOISE, n)


def points(seed=0):
    """20 points to learn from, 10 to validate and 2000 new ones, always the same."""
    rng = np.random.default_rng(seed)
    return data(20, rng), data(10, rng), data(2000, rng)


def powers(x, degree):
    """The neuron's inputs: 1, x, x², …, x^degree."""
    return np.vander(x, degree + 1, increasing=True)


def mse(w, x, y):
    """Mean squared error: the average of (ŷ − y)²."""
    return float(((powers(x, len(w) - 1) @ w - y) ** 2).mean())


def fit(x, y, degree):
    """Least squares: the weights with the smallest error on the points."""
    return np.linalg.lstsq(powers(x, degree), y, rcond=None)[0]


def ridge(x, y, degree, lam):
    """L2: smallest mean squared error + lam · Σ w²."""
    X = powers(x, degree)
    A = X.T @ X / len(x) + lam * np.eye(degree + 1)
    return np.linalg.solve(A, X.T @ y / len(x))


def lasso(x, y, degree, lam, sweeps=2000):
    """L1: smallest mean squared error + lam · Σ |w|,
    one weight at a time (coordinate descent). A weight whose pull
    on the error is smaller than lam/2 is set exactly to 0."""
    X = powers(x, degree)
    n = len(x)
    w = np.zeros(degree + 1)
    size = (X**2).sum(0) / n
    for _ in range(sweeps):
        for j in range(degree + 1):
            rest = y - X @ w + X[:, j] * w[j]
            pull = X[:, j] @ rest / n
            w[j] = np.sign(pull) * max(abs(pull) - lam / 2, 0) / size[j]
    return w


class Network:
    """1 → 50 → 50 → 1 with tanh; dropout switches each hidden neuron off with probability p while
    training (and scales the rest by 1/(1−p), so nothing changes when predicting)."""

    def __init__(self, seed, hidden=50):
        r = np.random.default_rng(seed)
        self.rng = r
        self.params = [
            r.normal(0, 3, (1, hidden)),
            r.uniform(-3, 3, hidden),
            r.normal(0, 1 / np.sqrt(hidden), (hidden, hidden)),
            np.zeros(hidden),
            r.normal(0, 1 / np.sqrt(hidden), (hidden, 1)),
            np.zeros(1),
        ]

    def count(self):
        return sum(p.size for p in self.params)

    def predict(self, x):
        W1, b1, W2, b2, W3, b3 = self.params
        h = np.tanh(np.tanh(x[:, None] @ W1 + b1) @ W2 + b2)
        return (h @ W3 + b3)[:, 0]

    def error(self, x, y):
        return float(((self.predict(x) - y) ** 2).mean())

    def step(self, x, y, lr, p, decay=0.0):
        W1, b1, W2, b2, W3, b3 = self.params

        def keep(h):
            return (self.rng.random(h.shape) >= p) / (1 - p) if p else 1.0

        h1 = np.tanh(x[:, None] @ W1 + b1)
        m1 = keep(h1)
        h2 = np.tanh((h1 * m1) @ W2 + b2)
        m2 = keep(h2)
        g = 2 * ((h2 * m2) @ W3 + b3 - y[:, None]) / len(x)
        g2 = (g @ W3.T) * m2 * (1 - h2**2)
        g1 = (g2 @ W2.T) * m1 * (1 - h1**2)
        grads = [x[:, None].T @ g1, g1.sum(0), (h1 * m1).T @ g2, g2.sum(0), (h2 * m2).T @ g, g.sum(0)]
        for k, (param, grad) in enumerate(zip(self.params, grads)):
            if k % 2 == 0:  # L2 on the weight matrices, not on the biases: the gradient of decay · Σ w²
                grad = grad + 2 * decay * param
            param -= lr * grad


def train(train_set, val_set, new_set, p, decay=0.0, steps=200_000, lr=0.05, seed=0, every=1000):
    """Gradient descent; every `every` steps, the error on the three sets."""
    net, history = Network(seed), []
    for step in range(1, steps + 1):
        net.step(*train_set, lr, p, decay)
        if step % every == 0:
            history.append((step, net.error(*train_set), net.error(*val_set), net.error(*new_set)))
    return net, history


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    (x, y), (x_val, y_val), (x_new, y_new) = points()
    print(f"1. 20 points of sin(πx) plus noise of deviation {NOISE}: the noise alone gives {NOISE**2:.2f}")

    # 2. the error, term by term: the degree-3 curve on the first three points
    w3 = fit(x, y, 3)
    print("2. degree 3: ŷ = " + " + ".join(f"{w:.2f}·x^{k}" for k, w in enumerate(w3)))
    gaps = powers(x, 3) @ w3 - y
    for xi, yi, gap in zip(x[:3], y[:3], gaps[:3]):
        print(f"2. x={xi:.2f}  y={yi:.2f}  ŷ={yi + gap:.2f}  ŷ−y={gap:.3f}  (ŷ−y)²={gap**2:.4f}")
    print(f"   the 20 squares add up to {np.sum(gaps**2):.3f}; divided by 20, {np.mean(gaps**2):.3f}")

    # 3. degree: too rigid, about right, learning the noise; validation notices
    for degree in (1, 3, 9, 15):
        w = fit(x, y, degree)
        print(
            f"3. degree {degree:>2}: its points {mse(w, x, y):.3f}, validation {mse(w, x_val, y_val):.3f}, "
            f"new {mse(w, x_new, y_new):.3f}, largest weight {np.abs(w).max():,.0f}"
        )
    ratio = mse(fit(x, y, 15), x_new, y_new) / mse(fit(x, y, 3), x_new, y_new)
    print(f"   degree 15 against degree 3 on new points: {ratio:,.0f} times the error")
    edge = np.array([0.95])
    print(
        f"   at x = 0.95 the wave is {curve(edge)[0]:.2f}, degree 15 says {(powers(edge, 15) @ fit(x, y, 15))[0]:.1f}; "
        f"the rightmost point to learn is at {x.max():.2f}, the rightmost to validate at {x_val.max():.2f}"
    )
    best = min(range(1, 16), key=lambda d: mse(fit(x, y, d), x_val, y_val))
    print(f"   validation picks degree {best}: new {mse(fit(x, y, best), x_new, y_new):.3f}")

    # 3a. more data: the same degrees learnt from bigger draws, measured on the same new points
    for n in (20, 50, 100, 200, 1000):
        more = (x, y) if n == 20 else data(n, np.random.default_rng(500 + n))
        print(
            f"3a. {n:>4} points: degree 3 new {mse(fit(*more, 3), x_new, y_new):.3f}, "
            f"degree 15 new {mse(fit(*more, 15), x_new, y_new):.3f}, "
            f"largest weight {np.abs(fit(*more, 15)).max():,.0f}"
        )

    # 3b. variance: the same degrees fitted on five other draws of 20 points, read at x = 0.5
    for degree in (1, 3, 15):
        reads = [
            (powers(np.array([0.5]), degree) @ fit(*data(20, np.random.default_rng(100 + k)), degree))[0]
            for k in range(5)
        ]
        print(f"3b. degree {degree:>2} at x = 0.5 on five other draws: " + ", ".join(f"{r:.2f}" for r in reads))
        mean = np.mean(reads)
        squares = [(r - mean) ** 2 for r in reads]
        print(
            f"    mean {mean:.3f}, bias (mean − 1) {mean - 1:.3f}; squared gaps to the mean "
            + ", ".join(f"{q:.4f}" for q in squares)
            + f"; variance {np.mean(squares):.4f}"
        )

    # 4. L2 on degree 15, λ picked by validation
    print(f"4. without L2, degree 15: Σw² {np.sum(fit(x, y, 15) ** 2):,.0f}")
    lams = (0.0001, 0.001, 0.01, 0.1, 1.0)
    for lam in lams:
        w = ridge(x, y, 15, lam)
        print(
            f"4. L2 λ={lam:<6}: its points {mse(w, x, y):.3f} + λ·Σw² {lam * np.sum(w**2):.4f}, "
            f"validation {mse(w, x_val, y_val):.3f}, new {mse(w, x_new, y_new):.3f}, Σw² {np.sum(w**2):.2f}"
        )
    lam = min(lams, key=lambda lam: mse(ridge(x, y, 15, lam), x_val, y_val))
    print(f"   validation picks λ={lam}: new {mse(ridge(x, y, 15, lam), x_new, y_new):.3f}")

    # 4b. 5-fold cross-validation over the 30 points: every point validates once
    x30, y30 = np.concatenate([x, x_val]), np.concatenate([y, y_val])
    folds = np.array_split(np.random.default_rng(7).permutation(30), 5)

    def cross_validation(lam):
        errors = []
        for fold in folds:
            learn = np.ones(30, bool)
            learn[fold] = False
            errors.append(mse(ridge(x30[learn], y30[learn], 15, lam), x30[fold], y30[fold]))
        return float(np.mean(errors))

    for lam in lams:
        print(f"4b. L2 λ={lam:<6}: 5-fold cross-validation {cross_validation(lam):.3f}")
    lam = min(lams, key=cross_validation)
    print(f"   cross-validation picks λ={lam}; refitted on the 30 points: new {mse(ridge(x30, y30, 15, lam), x_new, y_new):.3f}")

    # 5. L1 on degree 15: powers switched off
    for w in (0.1, 0.05, 0.0):
        print(f"5. a weight of {w}: w² = {w**2:.4f}, |w| = {abs(w):.2f}")
    lams = (0.001, 0.01, 0.1)
    for lam in lams:
        w = lasso(x, y, 15, lam)
        alive = [k for k in range(16) if w[k] != 0]
        print(
            f"5. L1 λ={lam:<5}: validation {mse(w, x_val, y_val):.3f}, new {mse(w, x_new, y_new):.3f}, "
            f"weights exactly 0: {16 - len(alive)} of 16, kept powers {alive}"
        )
    lam = min(lams, key=lambda lam: mse(lasso(x, y, 15, lam), x_val, y_val))
    w = lasso(x, y, 15, lam)
    print(f"   validation picks λ={lam}: new {mse(w, x_new, y_new):.3f}")
    print("   its weights: " + ", ".join(f"x^{k} {w[k]:.3f}" for k in range(16) if w[k] != 0))
    print(
        f"   x^15 is almost 0 inside: 0.5^15 = {0.5**15:.5f}, 0.95^15 = {0.95**15:.2f}; "
        f"at x = 0.95 L1 says {(powers(edge, 15) @ w)[0]:.2f}"
    )

    # 6. a network with far more weights than points: too long, stopping early, dropout
    sets = ((x, y), (x_val, y_val), (x_new, y_new))
    net, plain = train(*sets, p=0.0)
    sizes = " + ".join(str(p.size) for p in net.params)
    print(f"6. network 1→50→50→1: {sizes} = {net.count()} weights for 20 points")
    for step, tr, va, new in plain:
        if step in (1000, 10_000, 50_000, 200_000):
            print(f"   step {step:>7}: its points {tr:.3f}, validation {va:.3f}, new {new:.3f}")
    step, tr, va, new = min(plain, key=lambda h: h[2])
    print(f"   stopping where validation is lowest: step {step}, validation {va:.3f}, new {new:.3f}")
    print(f"7. dropout p = 0.2: the neurons left on are multiplied by 1/(1 − 0.2) = {1 / (1 - 0.2):.2f}")
    _, dropped = train(*sets, p=0.2)
    step, tr, va, new = dropped[-1]
    print(f"7. dropout 20 %, step {step}: its points {tr:.3f}, validation {va:.3f}, new {new:.3f}")

    # 8. L2 on the network (weight decay), λ picked by validation
    decays = {}
    for decay in (0.0001, 0.001, 0.01):
        _, decayed = train(*sets, p=0.0, decay=decay)
        decays[decay] = decayed[-1]
        step, tr, va, new = decayed[-1]
        print(f"8. weight decay λ={decay:<6} step {step}: its points {tr:.3f}, validation {va:.3f}, new {new:.3f}")
    decay = min(decays, key=lambda d: decays[d][2])
    print(f"   validation picks λ={decay}: new {decays[decay][3]:.3f}")
