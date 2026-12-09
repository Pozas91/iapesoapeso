"""Normalisation and residual connections: the numbers of route video 09 (folder 37).

The XOR network of video 08, with layers of 32 ReLU neurons and He initialisation, stacked 20, 50, 100
and 200 deep. Each piece can be switched on separately: LayerNorm (before each layer, as in GPT-2, or
after the sum, as in the 2017 transformer), residual connections h + f(h), residual branches that start
small (weights divided by √N, as in GPT-2) and GPT-2's narrow bell (σ = 0.02).
Run:  python norm.py
"""

import sys
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
Y = np.array([[0], [1], [1], [0]], float)


@dataclass(frozen=True)
class Config:
    layers: int = 50  # hidden layers
    width: int = 32
    init: str = "he"  # "he": σ = √(2/n); "gpt2": σ = 0.02 for every weight
    norm: str = ""  # "": none; "pre": LayerNorm before each layer and at the end (GPT-2); "post": after the sum
    residual: bool = False  # h + f(h) instead of f(h)
    small_branches: bool = False  # residual branches start with their weights divided by √layers (GPT-2)


def create(cfg, rng):
    sizes = [2] + [cfg.width] * cfg.layers + [1]
    net = []
    for i, (n_in, n_out) in enumerate(pairwise(sizes)):
        s = 0.02 if cfg.init == "gpt2" else np.sqrt(2 / n_in)
        if cfg.small_branches and 0 < i < cfg.layers:
            s /= np.sqrt(cfg.layers)
        net.append([rng.normal(0, s, (n_in, n_out)), np.zeros(n_out)])
    return net


def layer_norm(h, eps=1e-5):
    """Each row (one example) to mean 0 and standard deviation 1, as bus B in video 07."""
    mu, var = h.mean(1, keepdims=True), h.var(1, keepdims=True)
    return (h - mu) / np.sqrt(var + eps), (h, mu, var, eps)


def layer_norm_back(g, cache):
    h, mu, var, eps = cache
    n, inv = h.shape[1], 1 / np.sqrt(var + eps)
    xhat = (h - mu) * inv
    return inv / n * (n * g - g.sum(1, keepdims=True) - xhat * (g * xhat).sum(1, keepdims=True))


def forward(cfg, net):
    h, tape = X, []
    for i, (W, b) in enumerate(net[:-1]):
        # the first layer only lifts the 2 inputs to the width
        inner = i > 0
        u, pre = layer_norm(h) if cfg.norm == "pre" and inner else (h, None)
        z = u @ W + b
        a = np.maximum(z, 0)
        res = cfg.residual and inner
        s = h + a if res else a
        h, post = layer_norm(s) if cfg.norm == "post" and inner else (s, None)
        tape.append((u, pre, z, res, post))
    # GPT-2's last LayerNorm
    h, final = layer_norm(h) if cfg.norm == "pre" else (h, None)
    W, b = net[-1]
    # sigmoid output and MSE, as in video 04
    out = 1 / (1 + np.exp(-np.clip(h @ W + b, -500, 500)))
    return out, h, tape, final


def gradients(cfg, net):
    out, h, tape, final = forward(cfg, net)
    grads = [None] * len(net)
    delta = 2 * (out - Y) / len(X) * out * (1 - out)
    grads[-1] = [h.T @ delta, delta.sum(0)]
    gh = delta @ net[-1][0].T
    if final is not None:
        gh = layer_norm_back(gh, final)
    for i in range(len(net) - 2, -1, -1):
        u, pre, z, res, post = tape[i]
        if post is not None:
            gh = layer_norm_back(gh, post)
        gz = gh * (z > 0)
        grads[i] = [u.T @ gz, gz.sum(0)]
        gu = gz @ net[i][0].T
        if pre is not None:
            gu = layer_norm_back(gu, pre)
        gh = gh + gu if res else gu  # the residual path hands the gradient back untouched
    return out, grads


def loss(cfg, net):
    return float(((forward(cfg, net)[0] - Y) ** 2).mean())


def check(cfg, seed=0, eps=1e-7):
    """Largest relative gap between backprop and a numerical derivative, on a few weights."""
    net = create(cfg, np.random.default_rng(seed))
    _, g = gradients(cfg, net)
    worst = 0.0
    for layer in (0, len(net) // 2, len(net) - 1):
        W = net[layer][0]
        for idx in ((0, 0), (W.shape[0] - 1, W.shape[1] - 1)):
            old = W[idx]
            W[idx] = old + eps
            up = loss(cfg, net)
            W[idx] = old - eps
            down = loss(cfg, net)
            W[idx] = old
            num = (up - down) / (2 * eps)
            worst = max(worst, abs(num - g[layer][0][idx]) / max(1e-12, abs(num) + abs(g[layer][0][idx])))
    return worst


def first_gradient(cfg, nets=10):
    """Size of the gradient that reaches the first layer's weights at birth, median of several networks."""
    with np.errstate(over="ignore", invalid="ignore"):  # it can overflow to infinity: that is the result
        sizes = [np.linalg.norm(gradients(cfg, create(cfg, np.random.default_rng(s)))[1][0][0]) for s in range(nets)]
    return float(np.median([g if np.isfinite(g) else np.inf for g in sizes]))


def saturated(cfg, nets=10, steps=(0, 1)):
    """How many networks have the output sigmoid stuck on its flat part (below 0.01 or above 0.99) for the
    three inputs that are not 0 0, at birth and after each number of training steps."""
    counts = []
    for n in steps:
        stuck = 0
        for s in range(nets):
            net = create(cfg, np.random.default_rng(s))
            train(cfg, net, epochs=n)
            out = forward(cfg, net)[0][1:]
            stuck += bool(((out < 0.01) | (out > 0.99)).all())
        counts.append(stuck)
    return counts


def stream(cfg, nets=10):
    """Typical size (RMS) of the last hidden state at birth, before any final LayerNorm."""
    sizes = []
    for s in range(nets):
        net = create(cfg, np.random.default_rng(s))
        _, h, _, final = forward(cfg, net)
        last = final[0] if final else h  # the cache of the final LayerNorm keeps what entered it
        sizes.append(np.sqrt((last**2).mean()))
    return float(np.median(sizes))


def train(cfg, net, eta=0.1, epochs=2000, tolerance=0.1):
    for epoch in range(epochs):
        with np.errstate(over="ignore", invalid="ignore"):  # a gradient that explodes ends the run below
            out, g = gradients(cfg, net)
        if not all(np.isfinite(gW).all() for gW, _ in g):
            return None
        if (np.abs(out - Y) < tolerance).all():
            return epoch
        for (W, b), (gW, gb) in zip(net, g, strict=True):
            W -= eta * gW
            b -= eta * gb
    return None


def solved(cfg, nets=10, **kw):
    r = [train(cfg, create(cfg, np.random.default_rng(s)), **kw) for s in range(nets)]
    ok = [e for e in r if e is not None]
    return len(ok), nets, (int(np.median(ok)) if ok else None)


VARIANTS = {
    "plain": Config(),
    "norm only": Config(norm="pre"),
    "residual only": Config(residual=True),
    "residual, small branches": Config(residual=True, small_branches=True),
    "post-norm + residual": Config(norm="post", residual=True),
    "pre-norm + residual": Config(norm="pre", residual=True),
    "GPT-2 recipe": Config(norm="pre", residual=True, small_branches=True, init="gpt2"),
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # σ, × and √ on any console
    print("backprop vs numerical derivative (worst relative gap):")
    for name, cfg in VARIANTS.items():
        print(f"  {name:25s} {check(Config(**{**cfg.__dict__, 'layers': 6, 'width': 8})):.1e}")

    for layers in (50, 200):
        count = sum(W.size + b.size for W, b in create(Config(layers=layers), np.random.default_rng(0)))
        print(f"\nNetwork card: {layers} hidden layers of 32: 2·32+32 + {layers - 1}·(32·32+32) + 32+1 = {count}")

    print("\n1. LayerNorm by hand: bus B of video 07 as the outputs of one layer")
    bus = np.array([[13.0, 19, 21, 22, 25]])
    print(f"  {bus[0].tolist()}  mean {bus.mean():g}  variance {bus.var():g}  std {bus.std():g}")
    print("  normalised", layer_norm(bus)[0].round(4).tolist())
    for k in (10, 0.02):
        print(
            f"  times {k:g}: {(k * bus)[0].round(4).tolist()} -> normalised", layer_norm(k * bus)[0].round(4).tolist()
        )

    print("\n2. Why the residual path keeps the gradient: the derivative of h + f(h) is 1 + f'(h)")
    print(f"  sigmoid at most 0.25 per layer, 10 layers: 0.25^10 = {0.25**10:.3g}; the direct path: 1^10 = 1")
    print(f"  GPT-2's small branches with 20 layers: weights divided by √20 = {np.sqrt(20):.3g}")
    print(f"  GPT-2's bell in a layer of 32: n·σ² = 32 · 0.02² = {32 * 0.02**2:.4g} per layer")

    print("\n3. XOR, layers of 32, η = 0.1, 2000 epochs, 10 networks: solved, nets, median epochs;")
    print("   first-layer gradient at birth; typical size of the last hidden state at birth")
    for layers in (20, 50, 100, 200):
        for name, cfg in VARIANTS.items():
            c = Config(**{**cfg.__dict__, "layers": layers})
            print(
                f"  {layers:3d} {name:25s} {solved(c)}  grad {first_gradient(c):.2g}  size {stream(c):.3g}", flush=True
            )

    print("\n4. Why the small branches still fail, 20 layers: networks of 10 whose output sigmoid is stuck")
    print("   below 0.01 or above 0.99 for inputs 0 1, 1 0 and 1 1 (at birth, after 1 step, after 2000)")
    c = Config(**{**VARIANTS["residual, small branches"].__dict__, "layers": 20})
    print(f"  {saturated(c, steps=(0, 1, 2000))}")


if __name__ == "__main__":
    main()
