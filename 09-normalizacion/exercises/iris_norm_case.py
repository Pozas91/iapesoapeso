"""Real case: the normalisation and residual connections of the video on the Iris flowers, 50 layers deep.

From the four measurements of a flower (cm), tell its species: 4 inputs, 50 ReLU hidden layers of 32
with He initialisation, and a softmax over the 3 species with cross-entropy (video 05). Each piece of
the video can be switched on separately: LayerNorm before each layer (and at the end, as in GPT-2) and
the residual connection h + f(h). The video's XOR only had inputs 0 and 1; here the input can come in
centimetres or standardised.
Run:  python iris_norm_case.py   (needs numpy, like ../norm.py; takes about four minutes)
"""

import csv
import sys
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np

ROWS = list(csv.DictReader(Path(__file__).with_name("iris.csv").read_text(encoding="utf-8").splitlines()))
SPECIES = sorted({r["especie"] for r in ROWS})
CM = np.array([[float(r[k]) for k in ROWS[0] if k != "especie"] for r in ROWS])
Y = np.array([SPECIES.index(r["especie"]) for r in ROWS])
INPUTS = {"cm": CM, "standardised": (CM - CM.mean(0)) / CM.std(0)}
LABELS = {"cm": "en cm", "standardised": "estandarizada"}


@dataclass(frozen=True)
class Config:
    layers: int = 50  # hidden layers
    width: int = 32
    norm: str = ""  # "": none; "layer": LayerNorm before each layer and at the end; "rms": RMSNorm (Llama)
    residual: bool = False  # h + f(h) instead of f(h)
    norm_input: bool = False  # also normalise the 4 measurements before the first layer (exercise 1)


VARIANTS = {
    "nada": Config(),
    "solo normalización": Config(norm="layer"),
    "solo residual": Config(residual=True),
    "normalización + residual": Config(norm="layer", residual=True),
}


def create(cfg, seed):
    rng = np.random.default_rng(seed)
    sizes = [4] + [cfg.width] * cfg.layers + [len(SPECIES)]
    return [[rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out)), np.zeros(n_out)] for n_in, n_out in pairwise(sizes)]


def normalise(kind, h, eps=1e-5):
    """Each row (one flower) to mean 0 and standard deviation 1 (LayerNorm), or only to typical size 1 (RMSNorm)."""
    mu = h.mean(1, keepdims=True) if kind == "layer" else np.zeros((len(h), 1))
    var = ((h - mu) ** 2).mean(1, keepdims=True)
    return (h - mu) / np.sqrt(var + eps), (kind, h, mu, var, eps)


def normalise_back(g, cache):
    kind, h, mu, var, eps = cache
    inv = 1 / np.sqrt(var + eps)
    xhat = (h - mu) * inv
    centred = g - g.mean(1, keepdims=True) if kind == "layer" else g
    return inv * (centred - xhat * (g * xhat).mean(1, keepdims=True))


def forward(cfg, net, X):
    """Logits, last hidden state, and for each hidden layer what is needed to go back."""
    h, tape = X, []
    for i, (W, b) in enumerate(net[:-1]):
        inner = i > 0  # the first layer only lifts the 4 measurements to the width
        u, pre = normalise(cfg.norm, h) if cfg.norm and (inner or cfg.norm_input) else (h, None)
        z = u @ W + b
        a = np.maximum(z, 0)
        res = cfg.residual and inner
        tape.append((u, pre, z, res))
        h = h + a if res else a
    h, final = normalise(cfg.norm, h) if cfg.norm else (h, None)  # GPT-2's last normalisation
    W, b = net[-1]
    return h @ W + b, h, tape, final


def softmax(logits):
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def loss(cfg, net, X, Y=Y):
    """Mean cross-entropy: minus the log of the probability given to the right species."""
    logits = forward(cfg, net, X)[0]
    top = logits.max(1)
    log_sum = top + np.log(np.exp(logits - top[:, None]).sum(1))  # log of the softmax's denominator, without overflow
    return float((log_sum - logits[np.arange(len(Y)), Y]).mean())


def gradients(cfg, net, X, Y=Y):
    logits, h, tape, final = forward(cfg, net, X)
    delta = softmax(logits)
    delta[np.arange(len(Y)), Y] -= 1
    delta /= len(Y)
    grads = [None] * len(net)
    grads[-1] = [h.T @ delta, delta.sum(0)]
    gh = delta @ net[-1][0].T
    if final is not None:
        gh = normalise_back(gh, final)
    for i in range(len(net) - 2, -1, -1):
        u, pre, z, res = tape[i]
        gz = gh * (z > 0)
        grads[i] = [u.T @ gz, gz.sum(0)]
        gu = gz @ net[i][0].T
        if pre is not None:
            gu = normalise_back(gu, pre)
        gh = gh + gu if res else gu  # the residual path hands the gradient back untouched
    return grads


def check(cfg, X, seed=0, eps=1e-6):
    """Largest relative gap between backprop and a numerical derivative, on a few weights."""
    net = create(cfg, seed)
    g = gradients(cfg, net, X)
    worst = 0.0
    for layer in (0, len(net) // 2, len(net) - 1):
        W = net[layer][0]
        for idx in ((0, 0), (W.shape[0] - 1, W.shape[1] - 1)):
            old = W[idx]
            W[idx] = old + eps
            up = loss(cfg, net, X)
            W[idx] = old - eps
            down = loss(cfg, net, X)
            W[idx] = old
            num = (up - down) / (2 * eps)
            worst = max(worst, abs(num - g[layer][0][idx]) / max(1e-12, abs(num) + abs(g[layer][0][idx])))
    return worst


def errors(cfg, net, X, Y=Y):
    with np.errstate(over="ignore", invalid="ignore"):
        logits = forward(cfg, net, X)[0]
    if not np.isfinite(logits).all():
        return None  # the network blew up during training
    return int((logits.argmax(1) != Y).sum())


def train(cfg, net, X, Y=Y, eta=0.05, epochs=1000):
    """Gradient descent with every flower; stops early if the network blows up."""
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(epochs):
            grads = gradients(cfg, net, X, Y)
            if not all(np.isfinite(gW).all() for gW, _ in grads):
                break
            for (W, b), (gW, gb) in zip(net, grads, strict=True):
                W -= eta * gW
                b -= eta * gb
    return net


def first_gradient(cfg, X, nets=5):
    """Size of the gradient that reaches the first layer's weights at birth, median of several networks."""
    with np.errstate(over="ignore", invalid="ignore"):
        sizes = [np.linalg.norm(gradients(cfg, create(cfg, s), X)[0][0]) for s in range(nets)]
    return float(np.median([g if np.isfinite(g) else np.inf for g in sizes]))


def stream(cfg, X, nets=5):
    """Typical size (RMS) of the last hidden state at birth, before the final normalisation."""
    sizes = []
    with np.errstate(over="ignore", invalid="ignore"):
        for s in range(nets):
            _, h, _, final = forward(cfg, create(cfg, s), X)
            last = final[1] if final else h  # the cache of the final normalisation keeps what entered it
            sizes.append(np.sqrt((last**2).mean()))
    return float(np.median(sizes))


def shown(errs):
    return ", ".join("explota" if e is None else str(e) for e in errs)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # · and η on any console
    params = sum(W.size + b.size for W, b in create(Config(), 0))
    print(f"{len(Y)} flores, {len(SPECIES)} especies · red de 50 capas ocultas de 32: {params} pesos y sesgos")
    print("retropropagación frente a derivada numérica (mayor diferencia relativa):")
    for name, cfg in VARIANTS.items():
        print(f"   {name:25s} {check(replace(cfg, layers=6, width=8), INPUTS['standardised']):.1e}")
    print("5 redes por caso, η = 0,05, 1000 épocas con las 150 flores")
    for name, X in INPUTS.items():
        print(f"-- entrada {LABELS[name]} --")
        print("   gradiente de la primera capa al nacer · tamaño típico de la última capa · fallos de 150")
        for variant, cfg in VARIANTS.items():
            errs = [errors(cfg, train(cfg, create(cfg, s), X), X) for s in range(5)]
            print(f"   {variant:25s} {first_gradient(cfg, X):9.3g} · {stream(cfg, X):9.3g} · {shown(errs)}", flush=True)
