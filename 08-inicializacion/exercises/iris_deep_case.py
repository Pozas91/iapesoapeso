"""Real case: the initialisation of the video on the Iris flowers, with a network 20 layers deep.

From the four measurements of a flower (cm), tell its species: 4 inputs, 20 ReLU hidden layers of
32, and a softmax over the 3 species with cross-entropy (video 05). The video's XOR only had inputs
0 and 1; He's rule keeps the size of whatever comes in, so the units of the input still matter.
Run:  python iris_deep_case.py   (needs numpy, like ../init.py)
"""

import csv
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

ROWS = list(csv.DictReader(Path(__file__).with_name("iris.csv").read_text(encoding="utf-8").splitlines()))
SPECIES = sorted({r["especie"] for r in ROWS})
CM = np.array([[float(r[k]) for k in ROWS[0] if k != "especie"] for r in ROWS])
Y = np.array([SPECIES.index(r["especie"]) for r in ROWS])
INPUTS = {"cm": CM, "standardised": (CM - CM.mean(0)) / CM.std(0)}

# Standard deviation of the bell each weight is drawn from, for a layer with n_in inputs and n_out outputs
INITS = {
    "normal": lambda n_in, n_out: 1.0,
    "small": lambda n_in, n_out: 0.01,
    "glorot": lambda n_in, n_out: np.sqrt(2 / (n_in + n_out)),
    "he": lambda n_in, n_out: np.sqrt(2 / n_in),
}
LAYERS, WIDTH = 20, 32


def create(init, seed, layers=LAYERS, width=WIDTH):
    rng = np.random.default_rng(seed)
    sizes = [4] + [width] * layers + [len(SPECIES)]
    return [
        [rng.normal(0, INITS[init](n_in, n_out), (n_in, n_out)), np.zeros(n_out)] for n_in, n_out in pairwise(sizes)
    ]


def forward(net, X):
    """Logits and, for each hidden layer, what comes in (h) and its z."""
    h, tape = X, []
    for W, b in net[:-1]:
        z = h @ W + b
        tape.append((h, z))
        h = np.maximum(z, 0)
    W, b = net[-1]
    return h @ W + b, h, tape


def softmax(logits):
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def loss(net, X):
    """Mean cross-entropy: minus the log of the probability given to the right species."""
    logits = forward(net, X)[0]
    top = logits.max(1)
    log_sum = top + np.log(np.exp(logits - top[:, None]).sum(1))  # log of the softmax's denominator, without overflow
    return float((log_sum - logits[np.arange(len(Y)), Y]).mean())


def gradients(net, X):
    logits, h, tape = forward(net, X)
    delta = softmax(logits)
    delta[np.arange(len(Y)), Y] -= 1
    delta /= len(Y)
    grads = [None] * len(net)
    grads[-1] = [h.T @ delta, delta.sum(0)]
    gh = delta @ net[-1][0].T
    for i in range(len(net) - 2, -1, -1):
        h_in, z = tape[i]
        gz = gh * (z > 0)
        grads[i] = [h_in.T @ gz, gz.sum(0)]
        gh = gz @ net[i][0].T
    return grads


def train(net, X, eta=0.05, epochs=2000):
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(epochs):
            for (W, b), (gW, gb) in zip(net, gradients(net, X), strict=True):
                W -= eta * gW
                b -= eta * gb
    return net


def errors(net, X):
    with np.errstate(over="ignore", invalid="ignore"):
        logits = forward(net, X)[0]
    if not np.isfinite(logits).all():
        return None  # the network blew up during training
    return int((logits.argmax(1) != Y).sum())


def rms(a):
    """Typical size: the square root of the mean square."""
    return float(np.sqrt((a**2).mean()))


def sizes(net, X):
    """Typical size of what enters hidden layers 1, 10 and 20, and of the logits."""
    logits, _, tape = forward(net, X)
    return [rms(tape[i][1]) for i in (0, 9, 19)] + [rms(logits)]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # ≈ and · on any console
    params = sum(W.size + b.size for W, b in create("he", 0))
    print(
        f"{len(Y)} flores, {len(SPECIES)} especies · red de {LAYERS} capas ocultas de {WIDTH}: {params} pesos y sesgos"
    )
    print(
        f"media de los cuadrados de la entrada: en cm {(CM**2).mean():.2f} · estandarizada {(INPUTS['standardised'] ** 2).mean():.2f}"
    )
    print(f"sin saber nada (un tercio a cada especie), la pérdida es ln 3 = {np.log(3):.4f}")
    for name, X in INPUTS.items():
        print(f"-- entrada {'en cm' if name == 'cm' else 'estandarizada'} --")
        print(
            "   tamaño típico al nacer en las capas 1, 10 y 20, y en los logits · pérdida al nacer · fallos tras 2000 épocas"
        )
        for init in INITS:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                birth = np.median([sizes(create(init, s), X) for s in range(10)], 0)
                start = np.median([loss(create(init, s), X) for s in range(10)])
            errs = [errors(train(create(init, s), X), X) for s in range(5)]
            shown = ", ".join("explota" if e is None else str(e) for e in errs)
            print(f"   {init:7s} " + "  ".join(f"{v:9.3g}" for v in birth) + f" · {start:9.4g} · {shown}")
