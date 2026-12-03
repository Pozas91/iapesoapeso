"""How the initial weights decide whether a deep network can learn: the XOR network of video 04,
50 layers deep, born with weights drawn from bells of different widths."""

import sys
from itertools import pairwise

import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
Y = np.array([[0], [1], [1], [0]], float)

ACTIVATIONS = {
    "relu": (lambda z: np.maximum(z, 0), lambda a, z: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda a, z: 1 - a**2),
}

# Standard deviation of the bell each weight is drawn from, for a layer with n_in inputs and n_out outputs
INITS = {
    "normal": lambda n_in, n_out: 1.0,
    "small": lambda n_in, n_out: 0.01,
    "lecun": lambda n_in, n_out: np.sqrt(1 / n_in),  # 1998: variance 1/n
    "glorot": lambda n_in, n_out: np.sqrt(2 / (n_in + n_out)),  # 2010: average of forward and backward
    "he": lambda n_in, n_out: np.sqrt(2 / n_in),  # 2015: twice, because ReLU switches off half
    "pytorch": lambda n_in, n_out: np.sqrt(1 / (3 * n_in)),  # nn.Linear: uniform(-1/√n, 1/√n)
}


def create(init, layers, width, rng):
    sizes = [2] + [width] * layers + [1]
    net = []
    for n_in, n_out in pairwise(sizes):
        s = INITS[init](n_in, n_out)
        if init == "pytorch":  # nn.Linear draws from a uniform, not from a bell
            W = rng.uniform(-1, 1, (n_in, n_out)) / np.sqrt(n_in)
        else:
            W = rng.normal(0, s, (n_in, n_out))
        net.append([W, np.zeros(n_out)])
    return net


def forward(net, activation):
    f, _ = ACTIVATIONS[activation]
    h, tape = X, []
    for W, b in net[:-1]:
        z = h @ W + b
        a = f(z)
        tape.append((h, z, a))
        h = a
    W, b = net[-1]
    out = 1 / (1 + np.exp(-np.clip(h @ W + b, -500, 500)))  # sigmoid output and MSE, as in video 04
    return out, h, tape


def gradients(net, activation):
    _, df = ACTIVATIONS[activation]
    out, h, tape = forward(net, activation)
    grads = [None] * len(net)
    delta = 2 * (out - Y) / len(X) * out * (1 - out)
    grads[-1] = [h.T @ delta, delta.sum(0)]
    gh = delta @ net[-1][0].T
    for i in range(len(net) - 2, -1, -1):
        h_in, z, a = tape[i]
        gz = gh * df(a, z)
        grads[i] = [h_in.T @ gz, gz.sum(0)]
        gh = gz @ net[i][0].T
    return out, grads


def check(seed=0, eps=1e-6):
    """Largest relative gap between backprop and a numerical derivative (tanh: no corners)."""
    net = create("glorot", 10, 8, np.random.default_rng(seed))
    _, g = gradients(net, "tanh")
    worst = 0.0
    for layer in (0, 5, len(net) - 1):
        W = net[layer][0]
        old = W[0, 0]
        W[0, 0] = old + eps
        up = float(((forward(net, "tanh")[0] - Y) ** 2).mean())
        W[0, 0] = old - eps
        down = float(((forward(net, "tanh")[0] - Y) ** 2).mean())
        W[0, 0] = old
        num = (up - down) / (2 * eps)
        worst = max(worst, abs(num - g[layer][0][0, 0]) / (abs(num) + abs(g[layer][0][0, 0])))
    return worst


def signal(init, activation="relu", layers=50, width=64, nets=100):
    """Typical size (RMS) of what enters each hidden layer at birth, median of many networks."""
    sizes = [
        [
            np.sqrt((z**2).mean())
            for _, z, _ in forward(create(init, layers, width, np.random.default_rng(s)), activation)[2]
        ]
        for s in range(nets)
    ]
    return np.median(sizes, 0)


def first_gradient(init, activation="relu", layers=50, width=64, nets=20):
    """Size of the gradient that reaches the first layer's weights at birth."""
    return float(
        np.median(
            [
                np.linalg.norm(gradients(create(init, layers, width, np.random.default_rng(s)), activation)[1][0][0])
                for s in range(nets)
            ]
        )
    )


def train(net, activation, eta=0.05, epochs=2000, tolerance=0.1):
    for epoch in range(epochs):
        out, g = gradients(net, activation)
        if not np.isfinite(out).all():
            return None
        if (np.abs(out - Y) < tolerance).all():
            return epoch
        for (W, b), (gW, gb) in zip(net, g, strict=True):
            W -= eta * gW
            b -= eta * gb
    return None


def solved(init, activation="relu", layers=50, width=64, nets=10, **kw):
    r = [train(create(init, layers, width, np.random.default_rng(s)), activation, **kw) for s in range(nets)]
    ok = [e for e in r if e is not None]
    return len(ok), nets, (int(np.median(ok)) if ok else None)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # σ, × and √ on any console
    print(f"backprop vs numerical derivative: worst relative gap {check():.1e}")

    z = np.array([-3, -1, 1, 3], float)
    relu = np.maximum(z, 0)
    print(f"\nReLU halves the mean square: {z} -> {(z**2).mean():g}; {relu} -> {(relu**2).mean():g}")

    n = 64
    print(f"\nPer layer, the mean square is multiplied by n·σ² (×½ after ReLU), n = {n}:")
    for name in INITS:
        s = INITS[name](n, n)
        print(
            f"  {name:8s} σ = {s:.4f}  n·σ² = {n * s * s:.4g}  with ReLU {n * s * s / 2:.4g}  50 layers {(n * s * s / 2) ** 50:.3g}"
        )
    print("Typical size (the square root of the mean square) with ReLU: per layer, after 9 and after 50 layers:")
    for name in INITS:
        f = np.sqrt(n * INITS[name](n, n) ** 2 / 2)
        print(f"  {name:8s} ×{f:.3g}  {f**9:.3g}  {f**50:.3g}")

    params = 2 * n + n + 49 * (n * n + n) + n + 1
    print(f"\nNetwork card: 50 hidden layers of {n}, {params} weights and biases")

    print("\nRMS entering hidden layers 1, 10, 25, 50 (ReLU, width 64, median of 100 networks):")
    for name in INITS:
        s = signal(name)
        print(f"  {name:8s} " + "  ".join(f"{s[i]:.3g}" for i in (0, 9, 24, 49)))
    s = signal("glorot", "tanh")
    print("  glorot + tanh " + "  ".join(f"{s[i]:.3g}" for i in (0, 9, 24, 49)))

    print("\nGradient reaching the first layer at birth (ReLU, 50 layers):")
    for name in INITS:
        print(f"  {name:8s} {first_gradient(name):.3g}")

    print("\nXOR learned (10 networks, 50 layers of 64, ReLU, η = 0.05, 2000 epochs): solved, nets, median epochs")
    for name in INITS:
        print(f"  {name:8s} {solved(name)}")
    print(f"  glorot + tanh {solved('glorot', 'tanh')}")

    print("\nThe bridge: He, layers of 32, η = 0.1, 2000 epochs; solved, nets, median epochs; first-layer gradient")
    for layers in (20, 50, 100, 200):
        result = solved("he", layers=layers, width=32, eta=0.1)
        grad = first_gradient("he", layers=layers, width=32, nets=10)
        print(f"  {layers:3d} layers {result}  {grad:.2g}")

    gpt2()

    # nn.Linear calls kaiming_uniform_(a=√5): bound = √3 · gain / √n, with gain = √(2 / (1 + a²))
    gain = np.sqrt(2 / (1 + 5))
    print(f"\nPyTorch nn.Linear, n = {n}: kaiming_uniform_(a=√5) gain {gain:.4f}, bound {np.sqrt(3) * gain / np.sqrt(n):.4f}")
    print(f"  uniform(-1/√{n}, 1/√{n}): bound {1 / np.sqrt(n):.4f}, σ = bound/√3 = {1 / np.sqrt(3 * n):.4f}")


def gpt2(d: int = 768, layers: int = 12) -> None:
    """GPT-2 small: its fixed σ = 0.02 against the 1/n rule, and the narrower σ of the layers that feed
    the residual connections, 0.02 / √(2 · layers) (Hugging Face's GPT2PreTrainedModel._init_weights)."""
    print(f"\nGPT-2 small: width {d}, 1/√{d} = {1 / np.sqrt(d):.4f}; with σ = 0.02, n·σ² = {d * 0.02**2:.3f}")
    print(f"  residual layers: 0.02 / √(2·{layers}) = 0.02 / √{2 * layers} = {0.02 / np.sqrt(2 * layers):.4f}")


if __name__ == "__main__":
    main()
