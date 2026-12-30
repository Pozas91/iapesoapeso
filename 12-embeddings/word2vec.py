"""A tiny skip-gram (word2vec) trained with the softmax and the cross-entropy of the softmax video."""

import numpy as np

CORPUS = [
    "el gato duerme en el sofá",
    "el perro duerme en el sofá",
    "el gato come pescado",
    "el perro come carne",
    "el gato juega en el jardín",
    "el perro juega en el jardín",
    "el niño come pan",
    "el niño juega en el parque",
    "la niña come pan",
    "la niña juega en el parque",
]


def pairs(corpus, window=2):
    """(word, neighbour) for every neighbour up to `window` positions away."""
    out = []
    for sentence in corpus:
        w = sentence.split()
        for i, word in enumerate(w):
            for j in range(max(0, i - window), min(len(w), i + window + 1)):
                if j != i:
                    out.append((word, w[j]))
    return out


def train(corpus, dims=2, epochs=3000, eta=0.1, seed=0):
    vocab = sorted({w for s in corpus for w in s.split()})
    index = {w: i for i, w in enumerate(vocab)}
    data = np.array([(index[a], index[b]) for a, b in pairs(corpus)])
    rng = np.random.default_rng(seed)
    E = rng.normal(0, 0.1, (len(vocab), dims))  # the embeddings: one row per word
    W = rng.normal(0, 0.1, (dims, len(vocab)))  # output layer: scores for every possible neighbour
    for epoch in range(epochs + 1):
        h = E[data[:, 0]]
        logits = h @ W
        logits -= logits.max(1, keepdims=True)
        q = np.exp(logits)
        q /= q.sum(1, keepdims=True)
        loss = -np.log(q[np.arange(len(data)), data[:, 1]]).mean()
        if epoch % 1000 == 0:
            print(f"  epoch {epoch}: cross-entropy {loss:.3f}")
        g = q
        g[np.arange(len(data)), data[:, 1]] -= 1  # q - y, the gradient of the cross-entropy
        g /= len(data)
        gW = h.T @ g
        gh = g @ W.T
        W -= eta * gW
        np.add.at(E, data[:, 0], -eta * gh)
    return vocab, E


if __name__ == "__main__":
    cat, car = np.zeros(50_257), np.zeros(50_257)  # GPT-2 tokens " cat" and " car" as one-hot vectors
    cat[3797], car[1097] = 1, 1
    print(f"one-hot: any two different tokens are {np.linalg.norm(cat - car):.3f} apart")
    words = sum(len(s.split()) for s in CORPUS)
    vocab_size = len({w for s in CORPUS for w in s.split()})
    print(
        f"{len(CORPUS)} sentences, {words} words, {vocab_size} different, {len(pairs(CORPUS))} (word, neighbour) pairs"
    )
    print(f"learned: {vocab_size} x 2 embedding numbers + 2 x {vocab_size} output weights = {4 * vocab_size}")
    vocab, E = train(CORPUS)
    v = dict(zip(vocab, E, strict=True))
    # in 2D the angle saturates, so the plane is read with distances
    for a, b in [
        ("gato", "perro"),
        ("pescado", "carne"),
        ("sofá", "jardín"),
        ("niño", "niña"),
        ("gato", "sofá"),
        ("gato", "pan"),
    ]:
        print(f"  distance({a}, {b}) = {np.linalg.norm(v[a] - v[b]):.2f}")
    for w in vocab:
        print(f"  {w:8s} ({v[w][0]:+.2f}, {v[w][1]:+.2f})")
