"""The dot product and the cosine similarity, by hand, with three vectors of three numbers.

The numbers are made up for the example (three made-up traits: animal, pet, engine). Real embeddings
have no named traits: what each of their numbers means is not decided by anyone.
"""

import math

VECTORS = {
    "gato": (4, 3, 0),
    "perro": (3, 4, 0),
    "coche": (0, 0, 5),
}


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def length(a):
    return math.sqrt(dot(a, a))


if __name__ == "__main__":
    for word, v in VECTORS.items():
        squares = " + ".join(f"{x}²" for x in v)
        print(f"|{word}| = sqrt({squares}) = sqrt({dot(v, v)}) = {length(v):g}")
    for a, b in (("gato", "perro"), ("gato", "coche")):
        u, v = VECTORS[a], VECTORS[b]
        terms = " + ".join(f"{x}·{y}" for x, y in zip(u, v, strict=True))
        cos = dot(u, v) / (length(u) * length(v))
        print(f"{a}·{b} = {terms} = {dot(u, v)}")
        print(f"  cos({a}, {b}) = {dot(u, v)} / ({length(u):g} · {length(v):g}) = {cos:.2f}")
