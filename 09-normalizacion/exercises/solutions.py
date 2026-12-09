"""Solutions of exercises.md. Run:  python solutions.py  (takes about four minutes)"""

import sys
from dataclasses import replace

import numpy as np
from iris_norm_case import CM, INPUTS, LABELS, VARIANTS, Y, create, errors, normalise, shown, train

sys.stdout.reconfigure(encoding="utf-8")
BEST = VARIANTS["normalización + residual"]


def fmt(values):
    return "[" + ", ".join(f"{v:.4f}" for v in values) + "]"


print("== 1. Normalizar también la entrada: la primera flor en cm ==")
flower = CM[0]
mean = flower.mean()
var = ((flower - mean) ** 2).mean()
print(f"   flor {flower.tolist()} · media ({' + '.join(f'{v:g}' for v in flower)}) / 4 = {mean:.4f}")
print(
    f"   varianza ({' + '.join(f'{v - mean:.2f}²' if v >= mean else f'({v - mean:.2f})²' for v in flower)}) / 4 = {var:.4f} · desviación {np.sqrt(var):.4f}"
)
print(f"   normalizada            {fmt(normalise('layer', flower[None])[0][0])}")
print(f"   una flor el doble de grande {(2 * flower).tolist()} -> {fmt(normalise('layer', 2 * flower[None])[0][0])}")
for name, X in INPUTS.items():
    cfg = replace(BEST, norm_input=True)
    errs = [errors(cfg, train(cfg, create(cfg, s), X), X) for s in range(5)]
    print(f"   normalización + residual, normalizando también la entrada {LABELS[name]}: fallos {shown(errs)}")

print("== 2. Flores que la red no ha visto: 100 para entrenar, 50 para comprobar ==")
order = np.random.default_rng(0).permutation(len(Y))
fit, held = order[:100], order[100:]
mu, sd = CM[fit].mean(0), CM[fit].std(0)  # standardised with the training flowers only
X_fit, X_held = (CM[fit] - mu) / sd, (CM[held] - mu) / sd
print(f"   especies en las 50 de comprobación: {np.bincount(Y[held]).tolist()}")
for layers in (2, 50):
    cfg = replace(BEST, layers=layers)
    nets = [train(cfg, create(cfg, s), X_fit, Y[fit]) for s in range(5)]
    params = sum(W.size + b.size for W, b in nets[0])
    seen = [errors(cfg, n, X_fit, Y[fit]) for n in nets]
    unseen = [errors(cfg, n, X_held, Y[held]) for n in nets]
    print(
        f"   {layers:2d} capas ({params} pesos y sesgos): fallos en las 100 vistas {shown(seen)}"
        f" · en las 50 nuevas {shown(unseen)}"
    )

print("== 3. RMSNorm, la de Llama: sin restar la media ==")
bus = np.array([[13.0, 19, 21, 22, 25]])
squares = float((bus**2).mean())
print(f"   autobús B {bus[0].tolist()}: media de los cuadrados (169 + 361 + 441 + 484 + 625) / 5 = {squares:g}")
print(f"   tamaño típico √{squares:g} = {np.sqrt(squares):.4f} · normalizado {fmt(normalise('rms', bus)[0][0])}")
print(f"   con LayerNorm, en cambio                         {fmt(normalise('layer', bus)[0][0])}")
for name, X in INPUTS.items():
    cfg = replace(BEST, norm="rms")
    errs = [errors(cfg, train(cfg, create(cfg, s), X), X) for s in range(5)]
    print(f"   RMSNorm + residual, 50 capas, entrada {LABELS[name]}: fallos {shown(errs)}")
