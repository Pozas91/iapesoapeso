"""Solutions of exercises.md. Run:  python solutions.py  (takes about a minute and a half)"""

import sys

import numpy as np
from iris_deep_case import CM, INPUTS, create, errors, forward, rms, train

sys.stdout.reconfigure(encoding="utf-8")

print("== 1. La primera capa, a mano: la primera flor con la regla de He (4 entradas) ==")
for name, x in (("en cm", CM[0]), ("estandarizada", INPUTS["standardised"][0])):
    squares = " + ".join(f"({v:.3f})²" if v < 0 else f"{v:.3f}²" for v in x)
    ms = float((x**2).mean())
    print(f"{name}: ({squares}) / 4 = {ms:.3f}")
    print(
        f"   media de los cuadrados de z = 4 · 2/4 · {ms:.3f} = {2 * ms:.3f} · tamaño típico √{2 * ms:.3f} = {np.sqrt(2 * ms):.2f}"
    )

print("== 2. El paso de aprendizaje con la entrada en cm (He, 5 redes, 2000 épocas) ==")
for eta in (0.05, 0.02, 0.01, 0.005):
    errs = [errors(train(create("he", s), CM, eta=eta), CM) for s in range(5)]
    print(f"   η = {eta:<5g} fallos: " + ", ".join("explota" if e is None else str(e) for e in errs))
first = [float(np.abs(train(create("he", s), CM, epochs=1)[0][0] - create("he", s)[0][0]).max()) for s in range(5)]
print(
    f"   con η = 0,05, el mayor cambio de un peso de la primera capa en la primera época: {[round(f, 3) for f in first]}"
)
standardised = [
    float(np.abs(train(create("he", s), INPUTS["standardised"], epochs=1)[0][0] - create("he", s)[0][0]).max())
    for s in range(5)
]
print(f"   lo mismo con la entrada estandarizada: {[round(f, 3) for f in standardised]}")

print("== 3. La suerte del sorteo: tamaño típico en la capa 20 (He, estandarizada, 100 redes) ==")
for width in (8, 32, 128):
    sizes = [rms(forward(create("he", s, width=width), INPUTS["standardised"])[2][19][1]) for s in range(100)]
    low, mid, high = np.percentile(sizes, [10, 50, 90])
    print(f"   ancho {width:3d}: mediana {mid:.2f} · el 80 % central entre {low:.2f} y {high:.2f}")
