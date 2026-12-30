# IA peso a peso · código de los vídeos

El código de cada vídeo del canal [IA peso a peso](https://www.youtube.com/@iapesoapeso), tal como
aparece en pantalla. Ejecútalo, cambia los números y mira qué pasa.

| Vídeo | Carpeta |
|---|---|
| 01 · El perceptrón: la neurona que aprendió a aprender | [`01-perceptron`](01-perceptron) |
| 02 · El descenso de gradiente: cómo aprende de verdad una IA | [`02-gradiente`](02-gradiente) |
| 03 · Backpropagation a mano: así aprende una red neuronal | [`03-backprop`](03-backprop) |
| 04 · 04 · Funciones de activación: por qué las redes profundas no aprendían | [`04-activacion`](04-activacion) |
| 05 · 05 · Softmax y entropía cruzada: el número que ChatGPT intenta bajar | [`05-entropia`](05-entropia) |
| 06 · 06 · Regresión logística: la neurona que da probabilidades | [`06-regresion-logistica`](06-regresion-logistica) |
| 07 · 07 · La campana de Gauss: media, varianza y por qué casi todo acaba en campana | [`07-campana`](07-campana) |
| 08 · Inicialización de pesos: por qué una red de 50 capas no aprende nada | [`08-inicializacion`](08-inicializacion) |
| 09 · Normalización y conexiones residuales: cómo aprende una red de 200 capas | [`09-normalizacion`](09-normalizacion) |
| 10 · Sobreajuste: cuando una red se aprende los datos de memoria | [`10-sobreajuste`](10-sobreajuste) |
| 11 · Tokenización: por qué ChatGPT no lee letras, sino trozos | [`11-tokenizacion`](11-tokenizacion) |
| 12 · Embeddings: cómo sabe una IA que «gato» se parece a «perro» | [`12-embeddings`](12-embeddings) |
| sh · La mejor forma de que una IA use herramientas es que escriba un programa | [`short-app03-1-code-mode`](short-app03-1-code-mode) |
| sh · Una demostración de 17 millones de líneas que nadie ha leído, y por qué se puede confiar en ella | [`short-news-2026-12-02-riemann-lean`](short-news-2026-12-02-riemann-lean) |
| sh · Si ya existen las APIs, ¿para qué hace falta MCP? | [`short-app02-1-mcp`](short-app02-1-mcp) |
| sh · Cómo usa herramientas una IA que solo sabe escribir texto | [`short-app01-1-react`](short-app01-1-react) |
| sh · El número que ChatGPT intenta bajar | [`short-05-1-entropia`](short-05-1-entropia) |

## Cómo ejecutarlo

Casi todo es Python sin librerías: basta con Python 3.10 o superior.

```bash
python 01-perceptron/perceptron.py
```

Algunos ficheros usan NumPy (`pip install numpy`).

## Licencia

[MIT](LICENSE): úsalo como quieras, citando la fuente.
