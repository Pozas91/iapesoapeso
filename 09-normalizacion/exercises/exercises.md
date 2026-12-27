# La normalización y las conexiones residuales con datos reales

Material del vídeo «09 · Normalización y conexiones residuales». Necesita numpy, como `norm.py`
(`pip install numpy`).

## El caso: las flores Iris con una red de 50 capas

En el vídeo, la red de XOR solo veía cuatro ejemplos con entradas 0 o 1. Ahora le ponemos 50 capas
a `iris.csv` (150 flores de tres especies, 50 de cada una). Su ficha:

- **x**: las cuatro medidas de la flor (largo y ancho del sépalo y del pétalo, en cm);
- **y**: su especie;
- **ŷ**: tres probabilidades, una por especie, que salen de una softmax;
- **error**: la entropía cruzada, menos el logaritmo de la probabilidad que la red da a la especie
  correcta (vídeo 05);
- **se aprenden** 52.003 pesos y sesgos: 50 capas ocultas de 32 neuronas con ReLU, sorteadas con la
  regla de He (vídeo 08).

Como en el vídeo, encendemos las piezas por separado: nada; solo la normalización de capa (antes de
cada capa y una última antes de la salida); solo la conexión residual (cada capa suma su resultado a
lo que le llega); y las dos juntas. Las medidas entran en centímetros, tal cual, o estandarizadas
(menos su media y entre su desviación típica, como en los ejercicios del vídeo 08). Para cada caso
miramos, en la mediana de 5 redes recién nacidas, el tamaño del gradiente que llega a la primera capa
y el tamaño típico de la última capa oculta (antes de la normalización final). Después entrenamos 5
redes 1000 épocas con las 150 flores (descenso de gradiente, η = 0,05) y contamos los fallos.

```bash
python iris_norm_case.py
```

| | gradiente de la primera capa | tamaño de la última capa | fallos de 150, en 5 redes |
|---|---|---|---|
| **en cm** | | | |
| nada | 1,41 | 0,914 | 100, 73, 100 y explota en 2 |
| solo normalización | 7,6·10³ | 1,03 | 129, 100, 100, 102, 99 |
| solo residual | 3,3·10¹¹ | 4,9·10¹¹ | explota en las 5 |
| normalización + residual | 1,93 | 30,1 | 2, 3, 2, 3, 2 |
| **estandarizada** | | | |
| nada | 0,097 | 0,309 | 65, 50, 100, 16 y explota en 1 |
| solo normalización | 1,0·10⁴ | 1,05 | 94, 122, 147, 128, 62 |
| solo residual | 4,2·10¹⁰ | 1,7·10¹¹ | explota en las 5 |
| normalización + residual | 1,26 | 28,2 | 0 en las 5 |

- **Sin nada, 50 capas aprenden peor que 20.** En los ejercicios del vídeo 08, la misma red con 20
  capas, entrada estandarizada y la regla de He no fallaba ninguna flor. Con 50 capas, la mejor de las
  5 falla 16 y otra falla 100: es la degradación del vídeo, ahora con datos reales.
- **Cada pieza sola falla igual que en XOR.** La normalización deja la última capa en tamaño 1, pero
  el gradiente de la primera capa nace en miles y ninguna red aprende bien: la mejor falla 62 de 150,
  y varias fallan más de 100, peor que decir siempre la misma especie. La conexión residual sola hace
  crecer la señal hasta cientos de miles de millones, y explotan todas las redes.
- **Juntas, las 50 capas aprenden**: con la entrada estandarizada, las 5 redes sin un fallo.
- **Y aguantan las unidades de la entrada.** En los ejercicios del vídeo 08, con 20 capas y la entrada
  en centímetros, 3 de las 5 redes explotaban con este mismo η = 0,05. Ahora, con 50 capas, ninguna
  explota: a partir de la segunda, cada capa normaliza lo que le llega, sea cual sea su escala. Pero
  la primera capa no se normaliza (solo pasa de 4 medidas a 32 neuronas), y ahí las unidades siguen
  contando: en centímetros quedan 2 o 3 fallos, estandarizada ninguno.

Lo que el vídeo no podía enseñar con cuatro ejemplos de ceros y unos: la normalización de capa protege
de la escala de lo que viene de dentro de la red, no de la de los datos. Por eso, aunque la red
normalice cada capa, los datos se siguen estandarizando al entrar.

## Ejercicios

1. **Normalizar también la entrada.** ¿Y si normalizamos también las cuatro medidas antes de la
   primera capa? Normaliza a mano la primera flor (5,1, 3,5, 1,4 y 0,2 cm) como hace la normalización
   de capa, y después una flor el doble de grande (10,2, 7,0, 2,8 y 0,4 cm). Entrena la red con
   normalización y residual normalizando también la entrada. ¿Qué pierde la red?
2. **Flores que la red no ha visto.** Aparta 50 flores al azar y entrena solo con las otras 100
   (estandarizadas con la media y la desviación de esas 100). Compara una red de 2 capas con la de 50,
   las dos con normalización y residual: ¿cuántas fallan de las 100 que vieron y de las 50 nuevas?
3. **RMSNorm, la de Llama.** Llama no resta la media: divide solo entre el tamaño típico, la raíz de
   la media de los cuadrados. Aplícala a mano a los minutos del autobús B (13, 19, 21, 22 y 25) y
   compárala con la normalización de capa. Después cámbiala en la red de 50 capas: ¿aprende igual?

Las soluciones están en `solutions.py` (`python solutions.py`, tarda unos cuatro minutos). No las
mires antes de intentarlo. El caso entero (`iris_norm_case.py`) tarda también unos cuatro minutos.

## Soluciones, en resumen

1. La media es (5,1 + 3,5 + 1,4 + 0,2) / 4 = 2,55, y la varianza,
   (2,55² + 0,95² + (−1,15)² + (−2,35)²) / 4 = 3,5625, desviación 1,8875. La flor normalizada queda en
   1,3510, 0,5033, −0,6093 y −1,2451. La flor el doble de grande da exactamente lo mismo: como con el
   autobús multiplicado por diez en el vídeo, la media y la desviación también se duplican, y se
   cancelan. Para
   la red, las dos flores son la misma: se pierde el tamaño, y en Iris el tamaño dice mucho de la
   especie. Además, se mezclan en una media cuatro medidas distintas, como sumar largos de sépalo con
   anchos de pétalo. Normalizando también la entrada, en centímetros fallan 2, 2, 3, 6 y 4, y
   estandarizada 9, 2, 6, 2 y 2, frente a los 0 en las 5 sin normalizarla. Por eso la red del vídeo no
   normaliza las medidas en bruto: la primera capa las combina antes en 32 neuronas, y lo que se
   normaliza son esas combinaciones.
2. En las 50 apartadas hay 15, 19 y 16 flores de cada especie. La red de 2 capas (1.315 pesos y
   sesgos) no falla ninguna de las 100 que vio, y falla 2 de las 50 nuevas, en las 5 redes. La de 50
   capas (52.003 pesos y sesgos) tampoco falla ninguna de las 100 que vio, pero falla 5, 5, 9, 6 y 4 de
   las nuevas. Las dos piezas del vídeo hacen que una red enorme pueda aprender; no que lo que aprende
   valga para flores nuevas. Con 52.003 números para 100 flores, puede aprendérselas de memoria: es el
   sobreajuste, el tema del próximo vídeo.
3. La media de los cuadrados es (169 + 361 + 441 + 484 + 625) / 5 = 416, y el tamaño típico,
   √416 = 20,3961. Dividiendo, quedan 0,6374, 0,9316, 1,0296, 1,0786 y 1,2257: tamaño típico 1, pero
   no media cero (todos siguen siendo positivos y en el mismo orden). La normalización de capa daba
   −1,75, −0,25, 0,25, 0,5 y 1,25. En la red de 50 capas con residual, en centímetros fallan 2, 2, 3, 2
   y 3, y estandarizada 0, 0, 2, 0 y 1: casi lo mismo que la normalización de capa, con una cuenta
   menos por capa. Es la apuesta de Llama: lo que importa es devolver cada capa a su escala; en
   esta red, restar la media apenas cambia el resultado.

Datos: ver `data.md`.
Fuente: «Iris», repositorio UCI de aprendizaje automático (https://archive.ics.uci.edu/dataset/53/iris),
versión corregida bezdekIris.data, que coincide con el artículo original: R. A. Fisher, «The use of
multiple measurements in taxonomic problems», Annals of Eugenics 7 (1936). Licencia CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Cambios: cabecera y nombres de especie en español.
Es el mismo `iris.csv` que en los ejercicios de los vídeos del perceptrón, de la retropropagación y de
la inicialización.
