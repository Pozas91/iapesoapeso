# La inicialización con datos reales

Material del vídeo «08 · Inicialización de pesos». Necesita numpy, como `init.py`
(`pip install numpy`).

## El caso: las flores Iris con una red de 20 capas

En el vídeo, las entradas de XOR solo valían 0 o 1. Ahora le ponemos una red profunda a `iris.csv`
(150 flores de tres especies, 50 de cada una). Su ficha:

- **x**: las cuatro medidas de la flor (largo y ancho del sépalo y del pétalo, en cm);
- **y**: su especie;
- **ŷ**: tres probabilidades, una por especie, que salen de una softmax;
- **error**: la entropía cruzada, menos el logaritmo de la probabilidad que la red da a la especie
  correcta (vídeo 05);
- **se aprenden** 20.323 pesos y sesgos: 20 capas ocultas de 32 neuronas con ReLU.

Las medidas entran de dos formas: en centímetros, tal cual, o estandarizadas (menos su media y entre
su desviación típica, como la normalización del vídeo de la campana). La media de los cuadrados de la
entrada vale 15,90 en centímetros y 1 estandarizada. Para cada inicialización miramos, en la mediana
de 10 redes recién nacidas, el tamaño típico de lo que entra en las capas 1, 10 y 20 y en la salida, y
la pérdida antes de entrenar. Sin saber nada, dando un tercio a cada especie, la pérdida es
ln 3 = 1,0986. Después entrenamos 5 redes 2000 épocas (descenso de gradiente, η = 0,05) y contamos los
fallos.

```bash
python iris_deep_case.py
```

| | capa 1 | capa 10 | capa 20 | salida | pérdida al nacer | fallos de 150, en 5 redes |
|---|---|---|---|---|---|---|
| **en cm** | | | | | | |
| desviación 1 | 7,94 | 1,8·10⁶ | 1,4·10¹² | 5,0·10¹² | 3,1·10¹² | explota en las 5 |
| desviación 0,01 | 0,079 | 1,8·10⁻¹⁴ | 1,4·10⁻²⁸ | 5,0·10⁻³⁰ | 1,099 | 100 en las 5 |
| Glorot | 1,87 | 0,071 | 0,0017 | 0,0014 | 1,099 | 2, 91, 11, 2, 3 |
| He | 5,61 | 4,84 | 3,68 | 3,24 | 2,255 | 27, 2 y explota en 3 |
| **estandarizada** | | | | | | |
| desviación 1 | 1,96 | 6,5·10⁵ | 4,6·10¹¹ | 1,6·10¹² | 7,9·10¹¹ | explota en las 5 |
| desviación 0,01 | 0,020 | 6,5·10⁻¹⁵ | 4,6·10⁻²⁹ | 1,6·10⁻³⁰ | 1,099 | 100 en las 5 |
| Glorot | 0,46 | 0,026 | 0,00054 | 0,00046 | 1,099 | 0, 1, 0, 0, 0 |
| He | 1,39 | 1,75 | 1,18 | 1,05 | 1,281 | 0 en las 5 |

- **Con desviación 1, la señal explota igual que en el vídeo**, y la red empieza tan segura de
  equivocarse que su pérdida vale billones. Al entrenar, los números se desbordan.
- **Con desviación 0,01, la señal se apaga** y la salida es prácticamente cero: la softmax da un
  tercio a cada especie y la pérdida es justo ln 3. La red no aprende nada y acaba diciendo siempre la
  misma especie: acierta 50 de 150 y falla 100.
- **Glorot se encoge, pero en 20 capas aún aprende.** Con ReLU pierde la mitad de la media de los
  cuadrados en cada capa, y la señal se encoge unas mil veces de la capa 1 a la 20. En las 50 capas
  del vídeo llegaba a la última en tres milmillonésimas.
- **He conserva el tamaño de lo que entra, sea el que sea.** Estandarizada, la señal se queda cerca
  de 1 en las 20 capas, y las 5 redes aprenden sin un fallo. En centímetros, la entrada mide unos 4
  (la raíz de 15,90) y la señal sigue midiendo unos 4: He no la corrige, la mantiene. Con ese tamaño,
  el paso η = 0,05, que estandarizada va bien, hace explotar 3 de las 5 redes (ejercicio 2).

Lo que el vídeo no podía enseñar con ceros y unos: la regla de He cuida de que cada capa no agrande ni
encoja la señal, pero el tamaño de partida lo pone la entrada. Por eso, en la práctica, se estandarizan
los datos y se elige bien la inicialización: una cosa sin la otra no basta.

## Ejercicios

1. **La primera capa, a mano.** Con la regla de He, cada peso de la primera capa sale de una campana
   de varianza 2 entre 4 (cuatro entradas). Para la primera flor (5,1, 3,5, 1,4 y 0,2 cm), calcula la
   media de los cuadrados de su entrada, la de lo que entra en una neurona de la primera capa y su
   tamaño típico. Repite con la flor estandarizada.
2. **Un paso más corto.** Con la entrada en centímetros y la regla de He, entrena con η = 0,05, 0,02,
   0,01 y 0,005. ¿Con cuáles deja de explotar? Compara cuánto cambia, como mucho, un peso de la
   primera capa en la primera época, en centímetros y estandarizada.
3. **La suerte del sorteo.** La regla de He acierta en promedio, pero cada red tiene su sorteo. Mide
   el tamaño típico de lo que entra en la capa 20 en 100 redes recién nacidas (entrada estandarizada),
   con capas de 8, 32 y 128 neuronas. ¿Qué ancho se aleja más de 1?

Las soluciones están en `solutions.py` (`python solutions.py`, tarda un minuto y medio). No las mires
antes de intentarlo. El caso entero (`iris_deep_case.py`) tarda unos tres minutos.

## Soluciones, en resumen

1. En centímetros, (5,1² + 3,5² + 1,4² + 0,2²) / 4 = (26,01 + 12,25 + 1,96 + 0,04) / 4 = 10,065. Lo
   que entra en la neurona tiene media de los cuadrados 4 · 2/4 · 10,065 = 20,13, y tamaño típico
   √20,13 = 4,49. Estandarizada, la flor queda en −0,901, 1,019, −1,340 y −1,315: media de los
   cuadrados 1,344, y en la neurona 2 · 1,344 = 2,688, tamaño típico 1,64. Es la misma regla con la
   misma red: solo cambia lo que entra.
2. Con η = 0,05: 27 y 2 fallos, y 3 redes explotan. Con η = 0,02: 3, 1, 1, 2 y 2 fallos. Con 0,01:
   3, 1, 11, 4 y 3. Con 0,005: 1, 2, 1, 2 y 26. Ya no explota ninguna, pero ninguna llega a los cero
   fallos de la entrada estandarizada. El gradiente de un peso de la primera capa se multiplica por
   su entrada, así que entradas cuatro veces mayores dan pasos mayores: en la primera época, el peso
   que más cambia lo hace entre 0,009 y 0,103 en centímetros, y entre 0,001 y 0,018 estandarizada.
   Bajar η evita la explosión, pero frena a todas las capas por igual.
3. Con 8 neuronas, la mediana es 0,04, y el 80 % central de las redes va de 0,00 a 0,65: 3 de las
   100 nacen con la señal muerta en la capa 20. Con 32, la mediana es 0,75 (de 0,27 a 2,33). Con 128,
   1,17 (de 0,74 a 2,19). La regla iguala la media de los cuadrados en promedio, pero con pocas
   neuronas cada capa sortea pocos pesos, el resultado se aleja del promedio, y en 20 capas esas
   desviaciones se multiplican. Es lo que el vídeo vio con 64 neuronas: la señal llegaba a la capa 50
   en 0,40 y no en 1.

Datos: ver `data.md`.
