# El sobreajuste con datos reales

Material del vídeo «10 · Sobreajuste». Necesita numpy, como `overfitting.py` (`pip install numpy`).

## El caso: el géiser Old Faithful, con 20 erupciones

En el vídeo, los puntos salían de una curva que conocíamos, la onda sin(πx), con un ruido de tamaño
conocido: ninguna curva podía bajar de 0,3² = 0,09. Con datos reales no sabemos ni la curva ni cuánto
ruido hay. Volvemos a `faithful.csv` (272 erupciones del géiser Old Faithful) y hacemos lo mismo que
en el vídeo. Su ficha:

- **x**: la espera hasta la erupción, de 43 a 96 minutos, pasada al intervalo de −1 a 1 como la x del
  vídeo: x = (espera − 69,5) / 26,5 (por ejemplo, 79 minutos dan (79 − 69,5) / 26,5 = 0,358);
- **y**: cuánto dura la erupción, en minutos (de 1,6 a 5,1);
- **ŷ**: la duración que da el polinomio, una neurona cuyas entradas son 1, x, x², …;
- **error**: el cuadrático medio, la media de (ŷ − y)², en minutos al cuadrado;
- **se aprenden** los pesos del polinomio: 2 con grado 1, 16 con grado 15.

Sorteamos 20 erupciones para aprender, 10 para validar, y las otras 242 hacen de erupciones nuevas.

```bash
python faithful_overfit_case.py
```

| | sus 20 puntos | validación (10) | nuevas (242) |
|---|---|---|---|
| grado 1 | 0,200 | 0,564 | 0,265 |
| grado 3 | 0,147 | 0,458 | 0,202 |
| grado 9 | 0,060 | 4,78 | 7,19 |
| grado 15 | 0,050 | 1,9·10⁹ | 5,9·10⁹ |

- **El grado 15 no falla «cuatro mil veces más», sino miles de millones.** Las esperas del géiser van
  en dos grupos (erupciones cortas tras unos 55 minutos, largas tras unos 80), y las 20 del sorteo
  dejan huecos: 43, 54, 55, 55, 56, 56, 60, 73, … No hay ninguna entre 43 y 54. En ese hueco, el
  grado 15 dice que tras 45 minutos de espera la erupción dura 421.874 minutos, casi 300 días; el
  grado 3 dice 1,9 minutos. Y 41 de las 242 erupciones nuevas tienen una espera entre 44 y 53
  minutos. En el vídeo, la x se sorteaba repartida por todo el intervalo; los datos reales se
  amontonan donde quieren.
- **Elegir con 10 puntos de validación no es fiable.** La validación elige el grado 5 (0,223 en las
  nuevas). La validación cruzada (5 rondas con las 30 erupciones juntas) elige el 3, y, entrenado
  después con las 30, da 0,182: mejor que el mejor grado aprendiendo solo de las 20 (el 3, con 0,202).
- **L2 arregla el grado 15.** Con el castigo λ · Σ w² y λ elegido por validación cruzada (0,001), el
  grado 15 entrenado con las 30 da 0,176 en las nuevas, en lugar de miles de millones.

Lo que el vídeo no podía hacer: repetir el sorteo. Con 200 sorteos distintos de 20 + 10 erupciones:

| cómo se elige | grados elegidos | error en las nuevas (mediana) | el peor | sorteos por encima de 0,5 |
|---|---|---|---|---|
| un grupo de validación | del 1 al 15 | 0,263 | 1,0·10⁶ | 41 |
| validación cruzada | del 1 al 10, el 3 en 66 | 0,243 | 52,2 | 37 |
| siempre grado 1 | — | 0,257 | 0,404 | 0 |
| siempre grado 15 | — | 4,7·10⁹ | 6,2·10¹⁷ | 200 |
| grado 15 + L2 (λ por validación cruzada) | — | 0,227 | 2,37 | 24 |

Con tan pocos datos, elegir también es aprender del ruido: el grupo de validación cambia de un sorteo
a otro, y con él el grado elegido. La validación cruzada lo reduce, pero no lo quita. La recta es la
que nunca sale mal (en ningún sorteo pasa de 0,404), aunque tampoco sale nunca muy bien. Y el grado 15
con L2 tiene la mejor mediana de todas: aquí, mejor una curva flexible con castigo que elegir el grado.

## Ejercicios

1. **¿Por qué pasar la espera a x?** Calcula 96¹⁵ y 1¹⁵. Ajusta el grado 15 con la espera en minutos,
   sin pasarla a x, y mira el rango de la matriz de potencias (`np.linalg.matrix_rank`): cuántas
   columnas distingue de verdad el ordenador. ¿Qué error da en sus 20 puntos y en las nuevas?
2. **Esperas repetidas.** El grado 15 tiene 16 pesos para 20 puntos, pero en sus puntos no llega a
   error 0, sino a 0,050. Busca las esperas que se repiten entre las 20 y calcula a mano cuánto queda
   si la curva pasa por la media de cada una. ¿Cuánto queda con las 272 erupciones? ¿Qué te dice eso
   del ruido, que en el vídeo era 0,09?
3. **Más erupciones.** Ordena las 272 al azar, guarda las 72 últimas como nuevas y aprende de las 20,
   50, 100 y 200 primeras. Compara el grado 1, el 3, el 15 y el 15 con L2: ¿a partir de cuántas
   erupciones deja de dispararse el grado 15? ¿Y la recta, mejora?

Las soluciones están en `solutions.py` (`python solutions.py`, unos segundos). No las mires antes de
intentarlo.

## Soluciones, en resumen

1. 96¹⁵ ≈ 5,4·10²⁹ y 43¹⁵ ≈ 3,2·10²⁴, mientras que 1, 43 o 96 elevados a 1 son números pequeños. En
   una misma cuenta, el ordenador guarda unas 16 cifras significativas: frente a 5,4·10²⁹, todo lo
   que viene de las potencias bajas se pierde en el redondeo. La matriz de potencias del grado 15 en
   minutos tiene rango 5 de 16: el ordenador solo distingue 5 columnas, y el resultado es, en la
   práctica, un polinomio más pequeño y mal ajustado. Da 0,252 en sus puntos, peor que la recta
   (0,200), y 0,44 en las nuevas. No se aprende el ruido, pero tampoco la señal. Pasada a x, entre
   −1 y 1, cualquier potencia queda entre −1 y 1, y el grado 15 sí usa sus 16 pesos (por eso se
   aprende el ruido).
2. Entre las 20 hay 15 esperas distintas. Se repiten cuatro: 55 minutos (2,883 y 2,000; media 2,442;
   (2,883 − 2,442)² + (2,000 − 2,442)² = 0,3898), 56 (2,000 y 2,800: 0,3200), 77 (4,467 y 3,966:
   0,1255) y 81 (3,683, 4,233 y 4,117; media 4,011: 0,1681). La suma es 1,0034 y, entre 20,
   0,0502: exactamente lo que da el grado 15. Con 15 esperas distintas y 16 pesos, la curva pasa por
   la media de cada espera, pero ninguna curva puede dar dos duraciones para la misma espera. Con las
   272 hay 51 esperas distintas, y pasar por la media de cada una deja 0,108. Ese es el suelo del
   ruido que el vídeo conocía de antemano: con datos reales solo se ve cuando una misma x se repite,
   y aun así es una estimación (cada espera se redondea a minutos enteros).
3. Aprendiendo de 20, el grado 15 da 5,0·10⁹ en las nuevas; de 50, 0,183; de 100, 0,168; de 200,
   0,150. Con 20, el hueco más grande entre dos esperas era de 13 minutos (de 60 a 73); con 50 ya no
   pasa de 4, y el grado 15 deja de dispararse. Con 200 es el mejor de los cuatro. La recta apenas cambia (de 0,243 a 0,224): su problema no es el
   ruido, sino que es demasiado rígida, y eso no lo arreglan más datos. El grado 15 con L2 da 0,205,
   0,142, 0,148 y 0,152: con pocos datos, el castigo es lo que más ayuda; con muchos, casi no hace
   falta.

Datos: ver `data.md`.
