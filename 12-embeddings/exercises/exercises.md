# Los embeddings, con 380 analogías de verdad

Material del vídeo «12 · Embeddings». Necesita numpy y los vectores de GloVe, los mismos de
`../analogies.py`: si ya lo has ejecutado, están en tu ordenador; si no, se descargan una vez (66 MB).

## El caso: capitales y países

En el vídeo probamos dos analogías de capitales, y las dos fallaban: París − Francia + España daba
Buenos Aires, y Madrid − España + Italia, Milán. Dos casos son pocos para juzgar un método. Ahora
tomamos 20 países con su capital. Cada uno sirve para preguntar por los otros 19, así que salen
20 · 19 = 380 analogías. Su ficha:

- **x**: tres vectores de 50 números, por ejemplo los de *paris*, *france* y *spain*;
- **y**, lo que debería salir: *madrid*;
- **ŷ**: la palabra, de entre las 100.000 más frecuentes, cuyo vector apunta más hacia
  paris − france + spain;
- **lo que medimos**: en cuántas de las 380 la primera palabra es la capital correcta;
- **no se entrena** nada: los vectores ya están aprendidos.

```bash
python capitals_case.py
```

| cómo se responde | aciertos |
|---|---|
| capital − país + país, sin prohibir nada | 246 de 380 (65 %) |
| lo mismo, prohibiendo las tres palabras de la pregunta | 281 de 380 (74 %) |
| control: la palabra más cercana al país, sin analogía | 0 de 380 (0 %) |
| control: capital + país, sin restar nada | 128 de 380 (34 %) |

- **Las capitales aguantan mejor que rey y reina.** Sin prohibir nada, aciertan 246 de 380. En el test
  de Google que cita el vídeo, con analogías de muchos tipos, eso baja del 74 % al 21 %. Aquí la
  prohibición solo suma 281 − 246 = 35 aciertos. Los dos ejemplos del vídeo eran de los que fallan:
  por eso hay que medir muchos.
- **La resta hace su trabajo.** Lo más cercano a un país nunca es su capital: 0 de 380. Con sumar la
  capital conocida ya se acierta un tercio, 128, porque la suma lleva hacia «capitales». Al restar el
  país de partida se pasa a 281.
- **Cuando falla, muchas veces repite la pregunta.** De los 380 − 246 = 134 fallos sin prohibir nada,
  en 51 responde el país por el que preguntamos y en 13, la capital que le dimos. Es lo que pasaba con
  rey: el resultado se queda cerca de donde empezó. En los otros 70 sale otra palabra.

La lista de países es nuestra y son todos conocidos. Con países que salen poco en los textos, lo
normal es que baje: pruébalo cambiando `CAPITALS`.

## Ejercicios

1. **¿Los contrarios quedan lejos?** Calcula el coseno de seis parejas de contrarios (*hot* y *cold*,
   *good* y *bad*, *big* y *small*, *day* y *night*, *up* y *down*, *rich* y *poor*) y el de seis
   parejas parecidas (*hot* y *warm*, *good* y *excellent*…). Antes de mirar, piensa qué diría la frase
   de Firth: «conocerás una palabra por la compañía que tiene».
2. **El intruso.** Dado un grupo de cuatro palabras, haz la media de sus vectores y busca la que menos
   se le parece. Pruébalo con *cat, dog, horse, car*; con *madrid, paris, rome, italy*; y con *apple,
   orange, banana, lemon*, donde no hay intruso.
3. **Una palabra, dos significados.** *Mouse* es un ratón y también el del ordenador; *apple*, una
   manzana y una empresa; *bat*, un murciélago y un bate. ¿Qué significado gana en cada vector? Mira sus
   cinco vecinas más cercanas.

Las soluciones están en `solutions.py` (`python solutions.py`, menos de un minuto). No las mires antes
de intentarlo.

## Soluciones, en resumen

1. No, quedan cerca. La media de los contrarios es 0,783 y la de las parejas parecidas, 0,757. *Up* y
   *down* llegan a 0,952. Tiene sentido: se dice «hace frío» y «hace calor», y los contrarios comparten
   casi toda la compañía. El coseno mide en qué contextos sale una palabra, no si dos palabras
   significan lo mismo. Son solo seis parejas de cada, así que la diferencia entre las dos medias no
   dice nada; que las dos sean altas, sí.
2. Con los animales acierta: *car* se queda en 0,698 y los demás pasan de 0,87. Con las capitales falla:
   señala *paris* (0,847) en lugar de *italy* (0,868), que se parece mucho a *rome*. Y con las frutas
   señala *apple* (0,790), aunque no hay intruso: el método siempre responde algo. La pista de por qué
   *apple* está en el ejercicio 3.
3. *Apple* es sobre todo la empresa: 0,733 con *microsoft* y 0,592 con *fruit*, y entre sus vecinas
   están *iphone* e *ipad*. *Bat* es el bate: 0,721 con *ball* y 0,442 con *animal*. *Mouse* es el
   animal: 0,680 con *rat* y 0,524 con *computer*. Hay un solo vector por palabra, y en él manda el
   significado que más salía en los textos.

Datos: ver `data.md`.
