# La tokenización con datos reales

Material del vídeo «11 · Tokenización». Necesita tiktoken, como `gpt_tokens.py`
(`pip install tiktoken`; la primera vez descarga cada lista de tokens). El BPE desde cero es Python
puro y se importa de `../bpe.py` y `../lazarillo_bpe.py`.

## El caso: el Quijote en español y en inglés

En el vídeo, el impuesto del español salía de un solo párrafo, escrito dos veces: 57 tokens frente a
27 con la lista de GPT-2, 2,11 veces más. Un párrafo es poco. Ahora medimos los cuatro primeros
capítulos del Quijote (Cervantes, 1605) y los mismos cuatro capítulos en la traducción inglesa de
John Ormsby (1885): la misma historia, unas 9.000 palabras en cada idioma. Su ficha:

- **x**: el texto partido en tokens. Cada token es un número de una lista fija, y la lista cambia con
  el modelo: GPT-2 (`gpt2`, 50.257 tokens), GPT-4 (`cl100k_base`) y GPT-4o (`o200k_base`);
- **y**, lo que debería salir: el token siguiente. Aquí no entrenamos ninguna red: miramos solo cuántos
  tokens ocupa el texto, porque cada uno se paga, tarda y gasta contexto;
- **se aprende**, antes de la red, la propia lista: las fusiones de BPE. Para ver de qué depende,
  usamos también el BPE del vídeo, aprendido del Lazarillo (en español), con 100, 1000 y 3000
  fusiones;
- **lo que medimos**: tokens por palabra. Una palabra es una racha de letras: «knight-errant's» son
  tres palabras, «errant» y la «s» incluidas. Los tokens de GPT también cuentan comas y puntos, así
  que «por palabra» quiere decir «por cada palabra del texto, con su puntuación repartida».

```bash
python quijote_tokens_case.py
```

El español tiene 8.903 palabras (2.222 distintas) y el inglés 9.612 (2.091 distintas).

| lista | español | inglés | español / inglés |
|---|---|---|---|
| GPT-2 | 18.366 (2,06 por palabra) | 12.316 (1,28 por palabra) | 18.366 / 12.316 = 1,49 |
| GPT-4 (cl100k) | 14.770 (1,66) | 11.841 (1,23) | 1,25 |
| GPT-4o (o200k) | 12.946 (1,45) | 11.785 (1,23) | 1,10 |

Por ejemplo, 18.366 tokens entre 8.903 palabras son 2,06 tokens por palabra.

Y el BPE del vídeo, aprendido del Lazarillo, troceando el propio Lazarillo y las dos versiones del
Quijote (piezas por palabra, contando la marca de espacio de delante):

| fusiones | Lazarillo (su texto) | Quijote en español | Quijote en inglés | inglés / español |
|---|---|---|---|---|
| 0 (solo letras) | 5,13 | 5,38 | 5,19 | 0,97 |
| 100 | 2,62 | 2,82 | 3,62 | 1,28 |
| 1000 | 1,45 | 1,81 | 2,97 | 1,64 |
| 3000 | 1,11 | 1,57 | 2,82 | 1,80 |

- **Con un texto largo, el impuesto es menor que en el párrafo del vídeo.** Con GPT-2, el español
  ocupa 1,49 veces lo que el inglés, no 2,11. Con GPT-4o queda en 1,10: casi lo mismo que el inglés.
  Cuánto paga el español depende del texto (el párrafo del vídeo hablaba de inteligencia artificial,
  con palabras largas como «muchísimos»), y una sola frase no basta para medirlo.
- **El impuesto no es del idioma, sino de la lista.** Antes de fusionar nada, las dos versiones cuestan
  lo mismo: 5,38 y 5,19 piezas por palabra, porque las palabras inglesas no son más largas. Pero una
  lista aprendida en español deja el inglés con 2,82 piezas por palabra y el español con 1,57:
  2,82 / 1,57 = 1,80 veces más. Es el impuesto de GPT-2 al revés. Con 3000 fusiones, «caballero», que
  en el Lazarillo sale una sola vez, ya es una pieza, y «knight», que no sale ninguna, sigue siendo
  sus seis letras sueltas. Ni siquiera «the» llega a pieza: queda en «▁t · h · e».
- **Aun en el mismo idioma, el texto cuenta.** El Lazarillo, troceado con su propia lista, se queda en
  1,11 piezas por palabra; el Quijote, en castellano de la misma época, en 1,57. Con 3000 fusiones,
  la lista guarda enteras muchas palabras del Lazarillo, pero no las que no vio: «hidalgo», que no
  sale en los dos tratados, se parte en «▁hi · d · al · go». Por eso las listas de verdad se aprenden
  de muchísimo texto variado.

## Ejercicios

1. **¿Son las tildes?** En UTF-8, una vocal con tilde ocupa dos bytes, y GPT-2 trocea bytes. Quita
   todas las tildes y diéresis del español (`unicodedata.normalize("NFD", …)` y fuera los caracteres de
   categoría `Mn`; la ñ pasa a n) y cuenta otra vez los tokens con las tres listas. ¿Qué parte de los
   tokens de más del español se debe a las tildes?
2. **Números y fechas.** Trocea « 1605», « 1234567», « 12345678», « 1.234.567», « 3,14159» y « 16 de
   enero de 1605» con las tres listas (fíjate en el espacio de delante). ¿Por dónde corta cada una los
   años? ¿Qué cambió entre GPT-2 y GPT-4?
3. **El espejo.** Aprende 1000 fusiones de BPE con los capítulos I y II en español, y otras 1000 con
   los mismos capítulos en inglés. Mide las piezas por palabra en los capítulos III y IV, en los dos
   idiomas. ¿Se da la vuelta el impuesto?

Las soluciones están en `solutions.py` (`python solutions.py`, menos de un minuto). No las mires antes
de intentarlo.

## Soluciones, en resumen

1. Pierden la tilde 1040 de los 49.465 caracteres (y el texto pasa de 50.705 a 49.665 bytes). Con
   GPT-2, el español baja de 18.366 a 17.570 tokens: 796 de los 18.366 − 12.316 = 6050 tokens de más,
   un 13 %. La ratio con el inglés pasa de 1,49 a 1,43. Con GPT-4, 164 de 2929 (un 6 %), y con GPT-4o
   sube 37 tokens: el texto sin tildes es un español que casi no se escribe, y la lista nueva ya
   tiene muchas palabras con su tilde. En GPT-2, « corazón» son « cor», «az» y «ón», y « corazon»,
   « cor» y «azon». Las tildes son una parte pequeña del impuesto: lo grande es que las palabras
   españolas salen menos en el texto del que se aprendió la lista.
2. GPT-2 corta « 1605» en « 16» y «05», y « 1234567» en « 123», «45» y «67»: los trozos dependen de qué
   números vio más. GPT-4 y GPT-4o separan siempre el espacio y cortan las cifras en grupos de tres
   desde la izquierda: « 1605» queda en « », «160» y «5», y « 1234567» en « », «123», «456» y «7». Es
   más regular, pero el año se parte por un sitio que no es el de las centenas. « 1.234.567» son 6
   tokens en las tres; « 16 de enero de 1605», 7 en GPT-2, 9 en GPT-4 y 8 en GPT-4o, que ya tiene
   « enero» entero.
3. Sí. Aprendida del español (4118 palabras), la lista deja 1,70 piezas por palabra en los capítulos
   III y IV en español y 2,87 en inglés. Aprendida del inglés (4432 palabras), 2,68 en español y 1,58
   en inglés. Con el mismo texto y el mismo número de fusiones, paga más el idioma que la lista no vio.

Datos: ver `data.md`.
