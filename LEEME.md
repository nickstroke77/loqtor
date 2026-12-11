# Loqtor (loqtor.npx.ar)

Texto a voz con **Qwen3-TTS** (Alibaba, Apache 2.0) corriendo **nativo en la Mac mini** con
[mlx-audio](https://github.com/Blaizzy/mlx-audio), para usar el chip M4. Solo por Tailscale.

```
iPhone / navegador en la tailnet
  → https://loqtor.npx.ar (antes tts.npx.ar, que redirige acá) (Caddy, ver ~/Services/caddy/LEEME.md)
  → 127.0.0.1:18086 (uvicorn, LaunchAgent ar.npx.tts)
  → mlx-audio + modelo Qwen3-TTS
```

## Tres tipos de voz

| En la web | Modelo | Qué hace |
|---|---|---|
| Descripta | `Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit` | Inventa una voz a partir de una descripción en texto |
| De fábrica | `…1.7B-CustomVoice-8bit` (o `-4bit`, más rápido) | 9 voces fijas (ryan, aiden, vivian…) + instrucción de tono |
| Guardadas | `…1.7B-Base-8bit` (o `-4bit`, más rápido) | Voces fijas: copia una voz de un audio de 5 a 15 s + su transcripción |

- Todo en español (`lang_code="spanish"`). Las voces de fábrica son chinas/inglesas: hablan
  español con algo de acento. La "Descripta" con acento rioplatense suena mejor.
- Se usan las versiones comprimidas de 8 bits: en el M4 generan 1 s de audio en unos 0,85 s
  (la original, bf16, tardaba 1,3 s y la lectura se cortaba entre frases). Las de 4 bits, 0,65 s.
  La primera
  vez después de un rato carga el modelo (~10 s).
- Hay un solo modelo de voz en memoria (≈4 GB), más el de lenguaje del tono automático. Si no se usa por 15 min, se descarga solo.
- Los modelos están en `~/.cache/huggingface/hub/` (fuera del backup: se vuelven a bajar).
  El LaunchAgent corre con `HF_HUB_OFFLINE=1`; para bajar uno nuevo:
  `venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('mlx-community/…')"`.

La voz "Descripta" cambia un poco en cada generación. Para dejarla fija: generar una frase
corta, y si gusta, **Guardar esta voz**. Ese audio queda como referencia en "Guardadas" (se
clona con el modelo Base) y suena igual en todos los textos.

**Puntuación:** con las voces fijas (De fábrica y Guardadas) el texto se corta en frases
(después de `. ? ! …` y en cada salto de línea), se genera cada una y se pegan con pausas
medidas: 0,45 s después de punto, 0,55 s después de `…`, 0,7 s entre párrafos. Las comas
las maneja el modelo. La "Descripta" se genera de un solo pase, porque si se corta, la voz
cambia entre frases. Las tildes las lee el modelo tal cual: la pronunciación depende de la voz.

**Tono automático** (casilla en la web, prendida por defecto): antes de generar, un modelo de
lenguaje local (`mlx-community/Qwen3-4B-Instruct-2507-4bit`, con `mlx-lm`, ~2,3 GB) lee el
texto como un director de doblaje y escribe una indicación de tono para cada frase (y una
general). Con "De fábrica" cada frase va con su indicación; con "Descripta" se usa la general,
en un solo pase. Con "Guardadas" no se puede: el modelo Base, que clona, no acepta
instrucciones; el tono sale de cómo suena el audio de referencia. Suma unos 5 s por pedido.

**Misma lectura cada vez:** el modelo elige al azar al generar. Para que el mismo texto salga
siempre igual, cada pedido usa una semilla fija (`semilla`, 0 por defecto). "+ Probar otra versión" en la
web suma una versión con la semilla siguiente, sin perder las anteriores; "Leer en voz alta" vuelve a empezar de la versión 1. Lo que gusta se guarda con "Guardar audio".

**Velocidad:** de 0,8× a 1,3×, con `atempo` de ffmpeg (cambia la velocidad sin cambiar el tono).

**Pronunciación:** `data/diccionario.json` (lista de `{de, a}`). Antes de generar, reemplaza cada
palabra entera (sin importar mayúsculas) por cómo se tiene que decir.
Cada fila tiene ▶ para escuchar cómo queda antes de guardar (`/api/tts` con `sin_diccionario: true`).

**Pantalla:** cuatro secciones: **Leer** (texto escrito, un PDF o un link), **Biblioteca**, **Voces**
(elegir la voz, tonos, clonar, exportar/importar, pronunciación) y **Mis audios**. En la compu el menú
va al costado y el texto se lee en una hoja a la derecha; en el celular el menú va abajo, como en una
app. El reproductor (anterior, pausa, siguiente y avance) queda fijo abajo en todas las secciones.
Modo claro y oscuro según el sistema. El texto que se lee usa una letra de libro (Iowan/Charter).

**Lector (textos largos, PDF, páginas web):** la web pide a `/api/dividir` las frases del texto y
las muestra; la frase que suena queda resaltada y la pantalla la sigue. Tocar una frase salta ahí;
hay pausa, anterior y siguiente (también desde la pantalla bloqueada del iPhone). La Mac no genera
todo el texto: la web le pide `/api/trabajos` con tandas de frases (`frases`, `desde`) hasta unas
10 por delante de la que suena; al saltar, cancela la tanda vieja (`DELETE /api/trabajos/{id}`).
Cuando están todas, `/api/unir` arma el audio entero para guardarlo o bajarlo. Las partes quedan en
`tmp/trabajos/` y se borran a las 6 horas. Con frases ya cortadas, "Descripta" genera frase por
frase (puede cambiar un poco la voz entre frases).

**Biblioteca:** cada PDF o link que se trae queda guardado en `data/libros/<id>.json` (título,
origen, texto, cantidad de frases y `pos`, la frase donde quedó). Un texto escrito se guarda con
«Guardar en Biblioteca». Mientras lee, la web guarda la posición en la Mac (`PUT /api/libros/{id}/pos`),
así se sigue desde cualquier dispositivo. Si se edita el texto cargado, deja de estar asociado
(no pisa el guardado). Con textos de más de 80 frases o empezados a mitad no se arma el audio entero.

**Descargar lectura completa:** en Leer, «Descargar lectura completa» le pide a la Mac el texto entero (un
libro, por ejemplo) en un MP3. Lo hace en segundo plano (se puede cerrar la página) y la web muestra la
barra de avance y el tiempo que falta; queda en «Mis audios». Va de a
tandas de 8 frases, cada una en su MP3 en `data/exportes/<id>/`, y al final las une sin volver a
codificar (64 kbps, mono). Entre tandas suelta el modelo, así se puede seguir usando el lector, aunque
más lento. Si la Mac se reinicia, sigue desde la última tanda. Hace las descargas de a una.

**PDF y link:** `/api/extraer` saca el texto con pypdf (un PDF escaneado no tiene texto) o con
trafilatura (solo el artículo de la página, sin menús; no anda con páginas que piden login).

**Grabar desde la web:** "Clonar una voz" tiene "Grabar ahora" (micrófono del navegador; Safari
graba mp4 y Chrome webm, y ffmpeg convierte cualquiera). Trae de ejemplo un texto para leer.

**App en el iPhone:** tiene manifest e íconos (`app/iconos/`), así que con Compartir → "Agregar a
inicio" se abre a pantalla completa como una app.

**Exportar e importar voces:** en "Guardadas", "Exportar" baja la voz como `<Nombre>.voz` (un zip con
`ref.wav`, `ref.txt` y `nombre.txt`); "Importar" la vuelve a cargar (si el nombre ya existe, le
agrega "(2)"). Con el mismo .voz la voz suena idéntica.

**Volumen parejo (automático):** cada grabación de una voz (la base y cada tono) se empareja al
guardarla (`EMPAREJAR`: mismo volumen y sin el retumbe grave de hablar pegado al micrófono), y cada frase
generada se lleva al mismo volumen (`igualar`), así no salta al cambiar de tono. Las grabaciones que ya
estaban se emparejaron el 2026-12-11; la original quedó al lado como `ref.orig.wav`.

**Expresión:** en «Leer», al lado de la calidad: cuánto azar usa el modelo al generar (`EXPRESION` en
`main.py`). Cinco niveles: Muy estable (0,4), Estable (0,5), Normal (0,65, la predeterminada), Expresiva (0,8) y
Muy expresiva (0,95, como la de fábrica). Cuanto más expresiva, suena más viva, pero en lecturas largas a veces se le escapa otra tonada.

**Calidad:** se elige en «Leer», al lado de la velocidad, y vale para los tres tipos de voz: Máxima (1.7B original, bf16: la mejor, pero
genera más lento de lo que se habla y puede pausar entre frases), Normal (1.7B de 8 bits, fluida) o
Rápida (1.7B de 4 bits). En la API es `rapido`: `"max"`, `false` o `true`. La elección se recuerda en
cada dispositivo. Los modelos 0.6B
se dejaron: a veces devolvían audio vacío. Muestras para comparar: `muestras/calidad-*.m4a`.

**Voz guardada con varios tonos:** en "Guardadas" → "Tonos de esta voz" se graba la misma voz
diciendo un texto fijo con cada emoción (alegre, triste, enojado, sorprendido, suave). Quedan en
`data/voces/<voz>/tonos/<emoción>/ref.wav|ref.txt`. Con "Tono automático", el modelo de lenguaje
clasifica cada frase (`clasificar()`, prompt `CLASIFICADOR`) entre "neutral" y los tonos grabados, y
cada frase se genera con la grabación de su tono (neutral = la grabación normal). La web muestra
qué tono usó cada frase (`GET /api/ultimos-tonos`). Los tonos entran en el `.voz` exportado.

**Logo:** una Q que también es un globo de diálogo, con ondas de sonido adentro. `logo/loqtor.png`
(1024 px) y los íconos de `app/iconos/` salen de `logo/generar.py` (necesita Pillow).

## Datos

- `data/config.json`: voz inicial, la que aparece la primera vez en un dispositivo (después cada
  dispositivo recuerda la última que usó). Se edita a mano.
- `data/voces/<nombre>/ref.wav` + `ref.txt`: voces guardadas (clonadas).
- "Mis audios" es una sola lista de MP3, en `data/exportes/<id>/` (`completo.mp3` + `meta.json`): las lecturas
  enteras de «Descargar lectura completa» y los textos cortos ya leídos que se guardan con «Guardar en Mis audios».
- Un mismo texto no se repite en la Biblioteca: si se trae de nuevo, se usa el que ya está (con su posición).

## API

- `POST /api/tts` JSON `{texto, modo?: diseno|preset|clon, voz?, tono?, rapido?, formato?: m4a|wav}`
  → audio m4a. Sin `modo` usa la predeterminada.
- `GET /api/opciones`, `POST /api/voces` (multipart: nombre, texto, audio),
  `DELETE /api/voces/{nombre}`.
- `POST /api/trabajos` (mismo JSON que `/api/tts`, o `frases: [{t, p}]` + `desde` en vez de `texto`) → `{id}`;
  `GET /api/trabajos/{id}` → `{partes, listo, error, tonos}`; `GET /api/trabajos/{id}/{n|final}` → audio;
  `DELETE /api/trabajos/{id}` la cancela.
- `GET|POST /api/libros` (`{titulo, origen, texto, id?}`), `GET|DELETE /api/libros/{id}`, `PUT /api/libros/{id}/pos` `{pos}`.
- `GET|POST /api/exportes` (`{texto, titulo?, voz…}`), `POST /api/exportes/audio` (multipart: audio, titulo, voz: guarda un audio ya hecho como MP3), `GET /api/exportes/{id}/mp3`, `DELETE /api/exportes/{id}` (cancela o borra).
- `POST /api/dividir` `{texto}` → `[{t, p}]`; `POST /api/extraer` (multipart: `archivo` PDF o `url`) → `{titulo, texto}`;
  `POST /api/unir` `{partes: [[id, n], …]}` → audio entero.
- `POST /api/voces/{nombre}/tonos` (multipart: emocion, texto, audio), `GET|DELETE /api/voces/{nombre}/tonos/{emocion}`,
  `GET /api/ultimos-tonos`.
- `GET /api/voces/{nombre}/exportar`, `POST /api/voces/importar` (multipart: archivo).
- `GET|POST /api/diccionario`.

## Operación

- LaunchAgent: copia en `ar.npx.tts.plist` (la que vale es la de `~/Library/LaunchAgents/`).
- Logs: `logs/tts.log`.
- Reiniciar: `launchctl kickstart -k gui/$(id -u)/ar.npx.tts`.
- Actualizar mlx-audio: `venv/bin/pip install -U mlx-audio` y reiniciar.
- Quitar: `launchctl bootout gui/$(id -u)/ar.npx.tts`, borrar el plist, esta carpeta, los
  modelos `models--mlx-community--Qwen3-TTS-*` del cache, el bloque en el Caddyfile y el
  registro A `tts` en Cloudflare.

## Instalar en otra Mac

En la web, abajo del menú en la compu, «Bajar Loqtor para otra Mac» (`GET /api/instalador`) lo arma en el
momento con lo que está en el repo. También `sh scripts/empaquetar.sh` arma `dist/Loqtor.zip` (solo el programa, sin datos ni voces de esta Mac).
En la otra Mac (chip de Apple, unos 10 GB libres) se descomprime y se hace doble clic en
`instalar.command`: instala Homebrew, Python 3.12 y ffmpeg si faltan, el programa en
`~/Library/Application Support/Loqtor`, los modelos de calidad Normal y el de tono, el LaunchAgent
`ar.loqtor` (puerto 18086, solo en esa Mac) y la app «Loqtor» en `~/Applications`, que abre el
navegador. Volver a correrlo actualiza sin tocar los datos. `desinstalar.command` lo quita.
Las instrucciones para quien lo instala están en `instalador/Leeme.txt`.

## Seguridad

No tiene usuario ni contraseña. Acá solo se llega por Tailscale (solo mis equipos), y en una Mac
instalada con el instalador escucha solo en `127.0.0.1` (solo esa Mac). Para que una página cualquiera
abierta en el navegador no la use por detrás, responde solo a sus propios nombres (`127.0.0.1`,
`localhost`, `loqtor.npx.ar`, `tts.npx.ar`; se agregan con la variable `LOQTOR_NOMBRES`) y rechaza
cambios (POST, PUT, DELETE) pedidos desde otro sitio.
