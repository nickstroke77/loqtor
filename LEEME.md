# Loqtor (loqtor.npx.ar)

Texto a voz con **Qwen3-TTS** (Alibaba, Apache 2.0) corriendo **nativo en la Mac mini** con
[mlx-audio](https://github.com/Blaizzy/mlx-audio), para usar el chip M4. Solo por Tailscale.

```
iPhone / navegador en la tailnet
  → https://loqtor.npx.ar (antes tts.npx.ar, que redirige acá) (Caddy, ver ~/Services/caddy/LEEME.md)
  → 127.0.0.1:18086 (uvicorn, LaunchAgent ar.npx.tts)
  → mlx-audio + modelo Qwen3-TTS
```


**Preguntas:** una frase que termina en «?» se lee hasta 3 veces (con otra semilla) y queda la que más
sube el tono al final (`subida()`, frecuencia de la voz al final contra el resto; alcanza con +8 %).
Si la voz tiene grabado el tono «Pregunta», las preguntas sin otra emoción lo usan de referencia.

**Traducir:** si el texto no parece estar en español (cuenta palabras comunes), «Leer en voz alta» primero lo
traduce y después lo lee de corrido (también está el botón «Traducir al español», que solo traduce).
`POST /api/traducir` corta el texto en pedazos (el primero de ~350 letras, después de ~800, por párrafos) y un
modelo más grande que el del tono automático (`mlx-community/gemma-4-12B-it-4bit`, ~7 GB) los traduce de a uno con el
prompt `TRADUCIR` (voseo, raya de diálogo, modismos por su equivalente). `GET /api/traducir/{id}?desde=N` da el
avance y las partes nuevas; `DELETE` cancela. Se compararon TranslateGemma 12B (usted/tú, errores) y Gemma 4 E4B
(rápido pero erra tiempos verbales): el 12B fue el mejor. Unas 30 letras por segundo (una página por minuto).
Se lee mientras traduce: apenas llega la primera tanda (4 pedazos, ~1 min con el modelo cargado) arranca a leer.
La Mac traduce paso a paso con `BatchGenerator` y suelta el lock entre pasos; la voz tiene prioridad (`_voz_espera`),
y la traducción avanza en los ratos en que la voz ya tiene audio de sobra. Prueba con calidad Normal: 7 minutos
de lectura con una sola pausa de 4 s. `mx.set_cache_limit(1 GB)`: sin eso, la reserva de MLX llegó a 17 GB y la Mac
se quedaba sin memoria.
Si venía de la Biblioteca o es largo (más de 15.000 letras), la traducción la guarda el servidor como otro libro,
«… (en español)», aunque nadie tenga la página abierta. Mientras traduce, el avance se guarda en `data/traducciones/`
y, si se reinicia el servicio, sigue desde ahí; la Biblioteca muestra las traducciones en curso (`GET /api/traducciones`).
Cerrar el lector no corta la traducción de un libro. Un libro de 300 páginas tarda unas 5 o 6 horas.
Después de traducir aparece «Descargar traducción» (un .txt con el texto en español), y con textos de hasta 80 frases
queda también el audio entero de la lectura traducida, como siempre («Guardar MP3» lo deja en «Audios sueltos»).

**Frases agrupadas:** cada vez que la voz genera pierde ~1,5 s fijos, así que `frases()` junta frases seguidas del mismo
párrafo hasta ~160 letras (`UNIDAD`); una pregunta cierra el grupo. Con eso la calidad Normal pasó de 1,2 a 1,0 segundos
por segundo de audio, Rápida de 1,3 a 0,8 y Máxima de 1,6 a 1,4.

**Traductor:** traduce solo la Mac (Gemma 4 12B), de a 4 pedazos (`LOTE_TRADUCIR`), ~87 letras/s. Hubo un selector
para usar Google Translate (el endpoint público, sin clave), pero con un libro entero Google bloquea la conexión por
exceso de pedidos durante horas: se sacó en dic 2026.

**PDF en español:** al importar un PDF se guarda el original en `data/originales/<sha1>.pdf` (el libro lo
anota en `original`). En la Biblioteca, «PDF en español» traduce bloque por bloque (`app/pdf_traducido.py`, con
PyMuPDF): tapa cada bloque de texto y pone la traducción en su lugar, con la misma letra; el bloque puede crecer
hasta el borde de su columna y hasta el bloque de abajo, y si igual no entra la letra se achica. Imágenes y dibujos
quedan como estaban. Es una traducción más (persiste y se retoma, `tipo: "pdf"`); al terminar queda en
`data/pdf_es/<libro>.pdf` y la tarjeta pasa a «Descargar PDF en español». Borrar el libro borra los dos archivos.
Los PDF importados antes de esto no tienen original: hay que volver a importarlos.

**Preparar audiolibro:** (antes «Descargar lectura completa») la Mac genera todo el audio de fondo
(`data/exportes/<id>/f/<n>.mp3`, una MP3 por frase, y al final `completo.mp3`). Si viene de un libro de la Biblioteca
(`libro_id` y la `clave` = sha1 del texto), al leer ese libro el lector usa esas frases (`/api/exportes/<id>/f/<n>`):
suena sin esperas, con la voz y la calidad con que se preparó. Se pide desde el menú ⋯ del texto (en la Biblioteca o en el lector).

**Capítulos y temporizador:** el lector detecta títulos sueltos («Capítulo…», «Chapter…», «Prólogo», números romanos,
títulos cortos en mayúsculas) y muestra el botón de índice. El temporizador para dormir para en 10–60 min (pausado
no cuenta) o al empezar el próximo capítulo.

**Fotos de las voces:** `data/voces/<voz>/avatar.jpg` (256 px, recortada al centro por ffmpeg). Se cambia en
la ficha de cada voz; se ve en las tarjetas, en «Lee:» y en el lector, y viaja en el `.voz` exportado.

**Charlar (quitado el 2026-12-14):** hubo una sección para charlar por voz con cada voz, con memoria, un
asistente con herramientas (Alfred: dólar, clima, noticias, Wikipedia y búsqueda con SearXNG), modo conversación
manos libres y respuestas opcionales con Google Gemini. Se sacó para que Loqtor haga bien una sola cosa: leer,
traducir y guardar. Al actualizar, la migración de datos borra lo que quedó (ver «Migración de datos»). El código
está en git (hasta el commit 7451fb0).

**Importar:** mientras sube un archivo (con porcentaje) o trae un link, se ve un aviso con barra y los botones quedan
apagados hasta que el texto está listo y guardado en la Biblioteca.

**Sin cortes:** la voz sale a ~0,6–0,9 segundos de audio por segundo (según la calidad y la memoria libre). Antes
de arrancar, el lector junta el audio justo para llegar al final sin pausas (`colchon()` en index.html: lo que
falta generar × (1/v − 1), con v medido mientras genera), hasta 3 minutos de audio como mucho. Un texto corto
arranca enseguida; un libro, como mucho, hace una pausa cada tanto para juntar de nuevo, nunca una por frase.

Loqtor lee únicamente con **voces clonadas**: copia una voz real a partir de una grabación corta y
su transcripción, con el modelo `Qwen3-TTS-12Hz-1.7B-Base` (8 bits, o 4 bits / bf16 según la calidad).
Las voces "Descripta" (VoiceDesign) y "De fábrica" (CustomVoice) se sacaron el 2026-12-12: no aportaban.

- Todo en español (`lang_code="spanish"`).
- La versión de 8 bits genera 1 s de audio en unos 0,85 s en el M4 (bf16 tarda 1,3 s; 4 bits, 0,65 s).
  La primera vez después de un rato carga el modelo (~10 s).
- En memoria (desde 2026-12-14): la voz (Qwen3-TTS 8 bits, ≈2,4 GB, carga en 2,5 s) queda **siempre cargada** y se
  precarga al arrancar el servicio. Gemma E4B (tono automático, ≈5,1 GB, 3 s) queda cargada solo si el tono automático
  está prendido; apagado, no se carga (si algo la cargó, sale a los 2 min).
  Qwen3-ASR (pasa a texto la grabación de una voz nueva, ≈2,5 GB, 1 s) se descarga a los 30 min sin uso. Gemma 12B (traducir, ≈6,7 GB, 5,3 s) se
  descarga 5 min después de la última traducción; no entra junto con E4B, así que mientras traduce E4B sale y vuelve
  solo al terminar. Lo hace `_mantener()` cada 30 s (`ASR_IDLE_MIN`, `TRAD_IDLE_MIN`, `E4B_IDLE_MIN`). En Ajustes,
  «Modelos en la Mac» muestra cada uno con su tarea, si está cargado, cuánto ocupa y cuánto tardó en cargar, y
  «Liberar memoria» descarga lo que no es fijo y no se está usando (no corta una lectura ni una traducción) y suelta
  la reserva de MLX (`GET /api/modelos`, `POST /api/modelos/liberar`).
- Los modelos están en `~/.cache/huggingface/hub/` (fuera del backup: se vuelven a bajar).
  El LaunchAgent corre con `HF_HUB_OFFLINE=1`; para bajar uno nuevo:
  `venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('mlx-community/…')"`.

**Cómo se arma una voz (para que clone mejor):**
- **Grabación limpia** (`EMPAREJAR`, al guardar): saca el silencio del principio y del final, baja el
  ruido de fondo (`afftdn`), saca el retumbe grave (`highpass` 80 Hz) y deja el volumen parejo (`loudnorm`).
- **Texto exacto** (`texto_de_grabacion`): el modelo clona peor si la transcripción no coincide palabra
  por palabra con lo que se oye. Al guardar una voz o un tono, `Qwen3-ASR-1.7B-8bit` transcribe el audio
  original. Si lo escrito coincide, queda lo escrito (tiene el voseo y la puntuación bien); si se
  salteó o agregó palabras, se corrigen esas; si dice otra cosa, se usa la transcripción. No hace
  falta escribir nada al subir un audio.
- **Duración:** avisa si la grabación dura menos de 6 s o más de 30 s (lo ideal, 10 a 20 s).
- Las voces que ya estaban se reprocesaron el 2026-12-12; la original quedó como `ref.orig.wav` y
  `ref.orig.txt`.

**Puntuación:** el texto se corta en frases (después de `. ? ! …` y en cada salto de línea), se
genera cada una y se pegan con pausas medidas: 0,45 s después de punto, 0,55 s después de `…`,
0,7 s entre párrafos. Las comas las maneja el modelo.

**Tono automático** (en Ajustes y en el lector): si la voz tiene tonos grabados, un modelo de lenguaje local
(`mlx-community/gemma-4-e4b-it-4bit`, con `mlx-lm`, ~5 GB; desde el 2026-12-12. Antes Qwen3-4B y Qwen3-8B: el Gemma elige mejor en rioplatense y responde en 2 a 3 s en vez de 5 a 7) elige para cada frase qué
grabación usar (ver «Voz con varios tonos»). El modelo que clona no acepta instrucciones de tono:
el tono sale de cómo suena la grabación.

**Misma lectura cada vez:** el modelo elige al azar al generar. Para que el mismo texto salga
siempre igual, cada pedido usa una semilla fija (`semilla`, 0 por defecto). "+ Probar otra versión" en la
web suma una versión con la semilla siguiente, sin perder las anteriores; "Leer en voz alta" vuelve a empezar de la versión 1. Lo que gusta se guarda con "Guardar audio".

**Velocidad:** de 0,8× a 1,3×, con `atempo` de ffmpeg (cambia la velocidad sin cambiar el tono).

**Pronunciación:** `data/diccionario.json` (lista de `{de, a}`). Antes de generar, reemplaza cada
palabra entera (sin importar mayúsculas) por cómo se tiene que decir.
Cada fila tiene un botón para escuchar cómo queda antes de guardar (`/api/tts` con `sin_diccionario: true`).

**Pantalla** (desde 2026-12-14: Loqtor es para leer, traducir y guardar). Sin menú lateral: una barra fina fija arriba
con el logo y «Loqtor» a la izquierda (vuelve a Escuchar) y «Ajustes» a la derecha (en el celular, solo el ícono).
La voz se elige donde se usa: en Escuchar con «Lee: [voz] ▾» (es la «Lectura por defecto» de Ajustes; en el lector,
la de esa lectura).
- **Escuchar** (antes Leer + Biblioteca + Mis audios): arriba una sola caja para escribir o pegar un texto o un
  link (si es `https://…` la web lo detecta, trae el artículo y lo lee: «Traer y leer»; la caja arranca en 4 renglones
  y crece sola hasta la mitad de la pantalla), «Lee: [voz] ▾» y «Normal · Calidad normal ▾» (velocidad, calidad y
  expresión por defecto, ahí mismo), «Elegir un archivo…» y «Leer en voz alta». Todo lo que se lee queda solo en la Biblioteca (ya no hay «Guardar en Biblioteca»: un texto
  pegado se guarda al leerlo, con la primera línea como título; el mismo texto no se duplica). Abajo,
  «Seguir escuchando» (lo último a mitad) y la Biblioteca como lista, con búsqueda por título y filtros Todo / En
  curso / Traduciendo / Con audio. Cada texto muestra chips (tipo, «Traduciendo al español» con avance, «En otro
  idioma», «Audiolibro listo» / «Preparando audiolibro», MP3, PDF en español, foto y nombre de la voz que lo lee) y un menú ⋯
  con solo lo que aplica: Desde el principio, Traducir al español, Preparar audiolibro, Descargar MP3, PDF en español /
  Descargar PDF en español, Descargar traducción (o el texto), Editar el texto (lo pone en la caja; si se cambia, se guarda
  como texto nuevo), Cancelar traducción, Cancelar o borrar el audiolibro, Quitar de la Biblioteca. Los MP3 que no son
  el audiolibro de un texto (los «Guardar MP3» del lector) van en «Audios sueltos», al final.
- **Lector**: se abre a pantalla completa dentro de Escuchar. Cabecera: Volver, título, voz (con foto), un botón
  «Normal · Calidad normal» con velocidad, calidad, expresión y tono automático **de esa lectura**, y ⋯ (las acciones
  del texto, «Probar otra versión» y «Dejar de leer»). Abajo: anterior, play/pausa, siguiente, avance (se toca para
  saltar), Capítulos y Temporizador. Cambiar la voz o un ajuste mientras lee vuelve a generar desde la frase actual
  (`aplicarCambios()`). Atajos en la compu: espacio pausa, ← → frase anterior/siguiente, Esc vuelve.
- **Reproductor mini**: mientras hay una lectura, queda fijo abajo en toda la app (foto, título, capítulo, anterior,
  pausa, siguiente, «Abrir», ✕ para dejar de leer). La lectura sigue al cambiar de sección (el `<audio id="vivo">`
  está fuera de las secciones).
- **Ajustes** (página propia, `#ajustes`, con «‹ Volver»; el Atrás del navegador vuelve a Escuchar). Arriba **Voces**:
  tarjetas (foto, nombre, tonos, «Lee por defecto»). Tocar una abre su **ficha** en la misma página (se ve solo la
  ficha, se vuelve con «‹ Voces»): foto, Escuchar, «Leer con esta voz» (la deja por defecto), ⋯ Exportar (.voz) /
  Eliminar, nombre, grabación principal y tonos. «Nueva voz» es el asistente de 3 pasos (diálogo) e «Importar .voz»
  igual. Abajo, «Lectura y la Mac» en dos columnas en la compu:
  Lectura por defecto (voz, velocidad, calidad, expresión, tono automático; se guarda en `data/config.json` con
  `PUT /api/config` y en el dispositivo), Pronunciación, Copia de seguridad, Modelos en la Mac, instrucciones para el
  iPhone, «Descargar Loqtor para otra Mac» y Acerca de (versión y modelos).

El contenido va centrado, hasta 1040 px. Probado en 1512×830 (MacBook Pro 14) y 390×844: letra base de 15 px en la
compu, lector a unas 70 letras por línea. La sección va en la dirección (`#ajustes`; `#voces` y `#charlar` viejos
llevan a Ajustes y a Escuchar). Íconos de línea (SVG en `ICO`, en el HTML `<i data-i="…">`), sin emojis. Las
preguntas usan un diálogo propio (`confirmar()`), no el del navegador. Modo claro y oscuro según el sistema. Para
sumar una sección: un botón en `#pestanas` con `data-p`, un `<section id="pg-…">` y el nombre en `SECCIONES`.

**Voz y ajustes por texto:** cada texto de la Biblioteca recuerda con qué voz, velocidad, calidad, expresión y tono
automático se escuchó la última vez (`ajustes` en `data/libros/<id>.json`, `PUT /api/libros/{id}/ajustes`) y los usa
al reabrirlo. Sin eso, usa la Lectura por defecto.

**Copia de seguridad** (Ajustes): `GET /api/copia` baja un .zip con las voces enteras (grabación, tonos, foto), la
pronunciación, `config.json` y los textos de la Biblioteca con su posición. No lleva MP3 ni PDF originales. Las copias
viejas con charlas se restauran igual: las charlas, la personalidad y las herramientas de cada voz y la voz Alfred
que traía Loqtor se ignoran.
Restaurar: `POST /api/copia/revisar` (sube el zip a `tmp/copias/`, dice qué trae y qué voces ya existen) y, después del
diálogo de la página, `POST /api/copia/restaurar` `{token, existentes: "conservar"|"reemplazar"}`. Nunca borra: las
voces que ya existen se dejan salvo que se elija reemplazarlas; los textos y palabras se suman si faltan.

**Lector (textos largos, PDF, páginas web):** la web pide a `/api/dividir` las frases del texto y
las muestra; la frase que suena queda resaltada y la pantalla la sigue. Tocar una frase salta ahí;
hay pausa, anterior y siguiente (también desde la pantalla bloqueada del iPhone). La Mac no genera
todo el texto: la web le pide `/api/trabajos` con tandas de frases (`frases`, `desde`) hasta unas
10 por delante de la que suena; al saltar, cancela la tanda vieja (`DELETE /api/trabajos/{id}`).
Cuando están todas, `/api/unir` arma el audio entero para guardarlo o bajarlo. Las partes quedan en
`tmp/trabajos/` y se borran a las 6 horas.

**Biblioteca:** cada PDF o link que se trae queda guardado en `data/libros/<id>.json` (título,
origen, texto, cantidad de frases y `pos`, la frase donde quedó). Un texto escrito se guarda solo al
leerlo. Mientras lee, la web guarda la posición en la Mac (`PUT /api/libros/{id}/pos`),
así se sigue desde cualquier dispositivo. Si se edita el texto cargado, deja de estar asociado
(no pisa el guardado). Con textos de más de 80 frases o empezados a mitad no se arma el audio entero.

**Preparar audiolibro** (antes «Descargar lectura completa»): desde el menú ⋯ del texto, le pide a la Mac el texto entero (un
libro, por ejemplo) en un MP3. Lo hace en segundo plano (se puede cerrar la página) y la web muestra la
avance en el texto de la Biblioteca; después, «Descargar MP3» en su menú. Va de a
tandas de 8 frases, cada una en su MP3 en `data/exportes/<id>/`, y al final las une sin volver a
codificar (64 kbps, mono). Entre tandas suelta el modelo, así se puede seguir usando el lector, aunque
más lento. Si la Mac se reinicia, sigue desde la última tanda. Hace las descargas de a una.

**Archivos y links:** `/api/extraer` saca el texto de un PDF con pypdf (uno escaneado no tiene texto); de Word (.docx/.doc), RTF, ODT y HTML con `textutil` (viene con macOS); TXT y Markdown tal cual (Markdown sin los símbolos); libros de Kindle sin DRM (MOBI, AZW, AZW3) con el paquete `mobi`, que los pasa a EPUB o HTML; FB2 leyendo su XML; de un EPUB con `leer_epub` (los capítulos en el orden del libro, sin el índice ni las llamadas a notas; sin dependencias extra) o con
trafilatura (solo el artículo de la página, sin menús; no anda con páginas que piden login).

**Grabar desde la web:** «Nueva voz» (asistente: grabar, probar, tonos) tiene "Grabar ahora" (micrófono del navegador; Safari
graba mp4 y Chrome webm, y ffmpeg convierte cualquiera). Trae de ejemplo un texto para leer.

**App en el iPhone:** tiene manifest e íconos (`app/iconos/`), así que con Compartir → "Agregar a
inicio" se abre a pantalla completa como una app.

**Exportar e importar voces:** en cada voz, el botón de bajar exporta la voz como `<Nombre>.voz` (un zip con
`ref.wav`, `ref.txt` y `nombre.txt`); "Importar" la vuelve a cargar (si el nombre ya existe, le
agrega "(2)"). Con el mismo .voz la voz suena idéntica.

**Volumen parejo (automático):** cada grabación de una voz (la base y cada tono) se empareja al
guardarla (`EMPAREJAR`: mismo volumen y sin el retumbe grave de hablar pegado al micrófono), y cada frase
generada se lleva al mismo volumen (`igualar`), así no salta al cambiar de tono. Las grabaciones que ya
estaban se emparejaron el 2026-12-11; la original quedó al lado como `ref.orig.wav`.

**Expresión:** en Ajustes y en el lector, al lado de la calidad: cuánto azar usa el modelo al generar (`EXPRESION` en
`main.py`). Cinco niveles: Muy estable (0,4), Estable (0,5), Normal (0,65, la predeterminada), Expresiva (0,8) y
Muy expresiva (0,95, como la de fábrica). Cuanto más expresiva, suena más viva, pero en lecturas largas a veces se le escapa otra tonada.

**Calidad:** se elige en Ajustes (y por lectura en el lector), al lado de la velocidad: Máxima (1.7B original, bf16: la mejor, pero
genera más lento de lo que se habla y puede pausar entre frases), Normal (1.7B de 8 bits, fluida) o
Rápida (1.7B de 4 bits). En la API es `rapido`: `"max"`, `false` o `true`. La elección se recuerda en
cada dispositivo. Los modelos 0.6B
se dejaron: a veces devolvían audio vacío. Muestras para comparar: `muestras/calidad-*.m4a`.

**Editar una voz:** la ficha de cada voz tiene el nombre (`PUT /api/voces/{id}/nombre`), la
grabación principal (escuchar, regrabar o subir otra: `POST /api/voces/{id}/principal`; la anterior
queda como `ref.anterior.wav/txt`) y los tonos.

**Voz con varios tonos:** en la ficha de cada voz se graba la misma voz
diciendo un texto fijo con cada emoción (alegre, triste, enojado, sorprendido, suave). Quedan en
`data/voces/<voz>/tonos/<emoción>/ref.wav|ref.txt`. Con "Tono automático", el modelo de lenguaje
clasifica cada frase (`clasificar()`, prompt `CLASIFICADOR`) entre "neutral" y los tonos grabados, y
cada frase se genera con la grabación de su tono (neutral = la grabación normal). La web muestra
qué tono usó cada frase (`GET /api/ultimos-tonos`). Los tonos entran en el `.voz` exportado.

**Logo:** una Q que también es un globo de diálogo, con ondas de sonido adentro. `logo/loqtor.png`
(1024 px) y los íconos de `app/iconos/` salen de `logo/generar.py` (necesita Pillow).

## Datos

- `data/config.json`: la Lectura por defecto (voz, velocidad, calidad, expresión, tono automático; se cambia en
  Ajustes). Cada dispositivo recuerda además lo último que usó.
- `data/voces/<nombre>/ref.wav` + `ref.txt`: voces guardadas (clonadas).
- Los MP3 están en `data/exportes/<id>/` (`completo.mp3` + `meta.json`): los audiolibros (se ven en su texto de la
  Biblioteca) y los textos cortos ya leídos que se guardan con «Guardar MP3» en el lector (en «Audios sueltos»).
- `data/version`: número de esquema de los datos (ver «Migración de datos»). `data/archivo/pre-migracion-<fecha>/`: copia liviana previa a la última migración.
- Un mismo texto no se repite en la Biblioteca: si se trae de nuevo, se usa el que ya está (con su posición).
  Cada ítem importado guarda su **huella** (`huella` en el JSON: `archivo:<sha256 de los bytes>`, o
  `link:<dirección normalizada>:<sha256 del texto>`). Volver a importar el mismo archivo (aunque tenga otro nombre) o
  el mismo link con el mismo texto no lo duplica ni lo procesa de nuevo: abre el que ya está, con su posición,
  traducción, PDF en español y audiolibro («Ya estaba en tu Biblioteca: seguís donde quedaste»). Un link cuyo texto
  cambió es un ítem nuevo.
- `glosario` en el JSON de un libro: sus nombres y términos de traducción (ver «Lectura y traducción»).
- `data/cache-traduccion/`: cada pedazo ya traducido (clave: sha256 de modelo + reglas + glosario + texto). Si se
  traduce de nuevo algo que ya se tradujo, en cualquier libro, sale de acá al instante. Texto chico, sin vencimiento.
- `tmp/frases/`: el audio de cada frase ya generada (clave: texto, voz, grabación, calidad, expresión y semilla),
  para que «Seguir leyendo», un salto o una relectura suenen al instante. Se borra solo: más de 6 horas o 600 MB.
  Los audiolibros son el caché permanente de un libro.

**Sin basura** (`_sin_basura()` en main.py, cada 10 minutos): se borran solos los pedazos traducidos que no se
usaron en 60 días, los trabajos de lectura de más de 6 horas, el audio de frases de más de 6 horas o de más de
600 MB, la copia previa a una migración a los 14 días, el instalador armado hace más de un día y, si el log pasa
de 5 MB, queda su último MB. Lo que se quita de Loqtor se borra, no se archiva.

## Lectura y traducción (2026-12-14)

- **PDF** (`app/limpiar_pdf.py`, con PyMuPDF y la posición y el tamaño de cada renglón): saca los encabezados y pies
  que se repiten, los números de página, las notas al pie y sus llamadas, y el texto muy chico de las figuras; une
  las palabras cortadas con guion y los renglones de un mismo párrafo, también entre páginas. Si PyMuPDF falla, usa
  pypdf como antes. Prueba: `tests/test_limpiar_pdf.py`.
- **Normalización** (`app/normalizar.py`): números, años, decimales, fechas, horas, %, monedas, unidades, ordinales,
  abreviaturas, números romanos, siglas, links y mails se dicen como se dicen en rioplatense. Se aplica solo a lo
  que va a la voz (la pantalla muestra el texto original), después del diccionario de pronunciación, que manda.
  Las abreviaturas («Dr.», «p. ej.») no cortan la frase. Prueba: `tests/test_normalizar.py` (47 casos).
- **Palabras en inglés** (`app/ingles.py`): unas 270 palabras en inglés de uso común se reescriben como suenan
  en el Río de la Plata, solo para la voz («online» → «onlain», «email» → «imeil», «OK» → «okéi»), con su plural.
  Va después del diccionario de pronunciación (que manda) y antes de la normalización. No incluye palabras que
  también son españolas («real», «sale», «red»). Una palabra que falte se agrega en Pronunciación. Prueba:
  `tests/test_ingles.py`.
- **Arranque inmediato**: `POST /api/libros/{id}/preparar` genera las primeras 3 frases desde donde quedó, con la
  voz y los ajustes del texto, y quedan en `tmp/frases`. La página lo pide al mostrar «Seguir escuchando» y al pasar
  el dedo o el mouse por el botón de escuchar de un texto. Si alguien pide la voz mientras tanto, se corta. Medido:
  la primera frase pasó de ~3 s a ~0,1 s.
- **Velocidad**: 0,8× a 2×. El lector genera siempre a velocidad normal y acelera al escuchar (`playbackRate` con
  `preservesPitch`): cambiar la velocidad es instantáneo y no regenera nada. El MP3 de un audiolibro y el audio
  entero guardado se aceleran con `atempo` de ffmpeg (sin cambiar el tono). Una velocidad vieja (1,2×, 1,3×) pasa a
  la más cercana. Saltar a cualquier frase: tocándola, en la línea de avance o con las flechas.
- **Glosario por libro** (`app/glosario.py`): antes de traducir un libro se buscan los nombres y términos que se
  repiten (palabras con mayúscula en medio de la frase) y el modelo de traducción decide cómo va cada uno. A cada
  pedazo se le pasan solo las entradas que aparecen en él. Se ve y se corrige en «Nombres y términos» (menú ⋯ del
  libro); lo corregido vale para lo que falta traducir. Prueba: `tests/test_glosario.py` y `tests/probar.py`.

## API

- `POST /api/tts` JSON `{texto, voz?, rapido?, auto?, expresion?, velocidad?, formato?: m4a|wav}`
  → audio m4a. Sin `voz` usa la predeterminada (o la primera).
- `GET /api/opciones`, `POST /api/voces` (multipart: nombre, texto opcional, audio → `{voz, texto, avisos}`),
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
- `POST /api/libros/{id}/preparar` (arranque inmediato); `GET|PUT /api/libros/{id}/glosario` (`[{de, a}]`),
  `POST /api/libros/{id}/glosario/armar`. `POST /api/extraer` devuelve también `huella`, o `ya_estaba` (el ítem) si
  ya está en la Biblioteca.
- `PUT /api/libros/{id}/ajustes` `{voz, velocidad, rapido, expresion, auto}`, `PUT /api/config` (los mismos: lectura por defecto).
- `GET /api/copia` (zip), `POST /api/copia/revisar` (multipart: archivo) → `{token, voces, libros…}`,
  `POST /api/copia/restaurar` `{token, existentes}`.
- `GET /api/modelos`, `POST /api/modelos/liberar`.

## Pruebas

`sh scripts/probar.sh` (alrededor de 1 minuto): **correrlo antes de cada commit y antes de reiniciar el servicio; si falla, no
reiniciar.** Corre las pruebas unitarias (`tests/test_*.py`) y `tests/probar.py`, que levanta una instancia aparte
en el puerto 18096 con un `data/` de prueba (copia solo la voz `nico`; `PROBAR_VOZ=` para otra) y nunca toca los datos
de verdad. Prueba: que el JavaScript de la página compile (con `deno`), la precarga, leer un texto (audio válido con
`ffprobe`), el arranque inmediato (mide la primera frase con y sin preparar), traer un link, importar un PDF y un EPUB,
que lo ya importado se reconozca, traducir una frase, el glosario, el caché de traducción, armar un PDF en español
de una página, la copia de seguridad y, después de reiniciar esa instancia, que la precarga y la voz anden (eso habría detectado el
error de hilos de MLX). Si algo falla, deja los datos y el log de la prueba en una carpeta temporal y lo dice.

## Migración de datos

`app/migrar.py` corre al arrancar el servicio, antes que todo, y lleva `data/` de una versión vieja a la actual (el
número de esquema está en `data/version`). Sirve para esta Mac y para cualquier otra que actualice con el instalador.
Antes copia lo liviano que sigue en uso (config, pronunciación, metadatos de Biblioteca, traducciones y audios) en
`data/archivo/pre-migracion-<fecha>/` y deja solo la última copia. Esquema 2 (2026-12-14): borra lo de Charlar
(charlas, la voz Alfred que instalaba Loqtor —solo si es esa grabación, por sha1—, `gemini.clave`, `voces-base.json`,
`personalidad.txt` y `herramientas` de cada voz y las claves viejas de `config.json`); si la voz por defecto no
existe, pasa a Nico o a la primera; completa campos y ajusta posiciones de la Biblioteca; recalcula el avance de
traducciones y audiolibros a medias desde lo que hay en disco (siguen solos al arrancar); quita JSON rotos, PDF en
español a medio armar y carpetas de audio vacías; los audios de un libro que ya no está quedan en «Audios sueltos».
Esquema 3 (2026-12-14): les pone la huella del archivo a los libros que tienen su PDF original guardado, para
reconocerlos si se vuelven a importar. Cada paso se puede correr dos veces sin romper nada. Lo que hace queda en el log («Migración: …»).
`tests/test_migrar.py` lo prueba con una «Mac vieja» de ejemplo con cosas a medias.

## Operación

- LaunchAgent: copia en `ar.npx.tts.plist` (la que vale es la de `~/Library/LaunchAgents/`).
- Logs: `logs/tts.log`.
- Reiniciar: `launchctl kickstart -k gui/$(id -u)/ar.npx.tts`.
- Actualizar mlx-audio: `venv/bin/pip install -U mlx-audio` y reiniciar.
- Quitar: `launchctl bootout gui/$(id -u)/ar.npx.tts`, borrar el plist, esta carpeta, los
  modelos `models--mlx-community--Qwen3-TTS-*` del cache, el bloque en el Caddyfile y el
  registro A `tts` en Cloudflare.

## Instalar en otra Mac

En la web, en Ajustes, «Descargar Loqtor para otra Mac» (`GET /api/instalador`) lo arma en el
momento con lo que está en el repo. También `sh scripts/empaquetar.sh` arma `dist/Loqtor.zip` (solo el programa, sin datos ni voces de esta Mac).
En la otra Mac (chip de Apple, unos 20 GB libres) se descomprime y se hace doble clic en
`instalar.command`: instala Homebrew, Python 3.12 y ffmpeg si faltan, el programa en
`~/Library/Application Support/Loqtor`, el modelo de voz de calidad Normal, el de transcripción y el de lenguaje, el LaunchAgent
`ar.loqtor` (puerto 18086, solo en esa Mac) y la app «Loqtor» en `~/Applications`, que abre el
navegador. `desinstalar.command` lo quita.

**Actualizar esa Mac:** bajar el instalador de nuevo y volver a correrlo. El zip trae `VERSION`
(fecha y commit, lo escribe `empaquetar.sh`; el zip también la lleva en el nombre, `Loqtor-<fecha>-<commit>.zip`,
y se baja sin caché); el instalador dice qué versión había y a cuál pasa,
reemplaza el programa y las dependencias, no toca `data/` (voces, Biblioteca, audios; al arrancar, la migración la deja al día),
borra los modelos de versiones viejas que ya no se usan y reinicia el servicio (espera a que el viejo
baje antes de arrancarlo de nuevo). Al actualizar también baja y borra cualquier otro arranque de Loqtor en el
mismo puerto y cierra lo que siga escuchando en él; al final comprueba que **responda la versión nueva** (no
alcanza con que responda algo) y avisa con una notificación de macOS («Loqtor actualizado» o el error). Antes,
si el servicio viejo seguía vivo en el puerto, el nuevo no podía arrancar («address already in use»), el viejo
seguía respondiendo y el instalador igual decía «Listo» (reproducido el 2026-12-14). La versión que se muestra es
la del programa que está corriendo (se lee al arrancar), en Ajustes → Acerca de (`/api/opciones` → `version`). La
app «Loqtor» abre la página con `?v=<commit>` y la página se recarga sola si en la Mac pasa a correr otra versión
(si está sonando, espera a que pare). No hay service worker: la página se pide siempre de nuevo (`no-cache`).
Las instrucciones para quien lo instala están en `instalador/Leeme.txt`.

## Seguridad

No tiene usuario ni contraseña. Acá solo se llega por Tailscale (solo mis equipos), y en una Mac
instalada con el instalador escucha solo en `127.0.0.1` (solo esa Mac). Para que una página cualquiera
abierta en el navegador no la use por detrás, responde solo a sus propios nombres (`127.0.0.1`,
`localhost`, `loqtor.npx.ar`, `tts.npx.ar`; se agregan con la variable `LOQTOR_NOMBRES`) y rechaza
cambios (POST, PUT, DELETE) pedidos desde otro sitio.## Pronunciación porteña

Antes de generar, `sheismo()` cambia «y» y «ll» antes de vocal por «sh» (yo → sho, calle → cashe), porque el
modelo a veces dice «proiecto». Solo afecta lo que recibe la voz, no el texto que se ve. No toca la «y» sola ni
la del final de palabra («hoy», «muy»). Para excepciones (marcas en inglés como YouTube), el diccionario de
pronunciación corre antes.




**«s» unida a la vocal siguiente:** «las escaleras» se escribía separado y el modelo a veces aspiraba la «s»
(«lajescaleras»). `enlazar_s()` (dentro de `pronunciar`) la pasa a la palabra siguiente: «la sescaleras», como
suena. Solo minúsculas y no antes de «h». Verificado con el transcriptor: oye «las escaleras», «más allá», «vos insistís».