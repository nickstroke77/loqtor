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

**Rapidez:** `POST /api/charla/{voz}/hablar` devuelve un trabajo enseguida: el texto va apareciendo mientras
el modelo escribe (`texto` en `/api/trabajos/{id}`) y las partes de audio salen como en `/api/trabajos`.
La voz arranca cuando termina de escribir (decir la primera frase antes está, pero apagado con
`ARRANQUE_TEMPRANO`: dejaba silencios). Si la primera frase es corta, se junta con la siguiente, porque la voz se genera más o menos al ritmo en que se escucha y una parte corta
dejaría un hueco. Lo ya procesado de la charla se reaprovecha entre mensajes (caché del modelo de lenguaje).

**Tu voz:** lo que decís por micrófono se guarda (`data/charlas/audios/<id>.m4a`, `GET /api/charla-audio/{id}`)
y tu mensaje se puede tocar para escucharlo. «Olvidar charla» borra también esas grabaciones.

**Personalidad (opcional):** en la ficha de cada voz (Voces), cada voz puede tener un texto que dice cómo es y cómo
responde (`data/voces/<voz>/personalidad.txt`, `PUT /api/voces/{voz}/personalidad`). Si está, va primero
en las instrucciones y manda sobre el tono por defecto; viaja en el `.voz` al exportar.

**Traducir:** si el texto no parece estar en español (cuenta palabras comunes), «Leer en voz alta» primero lo
traduce y después lo lee de corrido (también está el botón «Traducir al español», que solo traduce).
`POST /api/traducir` corta el texto en pedazos (el primero de ~350 letras, después de ~800, por párrafos) y un
modelo más grande que el de Charlar (`mlx-community/gemma-4-12B-it-4bit`, ~7 GB) los traduce de a uno con el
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

**Alfred, el asistente (Charlar):** una voz con herramientas (archivo `data/voces/<voz>/herramientas`, una por
renglón; se eligen en la ficha de cada voz) es un asistente tipo ChatGPT. Alfred viene con Loqtor (`app/voces-base/`,
se copia la primera vez; si se borra, `data/voces-base.json` evita que vuelva): su prompt está en `personalidad.txt` (si falta, usa `ASISTENTE_PERSONALIDAD` de main.py). Antes de cada
respuesta, el E4B decide (JSON, ~1,5 s) si hace falta consultar algo y qué, con `app/herramientas.py`: noticias (RSS
de Google Noticias), Wikipedia (API), clima (Open-Meteo), dólar (DolarApi), leer un link (trafilatura) y «Buscar en
internet» con SearXNG en Docker (~/Services/searxng, 127.0.0.1:18090; en otra Mac sin SearXNG esa no aparece). Todo
gratis y sin claves. Los datos van con el mensaje y la
respuesta muestra las fuentes (no se leen en voz alta). Se probó dejar que el modelo pidiera las herramientas solo: el
E4B inventaba en vez de buscar y el 12B tardaba 25–50 s y a veces se trababa «pensando».

**La voz de Alfred:** diseñada con Qwen3-TTS VoiceDesign 4bit (no es la grabación de nadie): «hombre de unos 65 años,
voz grave y cálida… mayordomo… acento rioplatense», leyendo el texto base. Está en `app/voces-base/alfred/ref.wav`.

**Fotos de las voces:** `data/voces/<voz>/avatar.jpg` (256 px, recortada al centro por ffmpeg). Se cambia en
la ficha de cada voz; se ve en las tarjetas, en Charlar y en el lector, y viaja en el `.voz` exportado (con `herramientas`).
La de Alfred es un dibujo propio de un mayordomo (no la imagen de la película).

**Modo conversación (Charlar):** manos libres. Mide el ruido de fondo, graba hasta que dejás de hablar (1,3 s de
silencio), lo pasa a texto, responde en voz alta y vuelve a escuchar. Tocar el botón mientras responde la corta.
Se probó Gemma 4 12B para charlar: responde más natural pero tarda ~3 s más por turno y una vez inventó un dato;
se quedó el E4B. El AAC de ffmpeg a veces se cuelga con una grabación: `/api/escuchar` le pone 20 s de límite.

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
- En memoria (desde 2026-12-14): la voz (Qwen3-TTS 8 bits, ≈2,4 GB, carga en 2,5 s) y Gemma E4B (≈5,1 GB, Charlar y
  tono automático, 3 s) quedan **siempre cargados** y se precargan al arrancar el servicio: así nada tarda en responder.
  E4B no queda fijo si Charlar responde con Gemini y el tono automático está apagado (sale a los 10 min sin uso).
  Qwen3-ASR (micrófono, ≈2,5 GB, 1 s) se descarga a los 30 min sin uso. Gemma 12B (traducir, ≈6,7 GB, 5,3 s) se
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
(`mlx-community/gemma-4-e4b-it-4bit`, con `mlx-lm`, ~5 GB; desde el 2026-12-12. Antes Qwen3-4B y Qwen3-8B: el Gemma charla más natural en rioplatense y responde en 2 a 3 s en vez de 5 a 7) elige para cada frase qué
grabación usar (ver «Voz con varios tonos»). El modelo que clona no acepta instrucciones de tono:
el tono sale de cómo suena la grabación.

**Charlar** (pestaña propia, desde 2026-12-12): una charla con la voz elegida, que recuerda lo que hablaron.
- Se escribe o se toca el micrófono: `POST /api/escuchar` pasa la grabación a texto con Qwen3-ASR.
- `POST /api/charla/{voz}` `{texto}` → `{respuesta}`: responde el mismo modelo de lenguaje del tono
  automático (Gemma 4 E4B), con el prompt `CHARLA_SISTEMA` (rioplatense, corto, sin formato,
  no se hace pasar por una persona y no inventa recuerdos). `_sin_muletillas` saca la pregunta del final
  cuando repite una que ya hizo.
- Memoria por voz en `data/charlas/<voz>.json`: los últimos 16 mensajes van enteros; los más viejos se
  resumen en `memoria` (viñetas con datos de la persona y temas, prompt `CHARLA_RESUMEN`) y quedan en
  `archivo`. «Olvidar charla» (`DELETE /api/charla/{voz}`) borra todo.
- La respuesta se dice frase por frase con `/api/trabajos`, con la calidad, la expresión y el tono
  automático de la Lectura por defecto (Ajustes). Tocar una burbuja la repite. Demora: unos 4 s en responder y unos
  5 s más hasta que suena la primera frase.
- La web: la sección `pg-charlar` (lista de voces + charla).

**Misma lectura cada vez:** el modelo elige al azar al generar. Para que el mismo texto salga
siempre igual, cada pedido usa una semilla fija (`semilla`, 0 por defecto). "+ Probar otra versión" en la
web suma una versión con la semilla siguiente, sin perder las anteriores; "Leer en voz alta" vuelve a empezar de la versión 1. Lo que gusta se guarda con "Guardar audio".

**Velocidad:** de 0,8× a 1,3×, con `atempo` de ffmpeg (cambia la velocidad sin cambiar el tono).

**Pronunciación:** `data/diccionario.json` (lista de `{de, a}`). Antes de generar, reemplaza cada
palabra entera (sin importar mayúsculas) por cómo se tiene que decir.
Cada fila tiene un botón para escuchar cómo queda antes de guardar (`/api/tts` con `sin_diccionario: true`).

**Pantalla** (rediseño 2026-12-14; «Loqtor son tus voces: cada voz te lee y charla con vos»). **Voz actual**: arriba
en la lateral (en el celular, un chip arriba a la derecha) se ve y se cambia la voz que lee y charla; es una sola para
Escuchar y Charlar (elegir otra en la lista de Charlar la cambia también). Es la «Lectura por defecto» de Ajustes.
Cuatro secciones:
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
- **Charlar**: a la izquierda las voces (abajo de la cabecera, en fila, en el celular), cada una con su charla
  (`data/charlas/<voz>.json`) y un subtítulo: «Asistente · con herramientas», «Con personalidad» o «Para charlar».
  Cabecera: foto, nombre, chips de herramientas, quién responde (Mac o Gemini), «Lo que recuerda» y «Olvidar charla».
  Charla vacía: sugerencias según las herramientas («¿Cómo está el dólar hoy?»…). Al lado de cada fuente de un
  asistente, «Escuchar esto» trae ese link, lo guarda en la Biblioteca y lo abre en el lector.
- **Voces**: tarjetas (foto, nombre, tonos, herramientas, «Lee por defecto»). Tocar una abre su **ficha** en la misma
  página: foto, Escuchar, Charlar, «Leer con esta voz» (la deja por defecto), ⋯ Exportar (.voz) / Eliminar, y nombre,
  grabación principal, tonos, personalidad, herramientas y lo que recuerda de las charlas. «Nueva voz» sigue siendo el
  asistente de 3 pasos (diálogo) e «Importar .voz» igual.
- **Ajustes** (abajo en la lateral; cuarto ítem en la barra del celular): Lectura por defecto (voz, velocidad, calidad,
  expresión, tono automático; se guarda en `data/config.json` con `PUT /api/config` y en el dispositivo), Respuestas
  de Charlar (Mac o Gemini), Pronunciación, Copia de seguridad, instrucciones para el iPhone, «Descargar Loqtor para otra
  Mac» y Acerca de (versión y modelos).

En la compu el menú va al costado (ancho desde 1400 px; entre 1000 y 1400, compacto con ícono y etiqueta); en el
celular, abajo como una app. Probado en 1512×830 y 1728×960 (MacBook Pro 14 y 16), 1440×900, 1280×720 y 390×844:
letra base de 15 px en la compu, lector a unas 70 letras por línea, Charlar al alto justo de la ventana. La sección va en la dirección (`#escuchar`,
`#charlar`, `#voces`, `#ajustes`). Íconos de línea (SVG en `ICO`, en el HTML `<i data-i="…">`), sin emojis. Las
preguntas usan un diálogo propio (`confirmar()`), no el del navegador. Modo claro y oscuro según el sistema. Para
sumar una sección: un botón en `#pestanas` con `data-p`, un `<section id="pg-…">` y el nombre en `SECCIONES`.

**Voz y ajustes por texto:** cada texto de la Biblioteca recuerda con qué voz, velocidad, calidad, expresión y tono
automático se escuchó la última vez (`ajustes` en `data/libros/<id>.json`, `PUT /api/libros/{id}/ajustes`) y los usa
al reabrirlo. Sin eso, usa la Lectura por defecto.

**Copia de seguridad** (Ajustes): `GET /api/copia` baja un .zip con las voces enteras (grabación, tonos, foto,
personalidad, herramientas), las charlas con su memoria y las grabaciones de tu voz, la pronunciación, `config.json`,
`voces-base.json` y los textos de la Biblioteca con su posición. No lleva MP3, PDF originales ni la clave de Gemini.
Restaurar: `POST /api/copia/revisar` (sube el zip a `tmp/copias/`, dice qué trae y qué voces ya existen) y, después del
diálogo de la página, `POST /api/copia/restaurar` `{token, existentes: "conservar"|"reemplazar"}`. Nunca borra: las
voces que ya existen se dejan salvo que se elija reemplazarlas; los textos y palabras se suman si faltan.

**Respuestas de Charlar con Gemini (opcional):** en Ajustes se elige «La Mac (Gemma, privado)» (la de siempre) o
«Google Gemini (más rápido)». Con Gemini (`app/gemini.py`, API REST `generativelanguage.googleapis.com` con
`urllib`, sin SDK) se hacen todas las partes de texto de Charlar: la decisión de herramientas del asistente, la
respuesta y el resumen de memoria, con los mismos prompts. La clave de Google AI Studio va **solo** en
`data/gemini.clave` (permisos 600; no está en `config.json`, ni en la copia ni en el `.voz`) y a la página vuelve
enmascarada (`…abcd`). El modelo se elige de la lista de la API (`GET /api/gemini/modelos`; el sugerido es el Flash
estable más nuevo); «Probar» (`POST /api/gemini/probar`) mide cuánto tarda. Si Gemini falla antes de responder (sin
internet, 429 del plan gratis, clave inválida, 15 s sin respuesta), responde la Mac y la charla avisa «Respondió la
Mac: Gemini no estaba disponible». La voz y la traducción siguen siempre en la Mac. Probado con una clave inválida.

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
  Ajustes) y quién responde en Charlar (`motor`, `gemini_modelo`). Cada dispositivo recuerda además lo último que usó.
- `data/voces/<nombre>/ref.wav` + `ref.txt`: voces guardadas (clonadas).
- Los MP3 están en `data/exportes/<id>/` (`completo.mp3` + `meta.json`): los audiolibros (se ven en su texto de la
  Biblioteca) y los textos cortos ya leídos que se guardan con «Guardar MP3» en el lector (en «Audios sueltos»).
- `data/gemini.clave`: la clave de Gemini, si se cargó (600, fuera de la copia de seguridad).
- Un mismo texto no se repite en la Biblioteca: si se trae de nuevo, se usa el que ya está (con su posición).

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
- `PUT /api/libros/{id}/ajustes` `{voz, velocidad, rapido, expresion, auto}`, `PUT /api/config` (los mismos: lectura por defecto).
- `GET /api/copia` (zip), `POST /api/copia/revisar` (multipart: archivo) → `{token, voces, charlas, libros…}`,
  `POST /api/copia/restaurar` `{token, existentes}`.
- `GET|PUT /api/gemini` (`{motor, modelo, clave, borrar_clave}`; la clave vuelve enmascarada), `GET /api/gemini/modelos`,
  `POST /api/gemini/probar`.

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
(fecha y commit, lo escribe `empaquetar.sh`); el instalador dice qué versión había y a cuál pasa,
reemplaza el programa y las dependencias, no toca `data/` (voces, Biblioteca, charlas, audios),
borra los modelos de versiones viejas que ya no se usan y reinicia el servicio (espera a que el viejo
baje antes de arrancarlo de nuevo). La versión se ve abajo del menú y al final de «Voces» (`/api/opciones` → `version`).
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