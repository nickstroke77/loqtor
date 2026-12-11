# Voz (tts.npx.ar)

Texto a voz con **Qwen3-TTS** (Alibaba, Apache 2.0) corriendo **nativo en la Mac mini** con
[mlx-audio](https://github.com/Blaizzy/mlx-audio), para usar el chip M4. Solo por Tailscale.

```
iPhone / navegador en la tailnet
  → https://tts.npx.ar (Caddy, ver ~/Services/caddy/LEEME.md)
  → 127.0.0.1:18086 (uvicorn, LaunchAgent ar.npx.tts)
  → mlx-audio + modelo Qwen3-TTS
```

## Tres tipos de voz

| En la web | Modelo | Qué hace |
|---|---|---|
| Descripta | `Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16` | Inventa una voz a partir de una descripción en texto |
| De fábrica | `…1.7B-CustomVoice-bf16` (o `0.6B`, más rápido) | 9 voces fijas (ryan, aiden, vivian…) + instrucción de tono |
| Guardadas | `…1.7B-Base-bf16` | Voces fijas: copia una voz de un audio de 5 a 15 s + su transcripción |

- Todo en español (`lang_code="spanish"`). Las voces de fábrica son chinas/inglesas: hablan
  español con algo de acento. La "Descripta" con acento rioplatense suena mejor.
- Velocidad en el M4: unos 1,3 s de cómputo por segundo de audio con 1.7B. La primera
  vez después de un rato carga el modelo (~10 s).
- Hay un solo modelo de voz en memoria (≈4 GB), más el de lenguaje del tono automático. Si no se usa por 15 min, se descarga solo.
- Los modelos están en `~/.cache/huggingface/hub/` (fuera del backup: se vuelven a bajar).
  El LaunchAgent corre con `HF_HUB_OFFLINE=1`; para bajar uno nuevo:
  `venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('mlx-community/…')"`.

La voz "Descripta" cambia un poco en cada generación. Para dejarla fija: generar una frase
corta, y si gusta, **Guardar esta voz**. Ese audio queda como referencia en "Guardadas" (se
clona con el modelo Base) y suena igual en todos los textos. Se puede marcar como
predeterminada para el Atajo.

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

## Datos

- `data/config.json`: voz predeterminada (la que usa el Atajo). Se cambia desde la web con
  "Usar como predeterminada".
- `data/voces/<nombre>/ref.wav` + `ref.txt`: voces guardadas (clonadas).
- `data/audios/<id>.m4a` + `.json`: "Mis audios", los que se guardaron con "Guardar audio" para
  volver a escucharlos sin generarlos de nuevo.

## API

- `POST /api/tts` JSON `{texto, modo?: diseno|preset|clon, voz?, tono?, rapido?, formato?: m4a|wav}`
  → audio m4a. Sin `modo` usa la predeterminada.
- `GET /api/opciones`, `POST /api/default`, `POST /api/voces` (multipart: nombre, texto, audio),
  `DELETE /api/voces/{nombre}`, `GET|POST /api/audios`, `GET|DELETE /api/audios/{id}`.
- `GET /atajo`: baja el Atajo de iOS.

## Atajo de iOS "Leer en voz"

`atajo/Leer en voz.shortcut`, firmado con `shortcuts sign -m people-who-know-me` (el modo
`anyone` da error 500 de Apple). Se instala abriendo https://tts.npx.ar/atajo en Safari del
iPhone. Recibe texto desde Compartir (o lo pide si se corre solo), lo manda a `/api/tts` y
muestra el audio en Vista rápida (reproducir, guardar, compartir).

## Operación

- LaunchAgent: copia en `ar.npx.tts.plist` (la que vale es la de `~/Library/LaunchAgents/`).
- Logs: `logs/tts.log`.
- Reiniciar: `launchctl kickstart -k gui/$(id -u)/ar.npx.tts`.
- Actualizar mlx-audio: `venv/bin/pip install -U mlx-audio` y reiniciar.
- Quitar: `launchctl bootout gui/$(id -u)/ar.npx.tts`, borrar el plist, esta carpeta, los
  modelos `models--mlx-community--Qwen3-TTS-*` del cache, el bloque en el Caddyfile y el
  registro A `tts` en Cloudflare.
