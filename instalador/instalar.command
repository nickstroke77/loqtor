#!/bin/bash
# Instala Loqtor (texto a voz) en esta Mac. Doble clic y seguir lo que dice.
# Se puede volver a correr: actualiza el programa y no toca las voces ni la Biblioteca.
set -euo pipefail

ORIGEN="$(cd "$(dirname "$0")" && pwd)"
DIR="${LOQTOR_DIR:-$HOME/Library/Application Support/Loqtor}"
PUERTO="${LOQTOR_PUERTO:-18086}"
ETIQUETA="${LOQTOR_ETIQUETA:-ar.loqtor}"
APPS="${LOQTOR_APPS:-$HOME/Applications}"
PLIST="$HOME/Library/LaunchAgents/$ETIQUETA.plist"

paso() { printf '\n\033[1;35m▸ %s\033[0m\n' "$1"; }
falla() { printf '\n\033[1;31m✗ %s\033[0m\n\n' "$1"; read -r -p "Tocá Enter para cerrar." _; exit 1; }

clear 2>/dev/null || true
NUEVA="$(cat "$ORIGEN/VERSION" 2>/dev/null || echo "?")"
ANTES=""
[ -x "$DIR/venv/bin/python" ] && ANTES="$(cat "$DIR/VERSION" 2>/dev/null || echo "anterior")"
echo "Instalador de Loqtor"
echo "===================="
if [ -n "$ANTES" ]; then
  echo "Ya está instalado (versión $ANTES). Lo actualizo a la versión $NUEVA."
  echo "Las voces, la Biblioteca y Mis audios no se tocan."
else
  echo "Versión $NUEVA. Tarda un rato (la primera vez descarga unos 18 GB). No cierres esta ventana."
fi

[ "$(uname -m)" = "arm64" ] || falla "Loqtor necesita una Mac con chip de Apple (M1 o posterior)."

paso "1 de 5 · Herramientas (Homebrew, Python y ffmpeg)"
if ! command -v brew >/dev/null 2>&1 && [ ! -x /opt/homebrew/bin/brew ]; then
  echo "Hace falta Homebrew. Te va a pedir la contraseña de la Mac (la que usás para entrar)."
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" || falla "No se pudo instalar Homebrew."
fi
eval "$(/opt/homebrew/bin/brew shellenv)"
brew list python@3.12 >/dev/null 2>&1 || brew install python@3.12 || falla "No se pudo instalar Python."
brew list ffmpeg >/dev/null 2>&1 || brew install ffmpeg || falla "No se pudo instalar ffmpeg."
PY="$(brew --prefix python@3.12)/bin/python3.12"

paso "2 de 5 · Programa"
mkdir -p "$DIR/logs" "$DIR/data"
rsync -a --delete "$ORIGEN/app/" "$DIR/app/"
cp "$ORIGEN/requirements.txt" "$DIR/"
[ -f "$ORIGEN/VERSION" ] && cp "$ORIGEN/VERSION" "$DIR/"
[ -x "$DIR/venv/bin/python" ] || "$PY" -m venv "$DIR/venv"
"$DIR/venv/bin/pip" install -q --upgrade pip
"$DIR/venv/bin/pip" install -q -r "$DIR/requirements.txt" || falla "No se pudieron instalar las dependencias."

paso "3 de 5 · Modelos de voz (lo más largo: unos 18 GB)"
if [ -z "${LOQTOR_SIN_MODELOS:-}" ]; then
  "$DIR/venv/bin/python" - <<'EOF' || falla "No se pudieron descargar los modelos. Revisá internet y volvé a correr el instalador: sigue desde donde quedó."
from huggingface_hub import snapshot_download
# Voz (calidad Normal), transcripción (voces nuevas) y el modelo de lenguaje (tono automático). Máxima y Rápida se bajan solas la primera vez que se eligen.
for m in ["mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
          "mlx-community/Qwen3-ASR-1.7B-8bit",
          "mlx-community/gemma-4-e4b-it-4bit", "mlx-community/gemma-4-12B-it-4bit"]:
    print("  ·", m.split("/")[1], flush=True)
    snapshot_download(m)

# Modelos de versiones viejas de Loqtor que ya no se usan: se borran para liberar lugar.
import shutil
from pathlib import Path
cache = Path.home() / ".cache/huggingface/hub"
for viejo in ["Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit", "Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
              "Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit", "Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit",
              "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16", "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
              "Qwen3-4B-Instruct-2507-4bit", "Qwen3-8B-4bit",
              "Qwen3-TTS-12Hz-0.6B-Base-8bit", "Qwen3-TTS-12Hz-0.6B-Base-bf16",
              "Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16", "Qwen3.5-9B-MLX-4bit", "translategemma-12b-it-4bit"]:
    d = cache / f"models--mlx-community--{viejo}"
    if d.exists():
        print("  · borro", viejo, "(ya no se usa)", flush=True)
        shutil.rmtree(d, ignore_errors=True)
# Los archivos grandes están aparte, en hub/blobs (compartidos): se borran los que ya no usa ningún modelo.
usados = {str(Path(r, f).resolve()) for m in cache.glob("models--*") for r, _, fs in __import__("os").walk(m) for f in fs}
if (cache / "blobs").is_dir():
    for b in (cache / "blobs").rglob("*"):
        # Solo los datos (nombre = hash de 64 letras); los .refs y .lock son de huggingface y se borran con su dato.
        if b.is_file() and len(b.name) == 64 and str(b.resolve()) not in usados:
            for extra in (b, b.with_name(b.name + ".refs"), b.with_name(b.name + ".lock")):
                extra.unlink(missing_ok=True)
EOF
fi

paso "4 de 5 · Arranque automático"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key><string>$ETIQUETA</string>
	<key>ProgramArguments</key>
	<array>
		<string>$DIR/venv/bin/python</string><string>-m</string><string>uvicorn</string><string>main:app</string>
		<string>--app-dir</string><string>app</string><string>--host</string><string>127.0.0.1</string>
		<string>--port</string><string>$PUERTO</string>
	</array>
	<key>WorkingDirectory</key><string>$DIR</string>
	<key>EnvironmentVariables</key>
	<dict><key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
	<key>RunAtLoad</key><true/>
	<key>KeepAlive</key><true/>
	<key>ThrottleInterval</key><integer>30</integer>
	<key>ProcessType</key><string>Interactive</string>
	<key>StandardOutPath</key><string>$DIR/logs/loqtor.log</string>
	<key>StandardErrorPath</key><string>$DIR/logs/loqtor.log</string>
</dict>
</plist>
EOF
# Al actualizar, el servicio viejo tarda un poco en bajar: se espera, y se reintenta el arranque.
launchctl bootout "gui/$(id -u)/$ETIQUETA" 2>/dev/null || true
for i in $(seq 20); do launchctl print "gui/$(id -u)/$ETIQUETA" >/dev/null 2>&1 || break; sleep 0.5; done
# Si algo sigue usando el puerto (un Loqtor viejo que no bajó, o uno arrancado a mano), el nuevo no podría
# arrancar y respondería el viejo. Se lo cierra.
VIEJOS="$(lsof -nP -t -iTCP:"$PUERTO" -sTCP:LISTEN 2>/dev/null || true)"
if [ -n "$VIEJOS" ]; then
  echo "Cierro lo que seguía usando el puerto $PUERTO (proceso $VIEJOS)."
  kill $VIEJOS 2>/dev/null || true
  for i in $(seq 20); do lsof -nP -t -iTCP:"$PUERTO" -sTCP:LISTEN >/dev/null 2>&1 || break; sleep 0.5; done
  VIEJOS="$(lsof -nP -t -iTCP:"$PUERTO" -sTCP:LISTEN 2>/dev/null || true)"
  [ -z "$VIEJOS" ] || kill -9 $VIEJOS 2>/dev/null || true
fi
for i in 1 2 3 4 5; do
  launchctl bootstrap "gui/$(id -u)" "$PLIST" 2>/dev/null && break
  [ "$i" = 5 ] && falla "No pude arrancar Loqtor. Reiniciá la Mac y volvé a correr el instalador."
  sleep 2
done

paso "5 de 5 · App «Loqtor» en Aplicaciones"
mkdir -p "$APPS"
APP="$APPS/Loqtor.app"
rm -rf "$APP"
osacompile -o "$APP" -e "
do shell script \"launchctl kickstart gui/$(id -u)/$ETIQUETA >/dev/null 2>&1 || true\"
repeat 90 times
  try
    do shell script \"curl -sf http://127.0.0.1:$PUERTO/api/opciones >/dev/null\"
    exit repeat
  end try
  delay 1
end repeat
open location \"http://127.0.0.1:$PUERTO\""
# Ícono de Loqtor. osacompile deja el ícono genérico en Assets.car y el Info.plist apunta ahí (CFBundleIconName),
# así que se saca eso y se usa AppIcon.icns, hecho con el logo en todos los tamaños (16 a 1024).
ICONO="$DIR/logo/loqtor.png"; [ -f "$ICONO" ] || ICONO="$DIR/app/iconos/icono-512.png"
T="$(mktemp -d)"; mkdir "$T/i.iconset"
for s in 16 32 128 256 512; do
  sips -z $s $s "$ICONO" --out "$T/i.iconset/icon_${s}x${s}.png" >/dev/null
  sips -z $((s*2)) $((s*2)) "$ICONO" --out "$T/i.iconset/icon_${s}x${s}@2x.png" >/dev/null
done
RES="$APP/Contents/Resources"
iconutil -c icns "$T/i.iconset" -o "$RES/AppIcon.icns"
rm -rf "$T" "$RES/Assets.car" "$RES/applet.icns"
/usr/libexec/PlistBuddy -c "Delete :CFBundleIconName" "$APP/Contents/Info.plist" 2>/dev/null || true
/usr/libexec/PlistBuddy -c "Set :CFBundleIconFile AppIcon" "$APP/Contents/Info.plist" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :CFBundleIconFile string AppIcon" "$APP/Contents/Info.plist"
codesign --force --deep -s - "$APP" 2>/dev/null || true   # se cambió la app: se vuelve a firmar (local)
touch "$APP"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP" 2>/dev/null || true

# Comprueba que responde la versión nueva (no alcanza con que responda algo).
version_viva() { curl -sf "http://127.0.0.1:$PUERTO/api/opciones" 2>/dev/null | "$DIR/venv/bin/python" -c 'import json,sys; print(json.load(sys.stdin).get("version",""))' 2>/dev/null || true; }
VIVA=""
for i in $(seq 90); do VIVA="$(version_viva)"; [ "$VIVA" = "$NUEVA" ] && break; sleep 1; done
if [ "$VIVA" != "$NUEVA" ]; then
  [ -n "$VIVA" ] && falla "Responde otra versión de Loqtor ($VIVA) en vez de la nueva ($NUEVA). Reiniciá la Mac y volvé a correr el instalador. Detalle en $DIR/logs/loqtor.log"
  falla "Loqtor no arrancó. Mirá $DIR/logs/loqtor.log"
fi

if [ -n "$ANTES" ]; then printf '\n\033[1;32m✓ Listo. Loqtor quedó actualizado a la versión %s.\033[0m\n' "$NUEVA"
else printf '\n\033[1;32m✓ Listo. Loqtor quedó instalado (versión %s).\033[0m\n' "$NUEVA"; fi
echo "Para usarlo, abrí «Loqtor» desde Aplicaciones (o con Spotlight). Se abre en el navegador."
echo "Arranca solo cada vez que prendés la Mac."
[ -n "${LOQTOR_NO_ABRIR:-}" ] || open "$APP"
[ -n "${LOQTOR_NO_ABRIR:-}" ] || read -r -p "Tocá Enter para cerrar esta ventana." _
