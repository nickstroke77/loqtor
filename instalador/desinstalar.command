#!/bin/bash
# Saca Loqtor de esta Mac. Pregunta antes de borrar las voces y la Biblioteca.
DIR="${LOQTOR_DIR:-$HOME/Library/Application Support/Loqtor}"
ETIQUETA="${LOQTOR_ETIQUETA:-ar.loqtor}"
APPS="${LOQTOR_APPS:-$HOME/Applications}"
launchctl bootout "gui/$(id -u)/$ETIQUETA" 2>/dev/null
rm -f "$HOME/Library/LaunchAgents/$ETIQUETA.plist"
rm -rf "$APPS/Loqtor.app" "$DIR/app" "$DIR/venv" "$DIR/logs" "$DIR/tmp" "$DIR/requirements.txt"
read -r -p "¿Borrar también tus voces, la Biblioteca y Mis audios? (s/N) " r
[ "$r" = "s" ] && rm -rf "$DIR"
echo "Los modelos (unos 16 GB) quedan en ~/.cache/huggingface. Para liberar ese lugar, borrá esa carpeta."
echo "Listo, Loqtor se quitó."
read -r -p "Tocá Enter para cerrar." _
