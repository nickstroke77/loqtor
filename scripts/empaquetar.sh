#!/bin/sh
# Arma dist/Loqtor-<fecha>-<commit>.zip para instalar Loqtor en otra Mac (sin datos ni voces de esta), con lo
# último commiteado. El nombre lleva la versión: si en Descargas quedó un instalador viejo, no se confunden
# (Safari descomprime solo y a una carpeta repetida le pone «Loqtor 2»).
set -e
cd "$(dirname "$0")/.."
NOMBRE="Loqtor-$(git log -1 --format=%cd-%h --date=format:%Y%m%d-%H%M)"
rm -rf dist
mkdir -p "dist/$NOMBRE"
git archive HEAD app logo/loqtor.png requirements.txt | tar -x -C "dist/$NOMBRE"
git log -1 --format="%cd (%h)" --date=format:"%Y-%m-%d %H:%M" > "dist/$NOMBRE/VERSION"
cp instalador/instalar.command instalador/desinstalar.command instalador/Leeme.txt "dist/$NOMBRE/"
chmod +x "dist/$NOMBRE/"*.command
(cd dist && zip -qry "$NOMBRE.zip" "$NOMBRE")
rm -rf "dist/$NOMBRE"
echo "dist/$NOMBRE.zip"
