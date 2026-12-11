#!/bin/sh
# Arma dist/Loqtor.zip para instalar Loqtor en otra Mac (sin datos ni voces de esta).
set -e
cd "$(dirname "$0")/.."
rm -rf dist/Loqtor dist/Loqtor.zip
mkdir -p dist/Loqtor
git archive HEAD app requirements.txt | tar -x -C dist/Loqtor
cp instalador/instalar.command instalador/desinstalar.command instalador/Leeme.txt dist/Loqtor/
chmod +x dist/Loqtor/*.command
(cd dist && zip -qry Loqtor.zip Loqtor)
rm -rf dist/Loqtor
ls -lh dist/Loqtor.zip
