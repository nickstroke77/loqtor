#!/bin/sh
# Pruebas de Loqtor: correr antes de cada commit y antes de reiniciar el servicio. Si fallan, no reiniciar.
# Unitarias (migración de datos) y de punta a punta en una instancia aparte (puerto 18096, datos de prueba).
set -e
cd "$(dirname "$0")/.."
echo "Unitarias:"
for t in tests/test_*.py; do venv/bin/python "$t"; done
echo "De punta a punta:"
venv/bin/python tests/probar.py
