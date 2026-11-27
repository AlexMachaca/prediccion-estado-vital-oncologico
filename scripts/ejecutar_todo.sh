#!/usr/bin/env bash
# Ejecuta los cuadernos 12 a 22 en orden (requiere los datos en data/processed/).
# Uso: scripts/ejecutar_todo.sh [desde]   p. ej. scripts/ejecutar_todo.sh 17
set -euo pipefail
cd "$(dirname "$0")/.."

DESDE="${1:-12}"
for archivo in notebooks/[0-9][0-9]_*.ipynb; do
    n=$(basename "$archivo" | cut -c1-2)
    [ "$((10#$n))" -lt "$((10#$DESDE))" ] && continue
    echo ">> $(basename "$archivo")"
    uv run jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 "$archivo"
done
echo "Listo: resultados en outputs/"
