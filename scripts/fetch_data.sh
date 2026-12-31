#!/usr/bin/env bash
# Download only the lap, weather and results files (telemetry and audio are skipped).
set -euo pipefail
cd "$(dirname "$0")/.." && mkdir -p data/archive && cd data/archive
for y in 2021 2022 2023 2024 2025 2026; do
  [ -d "$y" ] || git clone -q --depth 1 --filter=blob:none --no-checkout "https://github.com/TracingInsights/$y.git" "$y"
  git -C "$y" ls-tree -r -z --name-only HEAD | grep -zE '/Race/([A-Z]{3}/laptimes|drivers|weather|corners|session_info)\.json$' > "$y.files"
  git -C "$y" checkout -q HEAD --pathspec-from-file="$PWD/$y.files" --pathspec-file-nul
  rm "$y.files"; echo "$y done"
done
[ -d f1db ] || git clone -q --depth 1 --filter=blob:none --sparse https://github.com/f1db/f1db.git
git -C f1db sparse-checkout set --no-cone '/src/data/drivers/*' \
  '/src/data/seasons/202[1-6]/races/*/race.yml' '/src/data/seasons/202[1-6]/races/*/race-results.yml' \
  '/src/data/seasons/202[1-6]/races/*/qualifying-results.yml'
echo "f1db done"
