#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
source "$ROOT/../../lib/environment.sh"
crumb_clean_env
base="$(crumb_base_python)"
target="${VENV:-$ROOT/.venv}"
[[ "$target" = /* ]] || target="$ROOT/$target"
index="${PODCRUMBS_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
crumb_create_venv "$target" "$base"
py="$target/bin/python"
crumb_install_base "$py" "$index"
crumb_install_requirements "$py" -r requirements.txt
mkdir -p vendor models
if [[ ! -d vendor/FBCNN/.git ]]; then
  git clone --depth 1 https://github.com/jiaxi-jiang/FBCNN.git vendor/FBCNN
fi

echo "Environment ready: $target"
