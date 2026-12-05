#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/lib/environment.sh"
crumb_clean_env
app="${1:?app name required}"
case "$app" in text-removal|background-removal|background-blur) ;; *) echo "Unknown app: $app" >&2; exit 2;; esac
: "${SL_CACHE_DIR:?SL_CACHE_DIR required}" "${SL_JOB_DIR:?SL_JOB_DIR required}"
base="$(crumb_base_python)"
index="${PODCRUMBS_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
export PODCRUMBS_PYTHON_BIN="$base" PODCRUMBS_TORCH_INDEX_URL="$index"
app_dir="$ROOT/apps/$app"
key="$("$base" -I - "$app_dir" "$ROOT/lib/environment.sh" "$index" <<'PY'
import hashlib, pathlib, platform, sys, sysconfig
h = hashlib.sha256()
for item in ("podcrumbs-env-v1", sys.version, str(pathlib.Path(sys.executable).resolve()), platform.machine(), str(platform.libc_ver()), str(sysconfig.get_platform()), sys.argv[3]):
    h.update(item.encode() + b'\0')
for p in (pathlib.Path(sys.argv[1])/"requirements.txt", pathlib.Path(sys.argv[1])/"bootstrap.sh", pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[2]).parent.parent/"bin/ensure-env.sh"):
    h.update(p.read_bytes() + b'\0')
print(h.hexdigest()[:24])
PY
)"
parent="$SL_CACHE_DIR/podcrumbs/envs/$app"
target="$parent/$key"
mkdir -p "$parent" "$SL_CACHE_DIR/pip"
# Install at the final path: venv scripts embed absolute interpreter paths.
exec 9>"$parent/$key.lock"
flock 9
if [[ -f "$target/.complete" ]] && crumb_verify_venv "$target"; then
  echo "[podcrumbs] warm environment: $target"
else
  echo "[podcrumbs] cold environment: $target"
  # Only discard an incomplete fingerprint-specific environment, never the
  # previous unversioned cache or another application's environment.
  rm -rf -- "$target"
  (cd "$app_dir"; VENV="$target" bash ./bootstrap.sh)
  crumb_verify_venv "$target"
  "$target/bin/python" -I -m pip check
  "$target/bin/python" -I -m pip freeze > "$target/packages.txt"
  printf '%s\n' "$key" > "$target/.complete"
fi
printf '%s\n' "$target/bin/python" > "$SL_JOB_DIR/podcrumbs-python"
"$base" -I - "$target" "$index" "$SL_JOB_DIR/podcrumbs-environment.json" <<'PY'
import json, pathlib, sys
target = pathlib.Path(sys.argv[1])
data = {"schema": 1, "venv": str(target), "fingerprint": target.name,
        "base_python": sys.executable, "python_version": sys.version,
        "torch_index": sys.argv[2], "packages": (target/"packages.txt").read_text().splitlines()}
pathlib.Path(sys.argv[3]).write_text(json.dumps(data, indent=2) + "\n")
PY
