#!/usr/bin/env bash
# Shared, explicit Python environment policy. This is dependency isolation,
# not a security sandbox. Never source the host or application venv activation.
crumb_clean_env() {
  local key
  for key in $(compgen -v); do
    case "$key" in
      PIP_*|PYTHON*|UV_*|CONDA_*|_CE_*|VIRTUAL_ENV|VIRTUAL_ENV_PROMPT) unset "$key" 2>/dev/null || true ;;
    esac
  done
  export PATH=/usr/local/bin:/usr/bin:/bin:/usr/local/sbin:/usr/sbin:/sbin
  export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PIP_CONFIG_FILE=/dev/null
  # Keep standard NVIDIA driver paths, not arbitrary host torch/CUDA libraries.
  export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
  unset LD_PRELOAD LD_AUDIT
  if [[ -n "${SL_CACHE_DIR:-}" ]]; then
    export PIP_CACHE_DIR="$SL_CACHE_DIR/pip"
  fi
}

crumb_base_python() {
  local candidate
  for candidate in "${PODCRUMBS_PYTHON_BIN:-/usr/bin/python3}" /usr/local/bin/python3; do
    [[ "$candidate" = /* && -x "$candidate" ]] || continue
    if "$candidate" -I -c 'import sys, venv; assert sys.prefix == sys.base_prefix and sys.version_info >= (3, 10)' >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  echo "No compatible base Python (3.10+ with venv) found; set PODCRUMBS_PYTHON_BIN to an absolute system interpreter." >&2
  return 1
}

crumb_verify_venv() {
  local target="$1"
  [[ -f "$target/pyvenv.cfg" && -x "$target/bin/python" ]] || return 1
  grep -Eiq '^include-system-site-packages[[:space:]]*=[[:space:]]*false[[:space:]]*$' "$target/pyvenv.cfg" || return 1
  "$target/bin/python" -I -c 'import sys, pathlib; assert sys.prefix != sys.base_prefix and pathlib.Path(sys.prefix).resolve() == pathlib.Path(sys.argv[1]).resolve()' "$target"
}

crumb_create_venv() {
  local target="$1" base="$2"
  if [[ -e "$target" ]]; then
    crumb_verify_venv "$target" || { echo "Refusing existing non-isolated environment: $target" >&2; return 1; }
  else
    "$base" -I -m venv "$target"
  fi
  crumb_verify_venv "$target"
}

crumb_install_base() {
  local py="$1" index="$2"
  "$py" -I -m pip install --upgrade pip wheel setuptools
  "$py" -I -m pip install torch torchvision --index-url "$index"
  "$py" -I -c 'import torch; assert torch.version.cuda, "CPU-only torch installed"; print("Torch:", torch.__version__, "CUDA:", torch.version.cuda)'
  "$py" -I -m pip freeze | grep -E '^(torch|torchvision)==' > "$(dirname "$py")/../podcrumbs-torch.constraints"
}

crumb_install_requirements() {
  local py="$1"
  shift
  "$py" -I -m pip install -c "$(dirname "$py")/../podcrumbs-torch.constraints" "$@"
}
