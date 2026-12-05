# sl:name bg-remove
# sl:description Compare high-quality background removal and matting methods
# sl:app background-removal
# sl:input 1
# sl:output 2
# sl:setup-version 4
# sl:memcheck
# sl:environment isolated

_podcrumbs_prepare_repo() {
  local root="$SL_CACHE_DIR/podcrumbs"
  local repo="$root/repo"
  local ref="${PODCRUMBS_REF:-agent/initial-app-catalog}"
  mkdir -p "$root/envs" "$SL_CACHE_DIR/huggingface"
  if [[ ! -d "$repo/.git" ]]; then
    git clone --quiet --depth 1 --no-tags https://github.com/markwelshboy/podcrumbs.git "$repo" || return $?
  fi
  git -C "$repo" fetch --quiet --depth 1 --no-tags origin "$ref" || return $?
  git -C "$repo" checkout --quiet --detach FETCH_HEAD
}

sl_prepare() {
  _podcrumbs_prepare_repo || return $?
  local repo="$SL_CACHE_DIR/podcrumbs/repo"
  bash "$repo/bin/ensure-env.sh" background-removal
}

sl_run() (
  local repo="$SL_CACHE_DIR/podcrumbs/repo"
  local app="$repo/apps/background-removal"
  local py
  source "$repo/lib/environment.sh" || return $?
  crumb_clean_env
  py="$(cat "$SL_JOB_DIR/podcrumbs-python")" || return $?
  crumb_verify_venv "$(dirname "$(dirname "$py")")" || return $?
  export HF_HOME="$SL_CACHE_DIR/huggingface"
  export VIRTUAL_ENV="$(dirname "$(dirname "$py")")"
  export PATH="$VIRTUAL_ENV/bin:$PATH"
  cd "$app" || return $?
  "$py" run.py "$SL_ARG_1" "$SL_ARG_2" "${SL_EXTRA_ARGS[@]}"
)
