#!/usr/bin/env bash
# Source the site's BiSheng toolchain without forwarding wrapper arguments.
pac_load_hpckit() {
    local setup="${HPCKIT_SET_VARS:-${HPCKIT_ROOT:-$HOME/HPCKit/latest}/setvars.sh}"
    [[ -f "$setup" ]] || { echo "Set HPCKIT_SET_VARS to the full path of setvars.sh" >&2; return 2; }
    local root
    root="$(cd -- "$(dirname -- "$setup")" && pwd -P)"
    export HPCKIT_ROOT="${HPCKIT_ROOT:-$root}"
    local flags="$-" rc
    set +eu
    source "$setup"
    rc=$?
    [[ $flags != *u* ]] || set -u
    [[ $flags != *e* ]] || set -e
    return "$rc"
}
pac_load_hpckit
