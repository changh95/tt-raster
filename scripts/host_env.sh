#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Per-host device settings shared by scripts/*.sh.
#
# Overrides (environment, or an optional local file $TT_RASTER_HOST_ENV / ~/.config/tt-raster/host.env):
#   TT_RASTER_ALLOWED_NODES  comma/range list of permitted /dev/tenstorrent/<id> nodes (e.g. "0", "0-3", "0-7");
#                            unset -> auto-detect all present /dev/tenstorrent/[0-9]* nodes on this host.
#   TT_RASTER_NODE           default single-chip node (default: first allowed node).
#   TT_RASTER_MC_NODES       comma list of nodes for multi-chip tests (default: all allowed nodes).
#   TT_RASTER_MC_CHIPS       comma list of chip counts for multi-chip tests (default: powers of 2 up to count, plus count).
#   TT_RASTER_POOL           default pool for test_pool.sh (default: first two allowed nodes, or the single node on 1-chip hosts).
#   TT_RASTER_PYTHON         Python interpreter for tests (default: ~/experiments/venv-newton/bin/python if present, else python3).
#   TT_RASTER_TTSMI          tt-smi executable (default: working tt-smi on PATH, else ~/.tenstorrent-venv/bin/tt-smi).

_ttr_host_env="${TT_RASTER_HOST_ENV:-${XDG_CONFIG_HOME:-$HOME/.config}/tt-raster/host.env}"
if [[ -f "$_ttr_host_env" ]]; then
    # shellcheck disable=SC1090
    source "$_ttr_host_env"
fi

# Expand a comma/range list like "0-3,6" into space-separated integers.
ttr_expand_nodes() {
    local spec="$1" tok lo hi i
    local -a out=()
    IFS=',' read -ra _toks <<<"$spec"
    for tok in "${_toks[@]}"; do
        [[ -n "$tok" ]] || continue
        if [[ "$tok" =~ ^([0-9]+)-([0-9]+)$ ]]; then
            lo="${BASH_REMATCH[1]}"
            hi="${BASH_REMATCH[2]}"
            for ((i = lo; i <= hi; i++)); do out+=("$i"); done
        elif [[ "$tok" =~ ^[0-9]+$ ]]; then
            out+=("$tok")
        else
            echo "host_env: invalid node token '$tok'" >&2
            return 2
        fi
    done
    printf '%s\n' "${out[*]}"
}

_ttr_detect_nodes() {
    if [[ -n "${TT_RASTER_ALLOWED_NODES:-}" ]]; then
        ttr_expand_nodes "$TT_RASTER_ALLOWED_NODES"
        return
    fi
    local -a found=()
    local p base
    for p in /dev/tenstorrent/[0-9]*; do
        [[ -e "$p" ]] || continue
        base="${p##*/}"
        [[ "$base" =~ ^[0-9]+$ ]] && found+=("$base")
    done
    if (( ${#found[@]} > 0 )); then
        printf '%s\n' "${found[@]}" | sort -n | tr '\n' ' ' | sed 's/ $//'
        echo
    fi
}

_ttr_allowed_list="$(_ttr_detect_nodes)"
read -ra TT_RASTER_ALLOWED_ARRAY <<<"$_ttr_allowed_list"
TT_RASTER_NUM_CHIPS="${#TT_RASTER_ALLOWED_ARRAY[@]}"
TT_RASTER_DETECTED_NODES="$(IFS=,; echo "${TT_RASTER_ALLOWED_ARRAY[*]}")"
TT_RASTER_DEFAULT_NODE="${TT_RASTER_ALLOWED_ARRAY[0]:-0}"

# Build default chip-count sweep (e.g. 1 -> "1"; 4 -> "1,2,4"; 8 -> "1,2,4,8").
_ttr_mc_chips() {
    local n="$1" k=1
    local -a cs=()
    if (( n <= 1 )); then echo "1"; return; fi
    while (( k <= n )); do
        cs+=("$k")
        k=$((k * 2))
    done
    if (( cs[${#cs[@]}-1] != n )); then cs+=("$n"); fi
    (IFS=,; echo "${cs[*]}")
}
TT_RASTER_DEFAULT_MC_CHIPS="$(_ttr_mc_chips "${TT_RASTER_NUM_CHIPS:-1}")"

if (( TT_RASTER_NUM_CHIPS >= 2 )); then
    TT_RASTER_DEFAULT_POOL="${TT_RASTER_ALLOWED_ARRAY[0]},${TT_RASTER_ALLOWED_ARRAY[1]}"
else
    TT_RASTER_DEFAULT_POOL="${TT_RASTER_DEFAULT_NODE}"
fi

# Verify every node in a comma/range spec is allowed on this host.
ttr_check_nodes() {
    local spec="$1" expanded n a ok
    expanded="$(ttr_expand_nodes "$spec")" || return 2
    [[ -n "$expanded" ]] || { echo "host_env: empty node list" >&2; return 2; }
    for n in $expanded; do
        if (( ${#TT_RASTER_ALLOWED_ARRAY[@]} == 0 )); then
            echo "host_env: no Tenstorrent device nodes found on this host (requested node '$n')" >&2
            return 2
        fi
        ok=0
        for a in "${TT_RASTER_ALLOWED_ARRAY[@]}"; do
            [[ "$n" == "$a" ]] && { ok=1; break; }
        done
        if (( ok == 0 )); then
            echo "host_env: node '$n' is not among the allowed nodes on this host (${TT_RASTER_DETECTED_NODES})" >&2
            return 2
        fi
    done
}

if [[ -z "${TT_RASTER_PYTHON:-}" ]]; then
    if [[ -x "$HOME/experiments/venv-newton/bin/python" ]]; then
        TT_RASTER_PYTHON="$HOME/experiments/venv-newton/bin/python"
    else
        TT_RASTER_PYTHON="$(command -v python3)"
    fi
fi

if [[ -z "${TT_RASTER_TTSMI:-}" ]]; then
    if command -v tt-smi >/dev/null 2>&1 && tt-smi --help >/dev/null 2>&1; then
        TT_RASTER_TTSMI="$(command -v tt-smi)"
    elif [[ -x "$HOME/.tenstorrent-venv/bin/tt-smi" ]]; then
        TT_RASTER_TTSMI="$HOME/.tenstorrent-venv/bin/tt-smi"
    else
        TT_RASTER_TTSMI="tt-smi"
    fi
fi
