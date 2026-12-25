#!/usr/bin/env bash
# Install the Linux release and raw weights. No root privileges required.
set -euo pipefail
export LC_ALL=C

die() { printf 'extensa: %s\n' "$*" >&2; exit 1; }
usage() {
    cat <<'HELP'
Usage: ./install.sh [--preset coding]
Installs ~/.local/bin/extensa and the base model under ~/.local/share/extensa.
Override the model directory with EXTENSA_MODEL_DIR and tag with EXTENSA_TAG.
The coding preset adds the Extensa LoRA and matched DFlash2 drafter.
Set EXTENSA_LORA_REPO to the published owner/Qwen4-35B-A3B-Extensa ID.
Override the base and drafter with EXTENSA_BASE_REPO and EXTENSA_DRAFT_REPO.
HELP
}

coding=0
if [[ $# == 1 && $1 == --help ]]; then
    usage
    exit 0
elif [[ $# == 2 && $1 == --preset && $2 == coding ]]; then
    coding=1
elif (( $# )); then
    usage >&2
    exit 2
fi

base=${EXTENSA_BASE_REPO:-RadixArk/Qwen4-35B-A3B-NVFP4}
draft=${EXTENSA_DRAFT_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}
lora=${EXTENSA_LORA_REPO:-}
if (( coding )) && [[ -z $lora ]]; then
    die 'Set EXTENSA_LORA_REPO to the published owner/Qwen4-35B-A3B-Extensa ID (owner is a placeholder).'
fi

[[ $(uname -sm) == 'Linux x86_64' ]] || die 'Prebuilt releases require Linux x86_64.'
for tool in nvidia-smi getconf awk df curl tar gzip sha256sum mv hf; do
    command -v "$tool" >/dev/null || die "Missing $tool. Install it first (hf comes from huggingface_hub)."
done
glibc=$(getconf GNU_LIBC_VERSION) || die 'Requires glibc 2.39 or newer.'
if ! [[ $glibc =~ ^glibc\ ([0-9]+)\.([0-9]+) ]] ||
    ! (( BASH_REMATCH[1] > 2 || (BASH_REMATCH[1] == 2 && BASH_REMATCH[2] >= 39) )); then
    die "Found $glibc. Requires glibc 2.39 or newer."
fi
flags=$(awk '/^flags/ {print; exit}' /proc/cpuinfo)
for feature in avx2 fma f16c; do
    [[ " $flags " == *" $feature "* ]] || die "CPU lacks $feature."
done

gpu=$(nvidia-smi -i 0 --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits) ||
    die 'Cannot query GPU 0. Check the NVIDIA driver.'
IFS=, read -r name cap vram driver <<< "$gpu"
cap=${cap// /}
vram=${vram// /}
driver=${driver// /}
printf '%s, compute %s, %s MiB VRAM, driver %s\n' "$name" "$cap" "$vram" "$driver"
case $cap in
    8.9) arch=89; minimum=570 ;;
    12.0) arch=120a; minimum=580 ;;
    *) die "No release for compute $cap. Build from source." ;;
esac
if ! [[ ${driver%%.*} =~ ^[0-9]+$ ]] || (( ${driver%%.*} < minimum )); then
    die "sm_$arch requires NVIDIA driver $minimum or newer."
fi
# Allow for memory reserved by firmware and the driver on 8 GB / 16 GB systems.
if ! [[ $vram =~ ^[0-9]+$ ]] || (( vram < 7600 )); then
    die 'Requires an 8 GB GPU or larger.'
fi
ram=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
(( ram >= 15000000 )) || die 'Requires at least 16 GB system RAM.'

bin=$HOME/.local/bin
models=${EXTENSA_MODEL_DIR:-$HOME/.local/share/extensa}
mkdir -p "$bin" "$models"
models=$(cd "$models" && pwd -P)
free_kb=$(df -Pk "$models" | awk 'NR == 2 {print $4}')
printf '%s MiB RAM, %s MiB free in %s, %s\n' "$((ram / 1024))" "$((free_kb / 1024))" "$models" "$glibc"
(( free_kb * 1024 >= 55000000000 )) || die "Free at least 55 GB in $models for weights and cache."

pkg=extensa-linux-x86_64-sm_$arch
url=https://github.com/dialectmaterial/extensa/releases/download/${EXTENSA_TAG:-v1.0.0}
tmp=$(mktemp -d "$bin/.extensa.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
(
    cd "$tmp"
    for file in "$pkg.tar.gz.sha256" "$pkg.tar.gz"; do
        curl -fsSL --proto '=https' --retry 2 -o "$file" "$url/$file"
    done
    read -r digest _ < "$pkg.tar.gz.sha256"
    [[ $digest =~ ^[[:xdigit:]]{64}$ ]] || die 'Invalid SHA-256 file.'
    printf '%s  %s\n' "$digest" "$pkg.tar.gz" | sha256sum -c - || die 'Release checksum mismatch.'
    tar -xzf "$pkg.tar.gz" "$pkg/extensa"
    # Let the dynamic loader check the actual release, including RPATH and LD_LIBRARY_PATH.
    LD_BIND_NOW=1 "./$pkg/extensa" --version ||
        die 'Check the library error above. Install liburing2, libpcre2-8-0 and matching CUDA runtime and cuBLAS.'
)
mv -fT "$tmp/$pkg/extensa" "$bin/extensa"

serve=("$bin/extensa" serve "$models/base")
if (( ram < 30000000 )); then serve+=(--expert-store mmap); fi
if (( coding )); then
    hf download "$lora" --local-dir "$models/lora"
    hf download "$draft" --local-dir "$models/dflash2"
    serve+=(--lora "$models/lora" --dflash "$models/dflash2")
fi
hf download "$base" --local-dir "$models/base"
printf '%q' "${serve[0]}"
printf ' %q' "${serve[@]:1}"
printf '\n%q setup claude-code --apply\n' "$bin/extensa"
