#!/bin/bash
# Linux NVIDIA runtime; may be prepared on a CPU machine with shared storage.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../../.." && pwd)
big=${POINT_E_HOME:-"$root/.point-e"}
uv=${UV_BIN:-uv}
mkdir -p "$big/weights" "$big/tmp"
export UV_CACHE_DIR="$big/uv-cache" UV_PYTHON_INSTALL_DIR="$big/python" TMPDIR="$big/tmp"
source_checkout() {
    if [[ ! -d "$big/$1/.git" ]]; then
        git clone "$2" "$big/$1"
        git -C "$big/$1" checkout --detach "$3"
    fi
    test "$(git -C "$big/$1" rev-parse HEAD)" = "$3"
}
source_checkout point-e https://github.com/openai/point-e.git fc8a607c08a3ea804cc82bf1ef8628f88a3a5d2f
source_checkout CLIP https://github.com/openai/CLIP.git d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
if [[ ! -x "$big/env/bin/python" ]]; then
    "$uv" python install 3.10 --no-bin
    "$uv" venv --managed-python --python 3.10 "$big/env"
fi
"$uv" pip install --python "$big/env/bin/python" --index-url https://pypi.org/simple -r "$root/scripts/hw4/point_e/environment.txt"
cd "$big/weights"
while read -r hash file; do
    if [[ ! -f "$file" ]]; then
        path="main/point-e/$file"
        if [[ "$file" == ViT-L-14.pt ]]; then path="clip/models/$hash/$file"; fi
        curl -fLsS --retry 3 "https://openaipublic.blob.core.windows.net/$path" -o "$file.partial"
        echo "$hash  $file.partial" | sha256sum --check -
        mv "$file.partial" "$file"
    fi
    echo "$hash  $file" | sha256sum --check -
done < "$root/scripts/hw4/point_e/weights.sha256"

