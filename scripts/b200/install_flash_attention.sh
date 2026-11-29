#!/usr/bin/env bash
# Add the exact verl FlashAttention wheel to an existing pinned learner environment.
set -euo pipefail
repo_dir=$(cd "$(dirname "$0")/../.." && pwd)
python_bin=${1:-/opt/qorerl/envs/learner/bin/python}
uv_bin=${UV_BIN:-/opt/bootstrap/bin/uv}
"$python_bin" - <<'PY'
import importlib.metadata as m
import platform
import torch
assert platform.system() == "Linux" and platform.machine() == "x86_64"
assert platform.python_version_tuple()[:2] == ("3", "12")
assert m.version("torch").split("+")[0] == "2.13.0" and torch.version.cuda == "13.0"
assert m.version("transformer-engine") == "2.18.0"
try:
    m.version("flash-attn-4")
except m.PackageNotFoundError:
    pass
else:
    raise RuntimeError("Remove the experimental FA4 overlay first: it overlaps flash_attn package files")
PY
"$uv_bin" pip install --python "$python_bin" --no-deps --require-hashes \
    -r "$repo_dir/environments/b200/flash-attn-verl.txt"
"$uv_bin" pip check --python "$python_bin"
"$python_bin" - <<'PY'
from importlib.metadata import version
import torch
import flash_attn
import transformer_engine.pytorch
print({name: version(name) for name in ("torch", "transformer-engine", "flash-attn")})
print({"cuda": torch.version.cuda, "flash_attn_module": flash_attn.__file__})
PY
