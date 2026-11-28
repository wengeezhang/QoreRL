#!/usr/bin/env bash
# CUDA 13.0.2 devel / Ubuntu 24.04 / x86_64. Prefer the accompanying Dockerfile.
set -euo pipefail
repo_dir=$(cd "$(dirname "$0")/../.." && pwd)
env_root=${1:-/opt/qorerl/envs}
role_selection=${2:-all}
case "$role_selection" in
    all) roles=(learner rollout) ;;
    learner|rollout) roles=("$role_selection") ;;
    *) echo 'Role must be all, learner or rollout' >&2; exit 1 ;;
esac
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'Requires Linux x86_64' >&2; exit 1; }
[[ $(uv --version) == 'uv 0.12.3'* ]] || { echo 'Requires uv 0.12.3' >&2; exit 1; }
nvcc --version | grep -q 'release 13.0' || { echo 'Requires CUDA 13.0 development toolkit' >&2; exit 1; }
for role in "${roles[@]}"; do
    [[ ! -e "$env_root/$role" ]] || { echo "Refusing to overwrite $env_root/$role" >&2; exit 1; }
done
mkdir -p "$env_root"
uv python install 3.12.13
export NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS=100 FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE
# The CUDA devel image has toolkit headers, while cuDNN/NCCL come from pinned wheels.
# TE otherwise assumes every CUDA dependency is installed under CUDA_HOME.
export NVTE_BUILD_USE_NVIDIA_WHEELS=1 NVTE_PYTORCH_FORCE_BUILD=TRUE
export MAX_JOBS=${MAX_JOBS:-4} NVCC_THREADS=${NVCC_THREADS:-2}
for role in "${roles[@]}"; do
    uv venv --python 3.12.13 --managed-python "$env_root/$role"
    python_bin="$env_root/$role/bin/python"
    export PATH="$env_root/$role/bin:$PATH"
    "$python_bin" "$repo_dir/scripts/b200/split_lock.py" \
        "$repo_dir/environments/b200/$role.txt" "$env_root/locks/$role"
    for part in tools packages extensions; do
        # No resolver upgrades; source builds use the already installed, pinned PyTorch.
        uv pip install --python "$python_bin" --no-deps --require-hashes --no-build-isolation \
            -r "$env_root/locks/$role/$part.txt"
    done
    uv pip check --python "$python_bin"
    uv pip freeze --python "$python_bin" > "$env_root/$role-freeze.txt"
done
nvcc --version > "$env_root/nvcc.txt"
sha256sum "$repo_dir"/environments/b200/*.txt > "$env_root/lock-sha256.txt"
echo "Installed pinned environments at $env_root; native GPU validation is still required."
