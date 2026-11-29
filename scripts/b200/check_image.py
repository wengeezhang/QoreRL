"""Offline image checks on a CPU builder; never grants native GPU acceptance."""

import argparse
import hashlib
import importlib
import json
from importlib.metadata import distribution
from pathlib import Path

from experiment import MODEL, REVISION
from verify_environment import verify


def check(role):
    if verify(role, require_gpu=False):
        raise RuntimeError("Installed environment differs from the lock")
    imports = {}
    # TE registers transformer_engine_torch through its own loader. Without a
    # driver, that loader may stop before registration; a direct import would
    # then incorrectly report a missing installation. Check the built artifact
    # separately and use the supported frontend to exercise the loader.
    extension = distribution("transformer-engine-torch")
    binaries = [
        extension.locate_file(path)
        for path in extension.files or ()
        if path.name.startswith("transformer_engine_torch") and path.suffix == ".so"
    ]
    if len(binaries) != 1 or not binaries[0].is_file() or not binaries[0].stat().st_size:
        raise RuntimeError("Expected one compiled Transformer Engine PyTorch extension")
    modules = {"transformer_engine.pytorch": ("Linear", "MXFP8Quantizer")}
    modules.update(
        {"megatron.bridge": ("AutoBridge",), "megatron.core": ()}
        if role == "learner"
        else {"vllm": ("LLM", "SamplingParams")}
    )
    for name, symbols in modules.items():
        try:
            module = importlib.import_module(name)
            for symbol in symbols:
                # vLLM's top-level module is lazy; resolve the actual engine entrypoints.
                getattr(module, symbol)
        except (ImportError, OSError, RuntimeError) as exc:
            # Driver libraries are injected at GPU container startup, not during CPU builds.
            message = str(exc)
            if "libcuda.so" not in message and "Found no NVIDIA driver" not in message:
                raise
            imports[name] = {"status": "pending_gpu_driver", "reason": message}
        else:
            imports[name] = {"status": "imported"}

    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer

    snapshot = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    assert config.model_type == "qwen3" and config.num_hidden_layers > 25
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    assert tokenizer.encode("1 + 2 =")
    from qorerl.training.config import TrainConfig
    from qorerl.training.tasks import ArithmeticTask

    task = ArithmeticTask(TrainConfig(model=MODEL, model_revision=REVISION))
    assert all(type(token) is int for prompt in task.batch(1, 4, 42) for token in prompt.token_ids)
    indices = list(snapshot.glob("*.safetensors.index.json"))
    expected = set()
    for index in indices:
        expected.update(json.loads(index.read_text())["weight_map"].values())
    if not expected:
        expected = {p.name for p in snapshot.glob("*.safetensors")}
    if not expected:
        raise RuntimeError("No model weights in the offline cache")
    files = []
    for name in sorted(expected):
        path = snapshot / name
        with safe_open(path, framework="pt", device="cpu") as weights:
            if not list(weights.keys()):
                raise RuntimeError(f"Empty model shard: {name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        files.append({"name": name, "bytes": path.stat().st_size, "sha256": digest})
    report = {
        "scope": "cpu_image_readiness",
        "native_gpu_acceptance": "pending",
        "role": role,
        "model": MODEL,
        "model_revision": REVISION,
        "offline_tokenizer_config": "passed",
        "arithmetic_prompt_token_ids": "passed",
        "weights": files,
        "imports": imports,
        "compiled_extension": {"path": str(binaries[0]), "bytes": binaries[0].stat().st_size},
    }
    destination = Path("/opt/qorerl/build-evidence")
    destination.mkdir(exist_ok=True)
    (destination / f"{role}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("learner", "rollout"), required=True)
    check(parser.parse_args().role)
