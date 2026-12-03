"""Engine-independent data contracts and rollout identity validation.

Transported tensors currently live on CPU. Device-side padding and masking belong
to batching.py; rewards and advantages belong to the task and algorithm modules.
"""

import atexit
import io
import math
import os
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

_MMAP_MIN_BYTES = 64 * 1024 * 1024
_RAW_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}
_DTYPE_NAMES = {dtype: name for name, dtype in _RAW_DTYPES.items()}
_CREATED_MMAP_PATHS: set[str] = set()


def _cleanup_all_mmap_paths():
    for path in list(_CREATED_MMAP_PATHS):
        try:
            os.unlink(path)
        except OSError:
            pass
        _CREATED_MMAP_PATHS.discard(path)


atexit.register(_cleanup_all_mmap_paths)


@dataclass(frozen=True)
class PolicyVersion:
    """Published policy identity, not an optimizer-step count or a content hash."""

    weight_version: int
    recipe_id: str

    def __post_init__(self):
        if type(self.weight_version) is not int or self.weight_version < 0:
            raise ValueError("weight_version must be a nonnegative integer")
        if not isinstance(self.recipe_id, str) or not self.recipe_id:
            raise ValueError("recipe_id must be a nonempty string")

    @classmethod
    def from_dict(cls, value: Mapping):
        """Read current metadata and the original {weights, recipe} checkpoint fields."""
        if set(value) == {"weight_version", "recipe_id"}:
            return cls(value["weight_version"], value["recipe_id"])
        if set(value) == {"weights", "recipe"}:
            return cls(value["weights"], value["recipe"])
        raise ValueError("Invalid or ambiguous policy-version fields")


@dataclass(frozen=True)
class Prompt:
    group_id: int
    token_ids: tuple[int, ...]
    answer: str


@dataclass(frozen=True)
class Trajectory:
    group_id: int
    sample_id: int
    prompt_ids: tuple[int, ...]
    response_ids: tuple[int, ...]
    behavior_log_probs: tuple[float, ...]
    text: str
    finish_reason: str
    policy_version: PolicyVersion

    def validate(self):
        if not self.prompt_ids or not self.response_ids:
            raise ValueError("Empty prompt/response cannot enter training")
        if len(self.response_ids) != len(self.behavior_log_probs):
            raise ValueError("Every generated token, including EOS, needs its behavior log probability")
        if any(not math.isfinite(p) or p > 1e-5 for p in self.behavior_log_probs):
            raise ValueError("Invalid behavior log probability")


@dataclass
class WeightSnapshot:
    policy_version: PolicyVersion
    model_id: str
    tensors: dict[str, torch.Tensor]
    recipe_state: dict | None = None

    def __reduce__(self):
        # Megatron replaces PyTorch's pickle storage loader with a Megatron
        # function. Raw dtype/shape/byte transport preserves exact BF16 bits
        # without carrying process-specific loaders or Python ZIP overhead.
        encoded = getattr(self, "_encoded_payload", None)
        if encoded is None:
            encoded = encode_weight_tensors(self.tensors)
            self._encoded_payload = encoded
        return _restore_weight_snapshot, (
            self.policy_version,
            self.model_id,
            encoded,
            encode_recipe_state(self.recipe_state),
        )

    def validate(self):
        if not self.tensors:
            raise ValueError("Cannot publish an empty weight snapshot")
        check_finite = not getattr(self, "_finite_verified", False)
        for name, value in self.tensors.items():
            if value.device.type != "cpu" or (check_finite and not torch.isfinite(value).all()):
                raise ValueError(f"Snapshot tensor must be finite and on CPU: {name}")


def _select_mmap_dir(total_bytes, explicit_dir=None):
    if explicit_dir is not None:
        return Path(explicit_dir)
    if os.environ.get("QORERL_LOCAL_MMAP_TRANSPORT", "1") == "0":
        return None
    candidates = [("/dev/shm", 512 * 1024 * 1024), (tempfile.gettempdir(), 1024 * 1024 * 1024)]
    for raw_dir, headroom in candidates:
        try:
            path = Path(raw_dir)
            if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
                continue
            stat = os.statvfs(path)
            if stat.f_bavail * stat.f_frsize >= total_bytes * 2 + headroom:
                return path
        except OSError:
            continue
    return None


def release_mmap_payload(payload):
    """Unlink a local memory-mapped snapshot arena once publication has completed."""
    if isinstance(payload, dict) and "__qorerl_mmap_v1__" in payload:
        path = payload["__qorerl_mmap_v1__"].get("path")
        if isinstance(path, str):
            try:
                os.unlink(path)
            except OSError:
                pass
            _CREATED_MMAP_PATHS.discard(path)


def encode_weight_tensors(tensors, *, shm_dir=None):
    """Backend-independent, zero-ZIP tensor transport for Ray and vLLM RPCs.

    Large local snapshots (>= 64 MiB) use a single memory-mapped arena so multi-GB
    models avoid Ray Plasma and ZMQ serialization copies; smaller payloads use raw
    uncompressed per-tensor byte buffers (well below MessagePack's 4 GiB bin limit).
    """
    if not isinstance(tensors, Mapping):
        raise ValueError("Weight tensors must be a mapping")
    prepared = []
    total_bytes = 0
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor) or tensor.dtype not in _DTYPE_NAMES:
            buffer = io.BytesIO()
            torch.save(tensor, buffer)
            prepared.append((name, None, buffer.getvalue(), 0))
            continue
        cpu_contig = tensor.detach().cpu().contiguous()
        nbytes = cpu_contig.numel() * cpu_contig.element_size()
        prepared.append((name, _DTYPE_NAMES[cpu_contig.dtype], cpu_contig, nbytes))
        total_bytes += nbytes

    use_mmap = all(dt is not None for _, dt, _, _ in prepared) and (
        shm_dir is not None or total_bytes >= _MMAP_MIN_BYTES
    )
    mmap_dir = _select_mmap_dir(total_bytes, explicit_dir=shm_dir) if use_mmap else None
    if mmap_dir is not None and total_bytes > 0:
        fd, raw_path = tempfile.mkstemp(
            prefix=f"qorerl-snapshot-{os.getpid()}-", suffix=f"-{uuid.uuid4().hex[:8]}.bin", dir=mmap_dir
        )
        os.close(fd)
        _CREATED_MMAP_PATHS.add(raw_path)
        try:
            arena = torch.from_file(raw_path, shared=True, size=total_bytes, dtype=torch.uint8)
            entries = []
            offset = 0
            for name, dt_name, cpu_contig, nbytes in prepared:
                if nbytes > 0:
                    arena[offset : offset + nbytes].copy_(cpu_contig.view(torch.uint8).reshape(-1))
                entries.append((name, dt_name, tuple(cpu_contig.shape), offset, nbytes))
                offset += nbytes
            return {
                "__qorerl_mmap_v1__": {
                    "path": raw_path,
                    "total_bytes": total_bytes,
                    "entries": entries,
                }
            }
        except BaseException:
            try:
                os.unlink(raw_path)
            except OSError:
                pass
            _CREATED_MMAP_PATHS.discard(raw_path)
            raise

    payload = {}
    for name, dt_name, item, nbytes in prepared:
        if dt_name is None:
            payload[name] = item
        else:
            raw = item.view(torch.uint8).reshape(-1).numpy().tobytes() if nbytes > 0 else b""
            payload[name] = ("__qorerl_raw_v1__", dt_name, tuple(item.shape), raw)
    return payload


def encode_weight_stream(stream, *, reserve_bytes, shm_dir=None):
    """Stream (name, tensor) pairs directly from device/CPU into a shared mmap arena.

    Validates finiteness on the source device (e.g. GPU HBM bandwidth) before copying
    into the mmap file, eliminating intermediate CPU dictionary clones and repeated
    single-threaded CPU BF16 scans.
    """
    mmap_dir = _select_mmap_dir(reserve_bytes, explicit_dir=shm_dir) if reserve_bytes > 0 else None
    if mmap_dir is None:
        tensors = {}
        for name, value in stream:
            if not torch.isfinite(value).all():
                raise ValueError(f"Snapshot tensor must be finite: {name}")
            tensors[name] = value.detach().cpu().contiguous()
        payload = encode_weight_tensors(tensors, shm_dir=shm_dir)
        return tensors, payload, sum(t.numel() * t.element_size() for t in tensors.values()), True

    fd, raw_path = tempfile.mkstemp(
        prefix=f"qorerl-snapshot-{os.getpid()}-", suffix=f"-{uuid.uuid4().hex[:8]}.bin", dir=mmap_dir
    )
    os.close(fd)
    _CREATED_MMAP_PATHS.add(raw_path)
    try:
        arena = torch.from_file(raw_path, shared=True, size=reserve_bytes, dtype=torch.uint8)
        tensors = {}
        entries = []
        offset = 0
        for name, value in stream:
            if value.dtype not in _DTYPE_NAMES:
                raise ValueError(f"Unsupported weight tensor dtype for mmap stream: {name} {value.dtype}")
            if not torch.isfinite(value).all():
                raise ValueError(f"Snapshot tensor must be finite: {name}")
            dt_name = _DTYPE_NAMES[value.dtype]
            shape = tuple(value.shape)
            nbytes = value.numel() * value.element_size()
            if offset + nbytes > reserve_bytes:
                raise RuntimeError(
                    f"Weight stream exceeded reserved mmap arena ({offset + nbytes} > {reserve_bytes})"
                )
            if nbytes == 0:
                view = torch.empty(shape, dtype=value.dtype)
            else:
                view = arena[offset : offset + nbytes].view(value.dtype).reshape(shape)
                view.copy_(value.detach(), non_blocking=False)
            tensors[name] = view
            entries.append((name, dt_name, shape, offset, nbytes))
            offset += nbytes
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        payload = {
            "__qorerl_mmap_v1__": {
                "path": raw_path,
                "arena_bytes": reserve_bytes,
                "total_bytes": offset,
                "entries": entries,
                "finite_verified": True,
            }
        }
        return tensors, payload, offset, True
    except BaseException:
        try:
            os.unlink(raw_path)
        except OSError:
            pass
        _CREATED_MMAP_PATHS.discard(raw_path)
        raise


def decode_weight_tensors(payload):
    if not isinstance(payload, Mapping):
        raise ValueError("Encoded weight payload must be a mapping")
    if "__qorerl_mmap_v1__" in payload:
        meta = payload["__qorerl_mmap_v1__"]
        arena_bytes = meta.get("arena_bytes", meta["total_bytes"])
        arena = torch.from_file(meta["path"], shared=False, size=arena_bytes, dtype=torch.uint8)
        result = {}
        for name, dt_name, shape, offset, nbytes in meta["entries"]:
            dtype = _RAW_DTYPES[dt_name]
            if nbytes == 0:
                result[name] = torch.empty(shape, dtype=dtype)
            else:
                result[name] = arena[offset : offset + nbytes].view(dtype).reshape(shape)
        return result

    result = {}
    for name, data in payload.items():
        if isinstance(data, (tuple, list)) and len(data) == 4 and data[0] == "__qorerl_raw_v1__":
            _, dt_name, shape, raw = data
            dtype = _RAW_DTYPES[dt_name]
            if not raw:
                result[name] = torch.empty(shape, dtype=dtype)
            else:
                buf = bytearray(raw)
                result[name] = torch.frombuffer(memoryview(buf), dtype=torch.uint8).view(dtype).reshape(shape)
        else:
            result[name] = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return result


def encode_recipe_state(state):
    """Transport nested factor/sign tensors without backend-specific pickle loaders."""
    if state is None:
        return None
    if not isinstance(state, dict):
        raise ValueError("Recipe state must be a dictionary")
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return buffer.getvalue()


def decode_recipe_state(payload):
    if payload is None:
        return None
    if not isinstance(payload, bytes):
        raise ValueError("Recipe state transport requires archive bytes")
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Decoded recipe state must be a dictionary")
    return state


def _restore_weight_snapshot(policy_version, model_id, payload, recipe_state):
    snapshot = WeightSnapshot(
        policy_version, model_id, decode_weight_tensors(payload), decode_recipe_state(recipe_state)
    )
    snapshot._encoded_payload = payload
    if isinstance(payload, Mapping) and payload.get("__qorerl_mmap_v1__", {}).get("finite_verified"):
        snapshot._finite_verified = True
    return snapshot


@dataclass
class TrainingBatch:
    trajectories: list[Trajectory]
    rewards: torch.Tensor
    advantages: torch.Tensor
    policy_version: PolicyVersion


def validate_and_order_trajectories(prompts, trajectories, group_size, policy_version):
    """Group by identity, never by arrival order; reject missing/duplicate/stale samples."""
    if not prompts or type(group_size) is not int or group_size < 1:
        raise ValueError("Expected nonempty prompts and a positive group_size")
    expected = {p.group_id: p for p in prompts}
    if len(expected) != len(prompts):
        raise ValueError("Duplicate prompt group IDs")
    received = {}
    for item in trajectories:
        item.validate()
        if item.policy_version != policy_version:
            raise ValueError("Stale weights or precision recipe in rollout")
        prompt = expected.get(item.group_id)
        if prompt is None or prompt.token_ids != item.prompt_ids:
            raise ValueError("Unknown or altered prompt")
        key = (item.group_id, item.sample_id)
        if key in received or not 0 <= item.sample_id < group_size:
            raise ValueError("Duplicate/invalid rollout sample ID")
        received[key] = item
    keys = [(p.group_id, i) for p in prompts for i in range(group_size)]
    if set(received) != set(keys):
        raise ValueError("Incomplete rollout group; never silently train on partial groups")
    return [received[key] for key in keys]
