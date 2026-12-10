"""Bounded, provisional full-model execution for recipe candidate evaluation.

Recipes choose factors and acceptance rules. This module executes the same
recorded contexts with canonical, active or provisional recipe state. It never
updates optimizer state or publishes a policy.
"""

import hashlib
import json
from contextlib import ExitStack, contextmanager
from copy import deepcopy

import torch

from qorerl.engines.single_rank_learner import (
    _CalibrationInputs,
    calibration_entries,
)
from qorerl.recipes.calibration import NonfiniteLogits

_REPLAY_MAX_BATCH_TOKENS = 4096


def build_frozen_probe_plan(
    trajectories,
    max_rows,
    *,
    strategy="balanced",
    position_sampling="contiguous",
    max_rows_per_group=None,
    max_seq_len=None,
):
    """Freeze a bounded, deterministic (tokens, positions) evaluation plan for cross-window drift tracking."""
    entries = list(
        calibration_entries(
            trajectories,
            max_rows,
            strategy=strategy,
            position_sampling=position_sampling,
            max_rows_per_group=max_rows_per_group,
            max_seq_len=max_seq_len,
        )
    )
    plan = []
    total_rows = 0
    for seq_idx, (tokens, _, positions, _, _) in enumerate(entries):
        if positions:
            plan.append((seq_idx, list(tokens), list(positions)))
            total_rows += len(positions)
    if not plan:
        return None
    canonical = [[tokens, positions] for _, tokens, positions in plan]
    digest = hashlib.sha256(
        json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "plan": plan,
        "rows": total_rows,
        "sequences": len(plan),
        "digest": digest,
    }


def _clone_cached(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(_clone_cached(v) for v in value)
    if isinstance(value, list):
        return [_clone_cached(v) for v in value]
    return value


def _assign_splits(row_meta, *, strategy, use_select):
    """Partition captured rows into disjoint fit, optional select, and held-out sets."""
    total = len(row_meta)
    groups = list(dict.fromkeys(group_id for group_id, _ in row_meta))
    if use_select:
        if total < 3:
            return [], [], [], "insufficient"
        if len(groups) >= 3:
            n_heldout = max(1, len(groups) // 4)
            n_select = max(1, (len(groups) - n_heldout) // 3)
            n_fit = len(groups) - n_select - n_heldout
            fit_groups = set(groups[:n_fit])
            select_groups = set(groups[n_fit : n_fit + n_select])
            fit = [i for i, (g, _) in enumerate(row_meta) if g in fit_groups]
            select = [i for i, (g, _) in enumerate(row_meta) if g in select_groups]
            heldout = [i for i, (g, _) in enumerate(row_meta) if g not in fit_groups | select_groups]
            if fit and select and heldout:
                return fit, select, heldout, "prompt_group"
        n_heldout = max(1, total // 4)
        n_select = max(1, (total - n_heldout) // 3)
        n_fit = total - n_select - n_heldout
        return (
            list(range(0, n_fit)),
            list(range(n_fit, n_fit + n_select)),
            list(range(n_fit + n_select, total)),
            "row",
        )
    if total >= 2 and strategy == "balanced" and len(groups) >= 2:
        fit_groups = set(groups[: len(groups) // 2])
        fit = [i for i, (g, _) in enumerate(row_meta) if g in fit_groups]
        heldout = [i for i, (g, _) in enumerate(row_meta) if g not in fit_groups]
        if fit and heldout:
            return fit, [], heldout, "prompt_group"
    n_fit = total // 2
    return list(range(n_fit)), [], list(range(n_fit, total)), "row"


class CalibrationReplay:
    def __init__(
        self,
        learner,
        trajectories,
        max_rows,
        *,
        sampling_strategy=None,
        use_select=None,
        frozen_probe=None,
    ):
        self.learner = learner
        self.frozen_probe = frozen_probe
        cal_cfg = getattr(learner.cfg, "calibration", None)
        if sampling_strategy is None:
            sampling_strategy = getattr(cal_cfg, "sampling_strategy", "prefix")
        if use_select is None:
            use_select = getattr(cal_cfg, "candidate_strategy", "all") == "selective"
        self.sampling_strategy = sampling_strategy
        self.position_sampling = getattr(cal_cfg, "position_sampling", "contiguous")
        self.use_select = bool(use_select)
        self.cache_prefix_activations = bool(getattr(cal_cfg, "cache_prefix_activations", True))
        max_rows_per_group = getattr(cal_cfg, "max_rows_per_group", None)
        max_seq_len = getattr(cal_cfg, "max_seq_len", None)
        entries = list(
            calibration_entries(
                trajectories,
                max_rows,
                strategy=sampling_strategy,
                position_sampling=self.position_sampling,
                max_rows_per_group=max_rows_per_group,
                max_seq_len=max_seq_len,
            )
        )
        self.sequences = [(tokens, shared) for tokens, shared, _, _, _ in entries]
        self._sequence_positions = [positions for _, _, positions, _, _ in entries]
        self._initial_sequences = list(self.sequences)
        row_meta = [
            (group_id, pos >= prompt_len)
            for _, _, positions, group_id, prompt_len in entries
            for pos in positions
        ]
        self.total_rows = len(row_meta)
        self.fit_indices, self.select_indices, self.heldout_indices, granularity = _assign_splits(
            row_meta, strategy=sampling_strategy, use_select=self.use_select
        )
        self.fit_rows = len(self.fit_indices)
        self.select_rows = len(self.select_indices)
        self.heldout_rows = len(self.heldout_indices)
        self.select_group_ids = [row_meta[i][0] for i in self.select_indices]
        self.reference_execution = "cpu_fixture" if learner.cfg.is_cpu_test else "bf16"
        self._select_plan, self._heldout_plan = self._build_split_plans()
        self._prefix_caches = {"select": {}, "heldout": {}}

        def _count(indices, is_resp):
            return sum(1 for i in indices if row_meta[i][1] is is_resp)

        self.coverage = {
            "sampling_strategy": sampling_strategy,
            "position_sampling": self.position_sampling,
            "position_span_max": max(
                (positions[-1] - positions[0] + 1 for positions in self._sequence_positions if positions),
                default=0,
            ),
            "split_granularity": granularity,
            "prompt_groups": len({g for g, _ in row_meta}),
            "fit_prompt_rows": _count(self.fit_indices, False),
            "fit_response_rows": _count(self.fit_indices, True),
            "select_prompt_rows": _count(self.select_indices, False),
            "select_response_rows": _count(self.select_indices, True),
            "select_rows": self.select_rows,
            "heldout_prompt_rows": _count(self.heldout_indices, False),
            "heldout_response_rows": _count(self.heldout_indices, True),
        }

    def _build_split_plans(self):
        select_set = set(self.select_indices)
        heldout_set = set(self.heldout_indices)
        select_plan, heldout_plan = [], []
        offset = 0
        for seq_idx, positions in enumerate(self._sequence_positions):
            tokens, _ = self.sequences[seq_idx]
            new_rows = len(positions)
            sel_pos = [positions[k] for k in range(new_rows) if (offset + k) in select_set]
            if sel_pos:
                select_plan.append((seq_idx, tokens, sel_pos))
            hold_pos = [positions[k] for k in range(new_rows) if (offset + k) in heldout_set]
            if hold_pos:
                heldout_plan.append((seq_idx, tokens, hold_pos))
            offset += new_rows
        return select_plan, heldout_plan

    def clear_prefix_cache(self):
        for cache in self._prefix_caches.values():
            cache.clear()

    @contextmanager
    def _execution(self, *, reference=False, state=None, capture=None):
        installation = self.learner.recipe_installation
        if installation is None or not hasattr(installation, "reference_mode"):
            raise ValueError("This learner installation cannot replay a canonical model reference")
        original = {
            key: getattr(installation, key) for key in ("state", "reference_mode", "calibrator", "observer")
        }
        calls = dict(installation.calls) if hasattr(installation, "calls") else None
        modes = [(module, module.training) for module in self.learner.model.modules()]
        device = torch.device(self.learner.device)
        devices = (
            [device.index if device.index is not None else torch.cuda.current_device()]
            if device.type == "cuda"
            else []
        )
        try:
            # Isolate transient device caches as well as candidate factors from live state.
            installation.state = deepcopy(state if state is not None else original["state"])
            installation.reference_mode = reference
            installation.calibrator = capture
            installation.observer = None
            self.learner.model.eval()
            with (
                torch.random.fork_rng(devices=devices),
                torch.no_grad(),
                torch.autocast(device.type, enabled=False),
            ):
                yield
        finally:
            for key, value in original.items():
                setattr(installation, key, value)
            if calls is not None:
                installation.calls.clear()
                installation.calls.update(calls)
            for module, training in modes:
                module.training = training

    @contextmanager
    def _prefix_cache_scope(
        self,
        split_name,
        *,
        chunk_idx=0,
        num_chunks=1,
        record_layers=(),
        start_layer=None,
    ):
        if not self.cache_prefix_activations:
            yield
            return
        model = self.learner.model
        raw = model.module if hasattr(model, "module") and hasattr(model.module, "decoder") else model
        root_store = self._prefix_caches[split_name]
        if record_layers and chunk_idx == 0:
            root_store.clear()
        store = root_store if num_chunks == 1 else root_store.setdefault(chunk_idx, {})
        with ExitStack() as cleanup:
            if hasattr(raw, "_prefix_cache"):
                cleanup.callback(setattr, raw, "_prefix_cache", getattr(raw, "_prefix_cache", None))
                if record_layers:
                    store.clear()
                    raw._prefix_cache = {"mode": "record", "layers": set(record_layers), "store": store}
                elif start_layer is not None and start_layer in store:
                    raw._prefix_cache = {
                        "mode": "replay",
                        "start_layer": start_layer,
                        "state": store[start_layer],
                    }
                yield
                return

            layers = getattr(getattr(raw, "decoder", None), "layers", None)
            if layers is not None and all(type(layer) is not torch.nn.Module for layer in layers):
                if record_layers:
                    store.clear()
                    for target_idx in sorted({idx for idx in record_layers if 0 < idx <= len(layers)}):
                        prev_layer = layers[target_idx - 1]

                        def _save_hook(_mod, _args, output, key=target_idx, target_store=store):
                            target_store[key] = _clone_cached(output)

                        cleanup.callback(prev_layer.register_forward_hook(_save_hook).remove)
                elif start_layer is not None and 0 < start_layer <= len(layers) and start_layer in store:
                    saved = store[start_layer]
                    tuple_tail = (None,) * (len(saved) - 1) if isinstance(saved, tuple) else None
                    for idx in range(start_layer - 1):
                        layer = layers[idx]
                        if "forward" in layer.__dict__:
                            cleanup.callback(setattr, layer, "forward", layer.__dict__["forward"])
                        else:
                            cleanup.callback(delattr, layer, "forward")

                        def _noop(*args, _tail=tuple_tail, **kwargs):
                            h = args[0] if args else kwargs.get("hidden_states")
                            return (h, *_tail) if _tail is not None else h

                        layer.forward = _noop

                    boundary = layers[start_layer - 1]
                    if "forward" in boundary.__dict__:
                        cleanup.callback(setattr, boundary, "forward", boundary.__dict__["forward"])
                    else:
                        cleanup.callback(delattr, boundary, "forward")

                    def _inject(*_args, _saved=saved, **_kwargs):
                        return _clone_cached(_saved)

                    boundary.forward = _inject
            yield

    def _validate_logits(self, logits, batch_size, seq_len):
        if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
            raise ValueError("Calibration requires [batch, sequence, vocabulary] floating-point logits")
        if not torch.isfinite(logits).all().item():
            raise NonfiniteLogits("Nonfinite full-model logits")
        if logits.ndim != 3 or logits.shape[:2] != (batch_size, seq_len) or not logits.shape[-1]:
            raise ValueError("Calibration requires [batch, sequence, vocabulary] floating-point logits")

    def _forward_plan(self, split_name, plan, *, record_layers=(), start_layer=None):
        if not plan:
            return torch.empty(0, 0)
        pad_id = getattr(self.learner, "pad_id", 0)
        max_global_len = max(len(tokens) for _, tokens, _ in plan)
        chunk_seqs = max(1, _REPLAY_MAX_BATCH_TOKENS // max(1, max_global_len))
        chunks = [plan[start : start + chunk_seqs] for start in range(0, len(plan), chunk_seqs)]
        num_chunks = len(chunks)
        parts = []
        for chunk_idx, sub_plan in enumerate(chunks):
            max_len = max(len(tokens) for _, tokens, _ in sub_plan)
            if len(sub_plan) == 1:
                batch_ids = torch.tensor(
                    [sub_plan[0][1]], dtype=torch.long, device=self.learner.device
                )
            else:
                batch_ids = torch.full(
                    (len(sub_plan), max_len), pad_id, dtype=torch.long, device=self.learner.device
                )
                for row_idx, (_, tokens, _) in enumerate(sub_plan):
                    batch_ids[row_idx, : len(tokens)] = torch.tensor(
                        tokens, dtype=torch.long, device=self.learner.device
                    )
            with self._prefix_cache_scope(
                split_name,
                chunk_idx=chunk_idx,
                num_chunks=num_chunks,
                record_layers=record_layers,
                start_layer=start_layer,
            ):
                logits = self.learner.logits(batch_ids)
            self._validate_logits(logits, len(sub_plan), max_len)
            for row_idx, (_, _, positions) in enumerate(sub_plan):
                parts.append(logits[row_idx, positions].detach().float().cpu().clone())
            del logits
        return torch.cat(parts) if parts else torch.empty(0, 0)

    def run_selective(
        self,
        *,
        reference=False,
        state=None,
        collect_inputs=False,
        need_select=True,
        need_heldout=True,
        record_prefix_layers=(),
        start_layer=None,
    ):
        """Execute only the requested splits using batched forwards and optional prefix caching."""
        custom = self.sequences != self._initial_sequences
        if custom:
            self.clear_prefix_cache()
            targets = tuple(self.learner.recipe_state.observation_targets)
            capture = _CalibrationInputs(targets) if collect_inputs else None
            logits_rows = []
            offset = 0
            with self._execution(reference=reference, state=state, capture=capture):
                for tokens, shared in self.sequences:
                    if capture is not None:
                        capture.begin_sequence(len(tokens), shared)
                    logits = self.learner.logits(torch.tensor([tokens], device=self.learner.device))
                    self._validate_logits(logits, 1, len(tokens))
                    if capture is not None and capture.seen != capture.rows.keys():
                        raise ValueError("Calibration replay did not execute every scoped target")
                    new_rows = len(tokens) - shared
                    start = shared + max(0, self.fit_rows - offset)
                    if start < len(tokens):
                        logits_rows.append(logits[0, start:].detach().float().cpu().clone())
                    offset += new_rows
                    del logits
            inputs = {name: torch.cat(parts) for name, parts in capture.rows.items()} if capture else {}
            heldout_out = torch.cat(logits_rows) if logits_rows else torch.empty(0, 0)
            return inputs, torch.empty(0, 0), heldout_out

        targets = tuple(self.learner.recipe_state.observation_targets)
        capture = _CalibrationInputs(targets) if collect_inputs else None
        installation = self.learner.recipe_installation
        rec_layers = tuple(record_prefix_layers) if state is None and not reference else ()
        use_start = start_layer if state is not None and not reference else None
        unpadded_single_logits = {}
        with self._execution(reference=reference, state=state, capture=capture):
            if capture is not None:
                for seq_idx, (tokens, shared) in enumerate(self.sequences):
                    positions = self._sequence_positions[seq_idx]
                    capture.begin_sequence(len(tokens), shared, positions=positions)
                    logits = self.learner.logits(torch.tensor([tokens], device=self.learner.device))
                    self._validate_logits(logits, 1, len(tokens))
                    if capture.seen != capture.rows.keys():
                        raise ValueError("Calibration replay did not execute every scoped target")
                    if not rec_layers:
                        if need_select and len(self._select_plan) == 1 and self._select_plan[0][0] == seq_idx:
                            pos = self._select_plan[0][2]
                            unpadded_single_logits["select"] = logits[0, pos].detach().float().cpu().clone()
                        if (
                            need_heldout
                            and len(self._heldout_plan) == 1
                            and self._heldout_plan[0][0] == seq_idx
                        ):
                            pos = self._heldout_plan[0][2]
                            unpadded_single_logits["heldout"] = logits[0, pos].detach().float().cpu().clone()
                    del logits
                installation.calibrator = None

            if need_select and self._select_plan:
                if "select" in unpadded_single_logits:
                    select_out = unpadded_single_logits["select"]
                else:
                    select_out = self._forward_plan(
                        "select", self._select_plan, record_layers=rec_layers, start_layer=use_start
                    )
            else:
                select_out = torch.empty(0, 0)

            if need_heldout and self._heldout_plan:
                if "heldout" in unpadded_single_logits:
                    heldout_out = unpadded_single_logits["heldout"]
                else:
                    heldout_out = self._forward_plan(
                        "heldout", self._heldout_plan, record_layers=rec_layers, start_layer=use_start
                    )
            else:
                heldout_out = torch.empty(0, 0)

        inputs = {name: torch.cat(parts) for name, parts in capture.rows.items()} if capture else {}
        return inputs, select_out, heldout_out

    def run_splits(self, *, reference=False, state=None, collect_inputs=False):
        """Return bounded projection inputs, select logits, and held-out logits on CPU."""
        return self.run_selective(
            reference=reference,
            state=state,
            collect_inputs=collect_inputs,
            need_select=self.use_select,
            need_heldout=True,
        )

    def run_frozen_probe(self, *, reference=False, state=None):
        """Evaluate logits on the locked frozen-input probe with bounded batch-token chunks."""
        if not self.frozen_probe or not self.frozen_probe.get("plan"):
            return torch.empty(0, 0)
        plan = self.frozen_probe["plan"]
        pad_id = getattr(self.learner, "pad_id", 0)
        max_global_len = max(len(tokens) for _, tokens, _ in plan)
        chunk_seqs = max(1, _REPLAY_MAX_BATCH_TOKENS // max(1, max_global_len))
        parts = []
        with self._execution(reference=reference, state=state, capture=None):
            for start in range(0, len(plan), chunk_seqs):
                sub_plan = plan[start : start + chunk_seqs]
                max_len = max(len(tokens) for _, tokens, _ in sub_plan)
                if len(sub_plan) == 1:
                    batch_ids = torch.tensor(
                        [sub_plan[0][1]], dtype=torch.long, device=self.learner.device
                    )
                else:
                    batch_ids = torch.full(
                        (len(sub_plan), max_len), pad_id, dtype=torch.long, device=self.learner.device
                    )
                    for row_idx, (_, tokens, _) in enumerate(sub_plan):
                        batch_ids[row_idx, : len(tokens)] = torch.tensor(
                            tokens, dtype=torch.long, device=self.learner.device
                        )
                logits = self.learner.logits(batch_ids)
                self._validate_logits(logits, len(sub_plan), max_len)
                for row_idx, (_, _, positions) in enumerate(sub_plan):
                    parts.append(logits[row_idx, positions].detach().float().cpu().clone())
                del logits
        return torch.cat(parts) if parts else torch.empty(0, 0)

    def run(self, *, reference=False, state=None, collect_inputs=False):
        """Return bounded projection inputs and held-out logits on CPU."""
        inputs, _, heldout = self.run_selective(
            reference=reference,
            state=state,
            collect_inputs=collect_inputs,
            need_select=False,
            need_heldout=True,
        )
        return inputs, heldout
