"""Bounded, provisional full-model execution for recipe candidate evaluation.

Recipes choose factors and acceptance rules. This module executes the same
recorded contexts with canonical, active or provisional recipe state. It never
updates optimizer state or publishes a policy.
"""

from contextlib import contextmanager
from copy import deepcopy

import torch

from qorerl.engines.single_rank_learner import _CalibrationInputs, calibration_sequences
from qorerl.recipes.calibration import NonfiniteLogits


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
    def __init__(self, learner, trajectories, max_rows, *, sampling_strategy=None, use_select=None):
        self.learner = learner
        cal_cfg = getattr(learner.cfg, "calibration", None)
        if sampling_strategy is None:
            sampling_strategy = getattr(cal_cfg, "sampling_strategy", "prefix")
        if use_select is None:
            use_select = getattr(cal_cfg, "candidate_strategy", "all") == "selective"
        self.sampling_strategy = sampling_strategy
        self.use_select = bool(use_select)
        entries = list(calibration_sequences(trajectories, max_rows, strategy=sampling_strategy))
        self.sequences = [(tokens, shared) for tokens, shared, _, _ in entries]
        self._initial_sequences = list(self.sequences)
        row_meta = [
            (group_id, pos >= prompt_len)
            for tokens, shared, group_id, prompt_len in entries
            for pos in range(shared, len(tokens))
        ]
        self.total_rows = len(row_meta)
        self.fit_indices, self.select_indices, self.heldout_indices, granularity = _assign_splits(
            row_meta, strategy=sampling_strategy, use_select=self.use_select
        )
        self.fit_rows = len(self.fit_indices)
        self.select_rows = len(self.select_indices)
        self.heldout_rows = len(self.heldout_indices)
        self.reference_execution = "cpu_fixture" if learner.cfg.is_cpu_test else "bf16"

        def _count(indices, is_resp):
            return sum(1 for i in indices if row_meta[i][1] is is_resp)

        self.coverage = {
            "sampling_strategy": sampling_strategy,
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

    def run_splits(self, *, reference=False, state=None, collect_inputs=False):
        """Return bounded projection inputs, select logits, and held-out logits on CPU.

        Each full forward generates its own activations. Fitting positions never
        contribute to either evaluation split.
        """
        targets = tuple(self.learner.recipe_state.observation_targets)
        capture = _CalibrationInputs(targets) if collect_inputs else None
        custom = self.sequences != self._initial_sequences
        select_set = set() if custom else set(self.select_indices)
        heldout_set = set() if custom else set(self.heldout_indices)
        select_rows, logits_rows = [], []
        offset = 0
        with self._execution(reference=reference, state=state, capture=capture):
            for tokens, shared in self.sequences:
                if capture is not None:
                    capture.begin_sequence(len(tokens), shared)
                logits = self.learner.logits(torch.tensor([tokens], device=self.learner.device))
                if (
                    not isinstance(logits, torch.Tensor)
                    or logits.ndim != 3
                    or logits.shape[:2] != (1, len(tokens))
                    or not logits.shape[-1]
                    or not logits.is_floating_point()
                ):
                    raise ValueError("Calibration requires [1, sequence, vocabulary] floating-point logits")
                if not torch.isfinite(logits).all().item():
                    raise NonfiniteLogits("Nonfinite full-model logits")
                if capture is not None and capture.seen != capture.rows.keys():
                    raise ValueError("Calibration replay did not execute every scoped target")
                new_rows = len(tokens) - shared
                if custom:
                    start = shared + max(0, self.fit_rows - offset)
                    if start < len(tokens):
                        logits_rows.append(logits[0, start:].detach().float().cpu().clone())
                else:
                    sel_pos = [shared + k for k in range(new_rows) if (offset + k) in select_set]
                    if sel_pos:
                        select_rows.append(logits[0, sel_pos].detach().float().cpu().clone())
                    hold_pos = [shared + k for k in range(new_rows) if (offset + k) in heldout_set]
                    if hold_pos:
                        logits_rows.append(logits[0, hold_pos].detach().float().cpu().clone())
                offset += new_rows
                del logits
        inputs = {name: torch.cat(parts) for name, parts in capture.rows.items()} if capture else {}
        select_out = torch.cat(select_rows) if select_rows else torch.empty(0, 0)
        heldout_out = torch.cat(logits_rows) if logits_rows else torch.empty(0, 0)
        return inputs, select_out, heldout_out

    def run(self, *, reference=False, state=None, collect_inputs=False):
        """Return bounded projection inputs and held-out logits on CPU."""
        inputs, _, heldout = self.run_splits(reference=reference, state=state, collect_inputs=collect_inputs)
        return inputs, heldout
