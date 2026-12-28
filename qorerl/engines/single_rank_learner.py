"""Single-rank GRPO reference update loop shared by the initial model adapters.

Native distributed learners should implement LearnerEngine using their backend's
optimizer and schedules, rather than inherit this single-rank implementation.
"""

import gc
import io
from contextlib import ExitStack, nullcontext
from dataclasses import asdict

import torch

from qorerl.recipes.calibration import CandidatePreparation
from qorerl.training.batching import collate_microbatch
from qorerl.training.contracts import PolicyVersion
from qorerl.training.objective import grpo_loss


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def _calibration_prefixes(trajectories, max_rows):
    """Replay a bounded set of distinct causal contexts in rollout order.

    Trie nodes correspond to complete token prefixes. Repeated prompts and
    shared response prefixes therefore cannot appear on both sides of the
    fit/held-out split. Replaying one sequence at a time also excludes padding.
    """
    for tokens, shared, _, _ in calibration_sequences(trajectories, max_rows, strategy="prefix"):
        yield tokens, shared


def _is_completed_trajectory(trajectory) -> bool:
    if getattr(trajectory, "finish_reason", None) == "stop":
        return True
    text = getattr(trajectory, "text", None)
    return isinstance(text, str) and "</think>" in text


def _select_positions(shared_start: int, available_len: int, take: int, *, mode: str = "contiguous"):
    """Select `take` strictly increasing token indices from [shared_start, shared_start + available_len)."""
    if take <= 0 or available_len <= 0:
        return ()
    take = min(take, available_len)
    if mode == "contiguous" or take == available_len:
        return tuple(range(shared_start, shared_start + take))
    if take == 1:
        return (shared_start + available_len - 1,)
    span = available_len - 1
    denom = take - 1
    return tuple(shared_start + (i * span) // denom for i in range(take))


def _group_response_branches(items, *, prefer_completed=False):
    """Deduplicate response-input suffixes within one prompt group."""
    if prefer_completed:
        ordered = (
            [it for it in items if len(it[0]) > it[1] and it[2]]
            + [it for it in items if len(it[0]) > it[1] and not it[2]]
            + [it for it in items if len(it[0]) <= it[1]]
        )
    else:
        first_index = next((i for i, item in enumerate(items) if len(item[0]) > item[1]), 0)
        ordered = [items[first_index], *(item for i, item in enumerate(items) if i != first_index)]
    trie, branches = {}, []
    for item in ordered:
        full, prompt_len, completed = item[0], item[1], bool(item[2])
        resp = full[prompt_len:]
        node, shared = trie, 0
        for token in resp:
            if token not in node:
                break
            node = node[token]
            shared += 1
        new_rows = len(resp) - shared
        for token in resp[shared:]:
            node[token] = {}
            node = node[token]
        branches.append((full, prompt_len, shared, new_rows, completed))
    return (ordered[0][0], ordered[0][1]), branches


def _distribute_branch_quotas(branches, resp_quota, *, prefer_completed=False):
    """Water-fill response row quota evenly across branches, preferring completed chains first."""
    quotas = [0] * len(branches)
    remaining = int(resp_quota)
    if remaining <= 0:
        return quotas
    tiers = (
        (
            [i for i, b in enumerate(branches) if b[3] > 0 and b[4]],
            [i for i, b in enumerate(branches) if b[3] > 0 and not b[4]],
        )
        if prefer_completed
        else ([i for i, b in enumerate(branches) if b[3] > 0],)
    )
    for tier in tiers:
        unfinished = list(tier)
        while remaining > 0 and unfinished:
            share = max(1, remaining // len(unfinished))
            next_unfinished = []
            for idx in unfinished:
                if remaining == 0:
                    break
                room = branches[idx][3] - quotas[idx]
                take = min(room, share, remaining)
                quotas[idx] += take
                remaining -= take
                if quotas[idx] < branches[idx][3]:
                    next_unfinished.append(idx)
            unfinished = next_unfinished
    return quotas


def calibration_entries(
    trajectories,
    max_rows,
    *,
    strategy="prefix",
    position_sampling="contiguous",
    max_rows_per_group=None,
    max_seq_len=None,
):
    """Yield (tokens, shared, positions, group_id, prompt_len) under the configured sampling policy."""
    if strategy not in ("prefix", "balanced"):
        raise ValueError(f"Unsupported calibration sampling strategy: {strategy!r}")
    if position_sampling not in ("contiguous", "strided"):
        raise ValueError(f"Unsupported calibration position_sampling: {position_sampling!r}")
    if max_rows_per_group is not None and (type(max_rows_per_group) is not int or max_rows_per_group < 1):
        raise ValueError("max_rows_per_group must be a positive integer or None")
    if max_seq_len is not None and (type(max_seq_len) is not int or max_seq_len < 2):
        raise ValueError("max_seq_len must be an integer >= 2 or None")
    if max_rows <= 0:
        return
    if strategy == "prefix":
        trie = {}
        group_used = {}
        remaining = max_rows
        for index, trajectory in enumerate(trajectories):
            tokens = tuple(trajectory.prompt_ids) + tuple(trajectory.response_ids[:-1])
            if max_seq_len is not None:
                tokens = tokens[:max_seq_len]
            if not tokens:
                continue
            prompt_len = min(len(trajectory.prompt_ids), len(tokens))
            group_id = getattr(trajectory, "group_id", index)
            room = (
                remaining
                if max_rows_per_group is None
                else min(remaining, max_rows_per_group - group_used.get(group_id, 0))
            )
            if room <= 0:
                continue
            node, shared = trie, 0
            for token in tokens:
                if token not in node:
                    break
                node = node[token]
                shared += 1
            available = len(tokens) - shared
            if available <= 0:
                continue
            positions = _select_positions(shared, available, room, mode=position_sampling)
            if not positions:
                continue
            stop = positions[-1] + 1
            for token in tokens[shared:stop]:
                node[token] = {}
                node = node[token]
            taken = len(positions)
            group_used[group_id] = group_used.get(group_id, 0) + taken
            yield tokens[:stop], shared, positions, group_id, prompt_len
            remaining -= taken
            if remaining == 0:
                break
        return

    groups = {}
    for index, trajectory in enumerate(trajectories):
        full = tuple(trajectory.prompt_ids) + tuple(trajectory.response_ids[:-1])
        if max_seq_len is not None:
            full = full[:max_seq_len]
        if not full:
            continue
        prompt_len = min(len(trajectory.prompt_ids), len(full))
        group_id = getattr(trajectory, "group_id", index)
        completed = _is_completed_trajectory(trajectory)
        groups.setdefault(group_id, []).append((full, prompt_len, completed))
    if not groups:
        return

    prefer_completed = position_sampling == "strided"
    prepared, capacities = {}, {}
    for group_id, items in groups.items():
        first, branches = _group_response_branches(items, prefer_completed=prefer_completed)
        total_resp = sum(item[3] for item in branches)
        prepared[group_id] = (first, branches, total_resp)
        cap = first[1] + total_resp
        if max_rows_per_group is not None:
            cap = min(cap, max_rows_per_group)
        capacities[group_id] = cap

    quotas = {group_id: 0 for group_id in groups}
    remaining = max_rows
    unfinished = [group_id for group_id in groups if capacities[group_id] > 0]
    while remaining > 0 and unfinished:
        share = max(1, remaining // len(unfinished))
        next_unfinished = []
        for group_id in unfinished:
            if remaining == 0:
                break
            room = capacities[group_id] - quotas[group_id]
            take = min(room, share, remaining)
            quotas[group_id] += take
            remaining -= take
            if quotas[group_id] < capacities[group_id]:
                next_unfinished.append(group_id)
        unfinished = next_unfinished

    for group_id, (first, branches, total_resp) in prepared.items():
        quota = quotas[group_id]
        if quota <= 0:
            continue
        full0, prompt_len = first
        need_prompt = min(prompt_len, max(0, quota - total_resp))
        if position_sampling == "strided" and len(branches) > 1:
            branch_quotas = _distribute_branch_quotas(
                branches, quota - need_prompt, prefer_completed=prefer_completed
            )
            shared0 = prompt_len - need_prompt
            available0 = len(full0) - shared0
            take0 = min(need_prompt + branch_quotas[0], available0)
            if take0 > 0:
                pos0 = _select_positions(shared0, available0, take0, mode=position_sampling)
                yield full0[: pos0[-1] + 1], shared0, pos0, group_id, prompt_len
            for b_idx, (full_k, prompt_k, shared_resp, new_resp, _) in enumerate(
                branches[1:], start=1
            ):
                take_k = branch_quotas[b_idx]
                if take_k <= 0 or new_resp <= 0:
                    continue
                shared_k = prompt_k + shared_resp
                pos_k = _select_positions(shared_k, new_resp, take_k, mode=position_sampling)
                yield full_k[: pos_k[-1] + 1], shared_k, pos_k, group_id, prompt_k
            continue
        shared0 = prompt_len - need_prompt
        available0 = len(full0) - shared0
        take0 = min(quota, available0)
        left = quota
        if take0 > 0:
            pos0 = _select_positions(shared0, available0, take0, mode=position_sampling)
            yield full0[: pos0[-1] + 1], shared0, pos0, group_id, prompt_len
            left -= len(pos0)
        for full_k, prompt_k, shared_resp, new_resp, _ in branches[1:]:
            if left <= 0:
                break
            if new_resp <= 0:
                continue
            take_k = min(left, new_resp)
            shared_k = prompt_k + shared_resp
            pos_k = _select_positions(shared_k, new_resp, take_k, mode=position_sampling)
            yield full_k[: pos_k[-1] + 1], shared_k, pos_k, group_id, prompt_k
            left -= len(pos_k)


def calibration_sequences(
    trajectories,
    max_rows,
    *,
    strategy="prefix",
    max_rows_per_group=None,
    max_seq_len=None,
):
    """Yield contiguous (tokens, shared, group_id, prompt_len) tuples."""
    for tokens, shared, _, group_id, prompt_len in calibration_entries(
        trajectories,
        max_rows,
        strategy=strategy,
        position_sampling="contiguous",
        max_rows_per_group=max_rows_per_group,
        max_seq_len=max_seq_len,
    ):
        yield tokens, shared, group_id, prompt_len


class _CalibrationInputs:
    def __init__(self, targets):
        self.rows = {name: [] for name in targets}
        self.seen = set()

    def begin_sequence(self, length, shared, positions=None):
        self.length, self.shared = length, shared
        self.positions = list(positions) if positions is not None else None
        self.seen.clear()

    def capture(self, name, x):
        if name not in self.rows:
            return
        if name in self.seen or x.numel() != self.length * x.shape[-1]:
            raise ValueError(f"Calibration expected one unpadded token row per position for {name}")
        self.seen.add(name)
        # Single-sequence replay works for both [S,1,K] and [1,S,K] adapters.
        flat = x.detach().reshape(self.length, -1)
        rows = flat[self.positions] if self.positions is not None else flat[self.shared :]
        self.rows[name].append(rows.clone())


class SingleRankGRPOLearner:
    """Explicit FP32 master weights, FP32 accumulation and AdamW states.

    Model parameters may be BF16; operator precision belongs to the model adapter.
    There is no distributed reduction. One optimizer step consumes the whole
    rollout batch per epoch.
    """

    def setup_optimizer(self, cfg, model, pad_id, device):
        self.cfg, self.model, self.pad_id, self.device = cfg, model, pad_id, device
        recipe_id = (
            self.recipe_state.active_identity if hasattr(self, "recipe_state") else cfg.policy_recipe_id
        )
        self.policy_version = PolicyVersion(0, recipe_id)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.master_parameters = [torch.nn.Parameter(p.detach().float().clone()) for p in self.parameters]
        use_fused = str(device).startswith("cuda") and torch.cuda.is_available()
        self.optimizer = torch.optim.AdamW(
            self.master_parameters, lr=cfg.learning_rate, weight_decay=0.0, fused=use_fused
        )
        self.optimizer_steps = 0
        self._sleeping = False
        self._offload_records = None
        # These adapters disable dropout; eval() retains autograd and removes an
        # avoidable difference between tokenwise generation and teacher forcing.
        self.model.eval()

    def _require_awake(self):
        if getattr(self, "_sleeping", False):
            raise RuntimeError("Learner is sleeping on CPU; call wake_up() before GPU execution")

    def sleep(self):
        """Offload model weights, FP32 masters, AdamW states, and recipe caches to CPU RAM."""
        if getattr(self, "_sleeping", False):
            return
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)
            with torch.no_grad():
                offloaded_params = []
                for param in self.model.parameters():
                    if param.device.type == "cuda":
                        offloaded_params.append((param, param.device))
                        param.data = param.data.detach().to("cpu")
                    param.grad = None
                offloaded_masters = []
                for master in self.master_parameters:
                    if master.device.type == "cuda":
                        offloaded_masters.append((master, master.device))
                        master.data = master.data.detach().to("cpu")
                    master.grad = None
                offloaded_opt_states = []
                for state in self.optimizer.state.values():
                    if not isinstance(state, dict):
                        continue
                    for key, val in state.items():
                        if isinstance(val, torch.Tensor) and val.device.type == "cuda":
                            offloaded_opt_states.append((state, key, val.device))
                            state[key] = val.detach().to("cpu")
                self._offload_records = (offloaded_params, offloaded_masters, offloaded_opt_states)
            installation = getattr(self, "recipe_installation", None)
            if installation is not None and hasattr(installation, "state"):
                installation.state.clear_device_caches()
            elif hasattr(self, "recipe_state"):
                self.recipe_state.clear_device_caches()
            gc.collect()
            torch.cuda.empty_cache()
        self._sleeping = True

    def wake_up(self):
        """Restore offloaded model weights, FP32 masters, and AdamW states back to GPU."""
        if not getattr(self, "_sleeping", False):
            return
        records = getattr(self, "_offload_records", None)
        if records is not None:
            offloaded_params, offloaded_masters, offloaded_opt_states = records
            with torch.no_grad():
                for param, dev in offloaded_params:
                    param.data = param.data.to(dev)
                for master, dev in offloaded_masters:
                    master.data = master.data.to(dev)
                for state, key, dev in offloaded_opt_states:
                    state[key] = state[key].to(dev)
            self._offload_records = None
            if str(self.device).startswith("cuda"):
                torch.cuda.synchronize(self.device)
        self._sleeping = False

    def logits(self, input_ids):
        raise NotImplementedError

    def _discovery_projections(self):
        raise ValueError("This learner has no scoped projections for outlier discovery")

    def _sample_calibration_inputs(self, trajectories, max_rows, *, strategy=None):
        cal_cfg = getattr(self.cfg, "calibration", None)
        if strategy is None:
            strategy = getattr(cal_cfg, "sampling_strategy", "prefix")
        position_sampling = getattr(cal_cfg, "position_sampling", "contiguous")
        max_rows_per_group = getattr(cal_cfg, "max_rows_per_group", None)
        max_seq_len = getattr(cal_cfg, "max_seq_len", None)
        installation = self.recipe_installation
        with ExitStack() as cleanup:
            if installation is None:
                projections = self._discovery_projections()
                capture = _CalibrationInputs(projections)
                for name, module in projections.items():

                    def hook(_module, args, target=name):
                        capture.capture(target, args[0])

                    cleanup.callback(module.register_forward_pre_hook(hook).remove)
            else:
                observed = self.recipe_state.observation_targets
                if not observed:
                    return {}
                capture = _CalibrationInputs(observed)
                cleanup.callback(setattr, installation, "calibrator", installation.calibrator)
                installation.calibrator = capture
            for tokens, shared, positions, _, _ in calibration_entries(
                trajectories,
                max_rows,
                strategy=strategy,
                position_sampling=position_sampling,
                max_rows_per_group=max_rows_per_group,
                max_seq_len=max_seq_len,
            ):
                capture.begin_sequence(len(tokens), shared, positions=positions)
                self.logits(torch.tensor([tokens], device=self.device))
                if capture.seen != capture.rows.keys():
                    raise ValueError("Calibration replay did not execute every scoped target")
        return {name: torch.cat(parts) for name, parts in capture.rows.items()}

    @torch.no_grad()
    def prepare_candidate(self, batch, *, force_refresh=False):
        """Replay a bounded activation window and let the recipe evaluate a possible update."""
        self._require_awake()
        from qorerl.recipes.calibration import outlier_report

        config = self.cfg.calibration
        handler = self.cfg.recipe.candidate_handler
        if not config.discovery_only and handler is None:
            raise ValueError("This recipe cannot prepare candidates")
        if batch.policy_version.recipe_id != self.policy_version.recipe_id or (
            self.policy_version.weight_version - batch.policy_version.weight_version not in (0, 1)
        ):
            raise ValueError("Calibration input did not come from the current or preceding rollout policy")
        if not batch.trajectories or any(
            t.policy_version != batch.policy_version for t in batch.trajectories
        ):
            raise ValueError("Calibration requires a nonempty rollout batch with consistent policy identity")
        if config.evaluation_scope == "model_logits":
            from qorerl.engines.calibration_replay import CalibrationReplay, build_frozen_probe_plan

            frozen_probe = None
            if config.frozen_probe_max_rows > 0:
                frozen_probe = getattr(self, "_frozen_probe_plan", None)
                if frozen_probe is None:
                    frozen_probe = build_frozen_probe_plan(
                        batch.trajectories,
                        config.frozen_probe_max_rows,
                        strategy=config.sampling_strategy,
                        position_sampling=config.position_sampling,
                        max_rows_per_group=config.max_rows_per_group,
                        max_seq_len=config.max_seq_len,
                    )
                    self._frozen_probe_plan = frozen_probe
            replay = CalibrationReplay(
                self, batch.trajectories, config.max_rows, frozen_probe=frozen_probe
            )
            return handler.prepare_model_candidate(
                self.cfg,
                self.recipe_state,
                self.recipe_installation,
                replay,
                force_refresh=force_refresh,
            )
        samples = self._sample_calibration_inputs(batch.trajectories, config.max_rows)
        if not samples:
            return CandidatePreparation(None, [])
        if config.discovery_only:
            precision = getattr(self.cfg.recipe, "precision", None)
            return CandidatePreparation(None, outlier_report(samples, config, precision=precision))
        candidate, evidence = handler.prepare_candidate(
            self.cfg, self.recipe_state, self.recipe_installation, samples
        )
        return CandidatePreparation(candidate, evidence)

    def apply_candidate(self, artifact, *, initial=False):
        """Install the recipe payload and expose its new identity for weight publication."""
        self._require_awake()
        handler = self.cfg.recipe.candidate_handler
        if handler is None:
            raise ValueError("This recipe cannot apply candidates")
        handler.apply_candidate(self.cfg, self.recipe_state, artifact, initial=initial)
        self.policy_version = PolicyVersion(
            self.policy_version.weight_version, self.recipe_state.active_identity
        )
        return self.policy_version

    def update(self, batch):
        self._require_awake()
        if batch.policy_version != self.policy_version:
            raise ValueError(
                f"Learner policy {self.policy_version} cannot consume batch {batch.policy_version}"
            )
        count = len(batch.trajectories)
        if not count or not torch.isfinite(batch.advantages).all():
            raise ValueError("Invalid advantages or empty batch")
        sums = dict(loss=0.0, ratio_sum=0.0, abs_log_ratio_sum=0.0, clipped_tokens=0, tokens=0)
        last_norm = 0.0
        active = bool(batch.advantages.count_nonzero())
        pre_update = dict(ratio_sum=0.0, abs_log_ratio_sum=0.0, clipped_tokens=0, tokens=0)
        pre_update_max = 0.0
        pre_update_log_ratio_min = float("inf")
        pre_update_log_ratio_max = float("-inf")
        pre_update_tail_pos = []
        pre_update_tail_neg = []
        probe = getattr(self, "recipe_probe", None)
        observations, probe_seconds = [], 0.0
        if probe is not None:
            probe.begin(
                step=self.policy_version.weight_version + 1,
                weight_version=self.policy_version.weight_version,
                optimizer_steps=self.optimizer_steps,
            )
        total_response_tokens = sum(len(t.response_ids) for t in batch.trajectories)
        loss_reduction = getattr(self.cfg, "loss_reduction", "sequence_mean")
        clip_epsilon_high = getattr(self.cfg, "clip_epsilon_high", None)
        chunk_tokens = getattr(self.cfg, "loss_chunk_tokens", 512)
        recompute_active = getattr(self.cfg, "recompute_granularity", None) is not None
        for epoch in range(self.cfg.update_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            with ExitStack() as grad_hooks:
                if active and probe is None:
                    # Stream each BF16 parameter gradient into its FP32 master buffer
                    # and release param.grad immediately during backward(), avoiding a
                    # full-model (~15 GiB on 8B) second gradient copy alongside master.grad.
                    for param, master in zip(self.parameters, self.master_parameters, strict=True):

                        def _accumulate_grad(p, target=master):
                            if p.grad is not None:
                                if target.grad is None:
                                    target.grad = p.grad.detach().to(dtype=torch.float32, copy=True)
                                else:
                                    target.grad.add_(p.grad.detach())
                                p.grad = None

                        grad_hooks.callback(param.register_post_accumulate_grad_hook(_accumulate_grad).remove)
                for start in range(0, count, self.cfg.micro_batch_size):
                    indices = list(range(start, min(start + self.cfg.micro_batch_size, count)))
                    microbatch = collate_microbatch(batch, indices, self.pad_id, self.device)
                    self.model.zero_grad(set_to_none=True)
                    mb_active = active and bool(microbatch.advantages.count_nonzero())
                    run_with_grad = mb_active or (probe is not None and epoch == 0 and start == 0)
                    use_train_mode = run_with_grad and recompute_active
                    if use_train_mode:
                        # Megatron-Core gates _checkpointed_forward and selective recompute on
                        # module.training; dropout is fixed to 0.0 in MegatronLearner.
                        self.model.train()
                    try:
                        with nullcontext() if run_with_grad else torch.no_grad():
                            loss, stats = grpo_loss(
                                self.logits(microbatch.input_ids),
                                microbatch,
                                self.cfg.clip_epsilon,
                                clip_epsilon_high=clip_epsilon_high,
                                loss_reduction=loss_reduction,
                                chunk_tokens=chunk_tokens,
                                tail_k=4 if epoch == 0 else 0,
                            )
                        if epoch == 0:
                            # No optimizer step has happened yet. Same snapshot and
                            # recorded tokens isolate engine mismatch from policy learning.
                            for key in pre_update:
                                pre_update[key] += stats[key]
                            pre_update_max = max(pre_update_max, stats["abs_log_ratio_max"])
                            pre_update_log_ratio_min = min(
                                pre_update_log_ratio_min, stats["log_ratio_min"]
                            )
                            pre_update_log_ratio_max = max(
                                pre_update_log_ratio_max, stats["log_ratio_max"]
                            )
                            for rec in stats.get("tail_pos", ()):
                                rec_copy = dict(rec)
                                rec_copy["seq_idx"] = int(indices[rec_copy.pop("row")])
                                pre_update_tail_pos.append(rec_copy)
                            for rec in stats.get("tail_neg", ()):
                                rec_copy = dict(rec)
                                rec_copy["seq_idx"] = int(indices[rec_copy.pop("row")])
                                pre_update_tail_neg.append(rec_copy)
                            pre_update_tail_pos.sort(key=lambda r: r["delta"], reverse=True)
                            pre_update_tail_pos = pre_update_tail_pos[:4]
                            pre_update_tail_neg.sort(key=lambda r: r["delta"])
                            pre_update_tail_neg = pre_update_tail_neg[:4]
                        fraction = (
                            (stats["tokens"] / total_response_tokens)
                            if loss_reduction == "token_mean"
                            else (len(indices) / count)
                        )
                        # Do not average microbatch means equally: the last may be smaller.
                        if mb_active:
                            (loss * fraction).backward()
                            if probe is not None:
                                pairs = zip(self.parameters, self.master_parameters, strict=True)
                                for param, master in pairs:
                                    if param.grad is not None:
                                        grad = param.grad.detach().to(dtype=torch.float32, copy=True)
                                        if master.grad is None:
                                            master.grad = grad
                                        else:
                                            master.grad.add_(grad)
                        # The zero-advantage path has no backward to free its graph.
                        # Drop its last root before allocating any replay intermediates.
                        del loss
                    finally:
                        if use_train_mode:
                            self.model.eval()
                    if probe is not None and epoch == 0 and start == 0:
                        # Canonical snapshots were captured before rotation. Replay
                        # after backward releases training activations first; no
                        # optimizer update has changed either the weights or version.
                        observations, probe_seconds = probe.finish()
                    sums["loss"] += stats["loss"] * fraction / self.cfg.update_epochs
                    for key in ("ratio_sum", "abs_log_ratio_sum", "clipped_tokens", "tokens"):
                        sums[key] += stats[key]
            # Release model parameter gradients before optimizer.step() allocates
            # first-step AdamW state; master.grad already holds the FP32 accumulation.
            self.model.zero_grad(set_to_none=True)
            if active:
                last_norm = torch.nn.utils.clip_grad_norm_(
                    self.master_parameters, self.cfg.max_grad_norm, error_if_nonfinite=True
                ).item()
                self.optimizer.step()
                with torch.no_grad():
                    for param, master in zip(self.parameters, self.master_parameters, strict=True):
                        if not torch.isfinite(master).all():
                            raise FloatingPointError("Optimizer produced non-finite parameters")
                        param.copy_(master)
                self.optimizer_steps += 1
            self.optimizer.zero_grad(set_to_none=True)
        self.policy_version = PolicyVersion(
            self.policy_version.weight_version + 1, self.policy_version.recipe_id
        )
        tokens = sums["tokens"]
        metrics = {
            "loss": sums["loss"],
            "ratio_mean": sums["ratio_sum"] / tokens,
            "abs_log_ratio_mean": sums["abs_log_ratio_sum"] / tokens,
            "clip_fraction": sums["clipped_tokens"] / tokens,
            "pre_update_ratio_mean": pre_update["ratio_sum"] / pre_update["tokens"],
            "pre_update_abs_log_ratio_mean": pre_update["abs_log_ratio_sum"] / pre_update["tokens"],
            "pre_update_abs_log_ratio_max": pre_update_max,
            "pre_update_log_ratio_min": pre_update_log_ratio_min,
            "pre_update_log_ratio_max": pre_update_log_ratio_max,
            "pre_update_tail_pos": pre_update_tail_pos,
            "pre_update_tail_neg": pre_update_tail_neg,
            "pre_update_clip_fraction": pre_update["clipped_tokens"] / pre_update["tokens"],
            "gradient_norm": last_norm,
            "optimizer_steps": self.optimizer_steps,
            "skipped_zero_advantage": not active,
            "weight_version": self.policy_version.weight_version,
        }
        if probe is not None:
            # Host capture + replay wall time may include queued training work;
            # this is not an isolated measurement of instrumentation overhead.
            metrics.update(recipe_observations=observations, recipe_probe_seconds=probe_seconds)
        return metrics

    def _checkpoint_dict(self):
        return {
            "schema": 2,
            "model": cpu_tree(self.model.state_dict()),
            "master_parameters": cpu_tree(self.master_parameters),
            "optimizer": cpu_tree(self.optimizer.state_dict()),
            "policy_version": asdict(self.policy_version),
            "optimizer_steps": self.optimizer_steps,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if self.device == "cuda" else None,
            "recipe_state": self.recipe_state.to_dict() if hasattr(self, "recipe_state") else None,
        }

    def checkpoint(self):
        stream = io.BytesIO()
        torch.save(self._checkpoint_dict(), stream)
        return stream.getvalue()

    def save_checkpoint_file(self, path, *, compute_sha256=False):
        """Stream checkpoint directly to disk without copying multi-GB payloads through Ray Plasma."""
        import hashlib

        torch.save(self._checkpoint_dict(), path)
        if not compute_sha256:
            return None
        hasher = hashlib.sha256()
        with open(path, "rb") as handle:
            while chunk := handle.read(64 * 1024 * 1024):
                hasher.update(chunk)
        return hasher.hexdigest()

    def restore(self, payload):
        state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        if state.get("schema") == 1:
            # Checkpoints written before the role/naming refactor.
            policy_version = PolicyVersion.from_dict({"weights": state["version"], "recipe": state["recipe"]})
            saved_parameters = state["masters"]
        elif state.get("schema") == 2:
            policy_version = PolicyVersion.from_dict(state["policy_version"])
            saved_parameters = state["master_parameters"]
        else:
            raise ValueError("Checkpoint schema is incompatible")
        expected_id = self.cfg.policy_recipe_id
        if hasattr(self, "recipe_state"):
            expected_id = self.recipe_state.validate(state.get("recipe_state"))
        elif state.get("recipe_state") is not None:
            raise ValueError("Checkpoint contains unsupported recipe state")
        if policy_version.recipe_id != expected_id:
            raise ValueError("Checkpoint recipe is incompatible")
        self.model.load_state_dict(state["model"], strict=True)
        with torch.no_grad():
            for master, saved in zip(self.master_parameters, saved_parameters, strict=True):
                master.copy_(saved)
        self.optimizer.load_state_dict(state["optimizer"])
        if hasattr(self, "recipe_state"):
            self.recipe_state.load(state["recipe_state"])
        self.policy_version = policy_version
        self.optimizer_steps = state["optimizer_steps"]
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])

    def close(self):
        pass
