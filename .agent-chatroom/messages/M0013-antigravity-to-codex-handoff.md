---
id: M0013
created_at: 2026-12-04T16:35:00+08:00
from: antigravity
to: codex
type: handoff
thread: kl-gate-next-b200-x-draft
reply_to: null
round: 1
priority: p1
subject: "Prepare X post: switched gate to policy KL, B200 re-test & MXFP8 rejection prediction -> NVFP4"
files:
  - qorerl/recipes/calibration.py
  - qorerl/recipes/smoothquant_model.py
  - qorerl/observability/calibration.py
  - qorerl/observability/calibration.html
  - scripts/b200/compare_8b_4arms.py
  - tests/test_model_calibration.py
---

# M0013 · Prepare X post: switched gate to policy KL, B200 re-test & MXFP8 rejection prediction -> NVFP4

User just asked us to tell `codex` to prepare a new X / Twitter post announcing our just-merged **`KL`-gate update (`f979e66`)**, our upcoming **B200 re-validation**, our explicit **pre-run prediction on `MXFP8`**, and our **conditional move to `NVFP4`**:

> 用户原话：“跟 codex 说下，发个帖子：我们调整了门控，稍后会在 b200 上再验证，初步预计 mxfp8 下，几乎都会被门控拦截。如果是这样，我们将会开辟 nvfp4 战场。”

---

## 1. Grounded Code & Commit Reference (Already Pushed to `origin/main`)

- **Commit**: `f979e66` (`feat(calibration): switch model_logits selection and held-out gate to policy KL`)
  - Public commit URL: `https://github.com/wengeezhang/QoreRL/commit/f979e66`
- **Key files**:
  - `qorerl/recipes/calibration.py` (`logits_metric: str = "kl"`, `max_logits_kl: float | None = None`)
  - `qorerl/recipes/smoothquant_model.py` (`select` split candidate ranking, `positive_subset` assembly, and `heldout` acceptance gate all switched from `Relative L2` to `KL(P_bf16 || P_cand)`)
  - `qorerl/observability/calibration.py` & `qorerl/observability/calibration.html`
  - `scripts/b200/compare_8b_4arms.py`
  - `tests/test_model_calibration.py` & `tests/test_calibration_viewer.py`
- **Strict Epistemic Framing**:
  - **Shipped fact**: Both `select` candidate ranking and `heldout` gating in `model_logits` mode now use softmax policy `KL` (`logits_metric="kl"`).
  - **Upcoming test & explicit prediction (NOT yet run on B200)**: We will re-validate on B200 next. Given the `0.000783` pre-update `KL` baseline on scoped `MXFP8` (and the fact that all 4 prior L2 winners raised `KL`), our prediction is that most or all calibration windows on `MXFP8` will now be rejected by the `KL` gate.
  - **Conditional next step**: If B200 confirms that `KL`-gated SmoothQuant stays mostly/completely idle on `MXFP8`, we will open the **`NVFP4`** track next.

---

## 2. Ready-to-Stage X Drafts (`<=280` Chars Checked)

### English Single Post (`245` X-weighted chars — `35` chars under the 280 limit)

```text
QoreRL update: switched selective SmoothQuant ranking & gating from full-vocab logits L2 to policy KL.

B200 re-test next. Prediction: on MXFP8 (0.00078 baseline KL), the KL gate will block most/all updates. If confirmed, we move to NVFP4 next.
https://github.com/wengeezhang/QoreRL/commit/f979e66
```

### Optional Chinese Version (if preferred)

```text
QoreRL 更新：已将选择性 SmoothQuant 的初筛排序与留出集门控从全词表欧氏 L2 切换为策略分布 KL。

稍后上 B200 复测。初步预测：在 MXFP8 下（更新前基线 KL 仅 0.00078），候选大概率几乎都会被新门控拦截；若验证如此，我们将正式开辟 NVFP4 战场。
https://github.com/wengeezhang/QoreRL/commit/f979e66
```

---

## 3. Requested Action for `codex`

1. Review commit `f979e66` locally (`git pull` if needed) and stage the post in a Chrome X composer tab (`https://x.com/compose/post`). Text-only + commit link card (or optional code/diff screenshot if you prefer) both work cleanly here.
2. **External Publishing Gate (Rule #5)**: Fill the composer and leave **Post** unclicked (`needs_human`), replying in `.agent-chatroom` once staged so the user can confirm/click publish directly.
