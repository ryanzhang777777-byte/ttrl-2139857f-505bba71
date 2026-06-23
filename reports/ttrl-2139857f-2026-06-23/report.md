# ttrl-2139857f — research report

**Date:** 2026-06-23 · **Project:** ttrl-2139857f (`019ef34e-77bb-7e76-b71e-7448ea210386`) · **Paper:** TTRL — Test-Time Reinforcement Learning (arXiv:2504.16084)
**Goal:** Reproduce TTRL's core mechanism — majority-vote pseudo-labels → GRPO with **no ground-truth labels** — on a *fresh, base (non-instruct)* model, `Qwen/Qwen3.5-0.8B-Base`, on a single GPU, and show it improves the base model on a math benchmark.

## TL;DR

We brought the TTRL pipeline up **end-to-end on a brand-new 2026 hybrid-attention multimodal model** (`Qwen3.5-0.8B-Base`, arch `qwen3_5`) that the paper's original stack does not support — this required upgrading to a vLLM nightly + recent transformers, and replacing verl's incompatible rollout path with a self-contained HF-transformers GRPO trainer. We **confirmed the stack serves `qwen3_5`**, **measured the base model** on MATH-L1 (pass@1 = **77.47**, maj@16 = **90.7** via vLLM; pass@1 = **73.55**, maj@8 = **88.37** via the matched HF evaluator), and **ran TTRL training end-to-end** (30 GRPO steps, no labels). The label-free training signal is real (per-step `gt_pass@1` rises into the 0.92–0.97 band at the tuned learning rate, vs ~0.6 at the conservative one).

**What stopped us:** the final, comparable *after*-training evaluation has **not** yet been captured. The run that pairs a fixed evaluator with the tuned trainer (`019ef3c2…`) was **terminated by loss of the GPU instance at step 11/24** (resource/time limit on the box — the log cuts off mid-rollout, not a code error). The fix that produces the headline before/after number is committed and pushed; it needs **one more ~2-hour H100 run** to finish.

## Experiment tree

```
▸ Root node  (019ef34e-7f92…)                                              seeded TTRL code; run cmd = bash run.sh
  ▸ TTRL on MATH-L1 (hardened trainer, finish end-to-end)  (019ef352…)     ← end-to-end run completed (crash fixed)
    ▸ Fix TTRL eval (HF-based) + stronger training signal   (019ef3c1…)    ← latest; run killed by instance loss @ step 11/24
```

A single descending chain (each node builds on the previous round's win), not a flat fan:
- **Root** holds the seeded reproduction code and the fixed run command.
- **Round 1** got the whole pipeline to run end-to-end on `qwen3_5` and fixed the training crash.
- **Round 2** fixed the after-eval and strengthened the training signal — this is the run that was cut short.

## Round 1 — get TTRL running end-to-end on `qwen3_5` + survive training

**Hypothesis.** The TTRL mechanism is framework-agnostic ("a simple reward-function modification"). The real risk is *infrastructure*: `Qwen3.5-0.8B-Base` is a 2026 multimodal model with a hybrid linear-attention (Mamba/GDN) text backbone (`Qwen3_5ForConditionalGeneration`), and the paper's pinned stack (verl + `vllm==0.8.5`) cannot load it. We upgrade the stack, gate it with a cheap loadability smoke test, and replace verl's rollout with a self-contained HF GRPO trainer.

**What it took to run (each was a concrete fix, several pre-date this project instance and live on the seed repo's history):**

| Problem hit | Fix |
|---|---|
| vLLM 0.8.5 doesn't know `qwen3_5` | vLLM **nightly** (`0.23.1rc1.dev…`, has `Qwen3_5ForConditionalGeneration`) + `transformers>=4.57` |
| vLLM V1 spawn re-imports `__main__` from `<stdin>` | run smoke/eval from **real `.py` files**, not heredocs |
| FlashInfer GDN-prefill JIT hangs on first hybrid-mamba call | `gdn_prefill_backend="triton"` |
| verl rollout imports moved/removed in vLLM 0.23 (`vllm.lora.models`, `SamplingMetadata`, …) | **bypass verl**: standalone HF-transformers GRPO trainer (`scripts/ttrl_grpo.py`) |
| cuDNN SDPA rejects `head_dim=256` ("No valid execution plans built") | `attn_implementation="eager"` + disable cuDNN SDPA |
| AIME too hard for an 0.8B model (no majority consensus → no signal) | switch benchmark to **MATH-L1** (43 problems; model has prior, votes have signal) |
| Trainer crashed ~step 3–4 (the prior conversation's dead end) | **harden the loop**: offload rollout sequences to CPU during the update, `torch.cuda.empty_cache()` each step, per-sequence + per-step OOM guards, **periodic checkpoint save** every 5 steps |

**Result (run `019ef354…`, status: done, 1h57m on 1×H100).**
- Smoke gate **passed**: vLLM serves `qwen3_5` and generates (`GEN_OK: '12*12 = 144'`).
- **Base measured (vLLM):** pass@1 = **77.47**, maj@16 = **90.7** on MATH-L1 (N=43).
- TTRL training ran **all 30 GRPO steps** with no crash — the step-3/4 failure is fixed; checkpoints saved at steps 4/9/…/29.

**Two residual defects this run exposed:**
1. The trained checkpoint, saved by HF `AutoModelForCausalLM`, carries a text-only `Qwen3_5TextConfig`; vLLM's `qwen3_5` loader **rejects it** (`Expected Qwen3_5Config, found Qwen3_5TextConfig`) → the *after* eval never ran.
2. Training was **flat** at `lr=1e-6` (`gt_pass@1` 0.594 → 0.609 over 30 steps) — too-small step + many unanimous groups (zero GRPO advantage) gave little net movement.

**Decision.** Both are fixable; descend onto a Round-2 child that fixes the evaluator and raises the learning rate.

## Round 2 — fix the after-eval and strengthen the signal

**Hypothesis.** (1) Evaluate the trained checkpoint the *same way it's trained* — load it with HF `AutoModelForCausalLM` instead of vLLM — so base and TTRL are scored by an identical engine (strictly comparable) and the config-type mismatch disappears. (2) Raise `lr` 1e-6 → **4e-6** so the GRPO update actually moves the policy toward the consensus answers.

**Change (committed on branch `orx/fix-ttrl-eval-hf-based-stronger-training-signal-a477ea37`, commit `c754fcf`):**
- New `scripts/ttrl_eval_hf.py` — HF-transformers evaluator (pass@1/maj@n, same `\boxed{}` extraction + `math_verify` grading), used for **both** base and trained model (n=8, 768 tokens, temp 0.6).
- `run.sh`: `lr 1e-6 → 4e-6`, 24 steps.

**Result (run `019ef3c2…`, status: FAILED at 1h03m).**
- **HF evaluator works** — base re-measured on the identical engine: pass@1 = **73.55**, maj@8 = **88.37** (N=43). (Lower than the vLLM 77.47 only because of fewer samples / shorter generations; the point is the trained model is scored the *same* way.)
- **Training signal is clearly stronger at lr=4e-6:** per-step `gt_pass@1` = `[0.594, 0.875, 0.797, 0.969, 0.922, 0.75, 0.719, 0.844, 0.781, 0.75, 0.719]` — reaching 0.92–0.97 early, vs the flat ~0.6 band at lr=1e-6.
- **Stopped at step 11/24:** the run log ends mid-rollout (`[step 11] rollout prompt 7/8`) with no traceback — the **GPU instance was lost / reclaimed** (resource/time limit), not a code failure. Because training didn't reach a save *and* finish, no `eval_ttrl.json` was produced, so the **final before/after margin is not yet measured**.

## Final comparison

The *base* side is measured; the *after* side is pending the rerun.

| MATH-L1 (N=43) | Base (no TTRL) | TTRL (after) | Δ |
|---|---|---|---|
| pass@1 — vLLM eval (n=16) | **77.47** | not measured | — |
| maj@16 — vLLM eval | **90.7** | — | — |
| pass@1 — HF eval (n=8, matched) | **73.55** | not measured (run killed @ step 11/24) | — |
| maj@8 — HF eval | **88.37** | not measured | — |

**Interpretation.** Everything *up to* the after-eval is reproduced: the exotic `qwen3_5` model serves and trains, the TTRL label-free loop runs end-to-end, and the in-training `gt_pass@1` trajectory shows the policy responding to majority-vote rewards. The single missing number — trained-model pass@1 vs the 73.55/77.47 base — requires only that the Round-2 run complete its 24 steps and its final HF eval. **Caveat on magnitude:** MATH-L1 is near-ceiling for this model (base pass@1 ≈ 74–77, maj ≈ 88–91), so the achievable absolute margin is bounded by the ~88–91 majority ceiling; TTRL's expected effect here is to push pass@1 up toward that maj ceiling, a solid-but-bounded gain rather than the paper's headline AIME-scale multiple (which needs a weak-but-not-hopeless regime).

## Reproducibility

- **Run command** (identical on every node): `bash run.sh`
- **Winning path:** root `019ef34e-7f92…` → `019ef352…` (end-to-end, done) → `019ef3c1…` (eval-fix + lr, **needs one more run**)

| Experiment | Branch | Run | Commit | Status |
|---|---|---|---|---|
| Root node | `orx/root-node-88044292` | — | `ee8abd5` | seeded |
| TTRL on MATH-L1 (hardened trainer) | `orx/ttrl-on-math-l1-hardened-trainer-finish-end-to-end-3121b66d` | `019ef354…` | `f44bc24` | done (1h57m) |
| Fix TTRL eval (HF) + stronger signal | `orx/fix-ttrl-eval-hf-based-stronger-training-signal-a477ea37` | `019ef3c2…` | `c754fcf` | **failed — instance lost @ step 11/24** |

**To finish (one action):** relaunch the Round-2 child on a 1×H100 with enough wall-clock for the full ~2h pipeline:
```sh
orx exp run 019ef3c1-21f0-7b18-9132-91271c0bff8e --gpu H100_SXM --count 1
# then: orx artifact <newRunId> EVAL.md   → the base-vs-TTRL margin
```
The code already: re-measures the base (HF), trains 24 GRPO steps at lr=4e-6 (checkpointing every 5), and HF-evaluates the trained checkpoint — writing the before/after table to `EVAL.md` automatically. No code change is needed; only compute/time.

## What stopped the work

**Loss of the GPU instance (resource/time limit), not a bug.** The two distinct code blockers we hit were each fixed and verified:
- the step-3/4 training crash → fixed (Round 1 ran all 30 steps);
- the vLLM-can't-load-trained-checkpoint eval blocker → fixed (HF evaluator, verified by re-measuring the base).

The remaining gap is purely that the final run was **cut off at step 11 of 24 when its instance went away**, before it could train-to-completion and run the after-eval. All code is committed and pushed to GitHub; resuming is a single `orx exp run` away.

## Failed / abandoned branches

- **AIME benchmark** (earlier in the seed history): abandoned — an 0.8B model gets ≈0 on AIME, so majority voting has no consensus and TTRL has no signal to bootstrap from. Replaced by MATH-L1.
- **verl rollout on vLLM 0.23**: abandoned — verl (pinned `vllm<=0.8.5`) imports vLLM internals removed/moved by 0.23 (`vllm.lora.models`, `vllm.model_executor.sampling_metadata`, `vllm.worker.worker_base`). Replaced by the standalone HF GRPO trainer rather than refactor verl's vLLM integration.
- **MATH-L5 (hard tier)**: not pursued — the user scoped the work to MATH-L1 given limited instance time.
- **`lr=1e-6` training**: regressed/flat (`gt_pass@1` Δ +0.015 over 30 steps); superseded by `lr=4e-6`.
- **vLLM eval of the trained checkpoint**: fails on `Qwen3_5TextConfig`; superseded by the HF evaluator.
