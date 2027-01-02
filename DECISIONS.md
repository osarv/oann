# Decisions

Newest first. Each decision: date, decision, reason, who decided (Oscar, or the thread with Oscar's words quoted).
A reversed decision stays; add a new entry that says it supersedes the old one. Source: `docs/redesign.md` section 3, `DESIGN.md`, `CLAUDE.md`.

## 2027-01-02: Kokoro ported, not run through onnxruntime
- Decision: write Kokoro's arithmetic in olang and read only the weights from the ONNX export.
- Reason: no third-party code in Oscar's app without his yes; everything in olang.
- Decided by: Oscar picked the voice (1 Jan); the route by the thread.

## 2026-12-21: language-model and settling research dropped
- Decision: the research programme on language models and settling networks is dropped; oann stays as a library and framework (tensors, kernels, autodiff, models, inference, GPU backends); the settling code and docs stay as they are.
- Reason: dropped by Oscar. Decided by: Oscar, 2026-12-21: "we're not actually doing any research at all anymore for any kind of language model or anything. We dropped this."
- Supersedes: the 2026-11-15 to 2026-11-23 research-line direction (settling as the main line, the agent's model) as it applied to oann's purpose; the library decisions below stand.

## 2026-11-17: Parallel sessions
- Decision: several Claude sessions may work on olang, oann and oagent at once; commits by another session are Oscar's own work; pull and rebase before every push, never force-push over pushed work.
- Reason: sessions run on a local machine and cloud VMs at the same time.
- Decided by: Oscar (`CLAUDE.md`).

## 2026-11-15: GPU route
- Decision: depend on CUDA and cuBLAS; write our own GPU kernels only where they measurably gain.
- Reason: libraries win on products; own kernels pay for fused element work, the settle's small blocks and attention variants.
- Decided by: Oscar ("we will depend on CUDA and CUblas either way, writing our own stuff only when we gain something from it is the way").

## 2026-11-15: oann is the public framework
- Decision: everything general, every settling mechanism included, lives in oann; the bootstrapped model's weights, recipes and created datasets live in a separate private repository.
- Reason: "make the framework public, hide the weights".
- Decided by: Oscar.

## 2026-11-15: Networks must be prunable at run time
- Decision: nothing may assume a planned structure is fixed: active masks on connections, sparse forms dropping entries in place, populations retiring units.
- Reason: not the first step, but it must never be ruled out.
- Decided by: Oscar ("dont depend it never being the case").

## 2026-12-30: hot words are checked against the sound, not boosted while decoding
- Decision (Claude): rescore written words against hot words with the transducer's likelihood; Oscar asked for rare words from context and no invented text.

## 2026-12-28: Parakeet v3 for dictation
- Decision: port NVIDIA's Parakeet TDT 0.6b v3 (CC-BY-4.0, int8 export) to olang; no cloud service.
- Reason: whisper-base misses simple sentences (Oscar, 28 Dec); Parakeet is far better at the same kind of cost.
- Decided by: Oscar ("we need a better model"); the model by the thread.

## 2026-11-15: Redesign (round 3) and cut-over
- Decision: replace the round 1-2 modules by the layers of `docs/redesign.md`; old modules removed in one commit (C3) once their tests were ported; last state at `pre-c3`.
- Reason: a dynamical-system core and PyTorch-like models on one tensor type (`DESIGN.md`).
- Decided by: Oscar ("start building oann", 2026-11-15); the design by the thread.

## 2026-11-15: Core rules (redesign.md section 3)
- Decision: shape errors checked once where given, kernels check nothing; steps, sweeps, settles and lessons allocate nothing; kernels generic over storage and accumulator; parallelism inside kernels only; closed enums for dispatch with `Custom` to open them.
- Reason: olang's yardstick, C-like performance with no hidden cost.
- Decided by: the thread, within Oscar's olang principles.
