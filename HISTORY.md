# History

What happened and when, newest first. One short entry per event: date, what, why. Current state lives in `SPECIFICATION.md`.
Add an entry in the same commit as any decision or notable change. Per-package as-built notes and measurements are in
`PROGRESS.md` and `docs/redesign.md`; the design before the redesign is `docs/design-history.md`. Dates before 2026-11-23
come from those files (the local git history starts later).

## 2027-01-02: Parakeet's weights are mapped, not copied
- Parakeet's INT8 weights are the converted file's own pages now (`io/mapped`), not a copy in memory: the phone closed the app and its keyboard "for memory". Measured on x86-64 with the released model: private memory with the model loaded and two transcriptions 805 MB before, 172 MB after (610 MB is file-backed and can be dropped); same words, same time (257 and 271 ms). If the system refuses the mapping, the file is read as before.

## 2027-01-02: Kokoro-82M text to speech
- `speech/kokoro`: the port of Kokoro-82M (Oscar, 1 Jan 2027: the voice he picked for the Odysx assistant), reading the published ONNX export; `speech/convnet` holds the convolutions it shares with `speech/vits` (VITS output byte-identical before and after); `io/onnx` keeps node names.
- Checked against onnxruntime 1.29 on af_heart: same length, every stage up to the sine source's spectrum equal to 1e-4 or better, log-spectrum gap of the waveform 0.09 (the reference with itself at another optimisation level: 0.03); the rest is the phases of empty frequency bins, which are rounding noise in both. Whisper hears the same words from both.
- A 4.25 s sentence took 1.7 s on 4 x86 cores (onnxruntime: about 1 s); about 56 GFLOP a second of speech, 14 times Piper's medium voice. Phone not timed.
- Blind promises in `speech/spec/kokoro`: the real-model test found a crash on a bad tokenizer id, fixed. Eldprov (votum f77b060b): 0 DISPROVED, 0 of 50 PROVED (gemm's tasks and system call are not read yet).
- `kokorotry` also tries speeds: 0, below 0, 100 and above, and not a number are errors, 99 is not. All of it holds on the real model.

## 2026-12-30: speech fixes for Odysx's own voice

- 2026-12-30: speech: numbers with several points (0.1.4110, dates, addresses) no longer index outside the digit table; a Piper voice no longer refuses a sentence over a dash, ellipsis or curly quote; gemm counts cores on Android (sysconf 97). Found by the review of Odysx's own voice on the phone.

## 2026-12-30: Parakeet leans to hot words
- `speech/hotword.olang` and `Parakeet.Transcribe(x, hot)` (Oscar: dictation misses rare words that show up in the context, also words outside the vocabulary, and must never start writing its own). After the greedy pass, places whose words sound like a hot word are read both ways and scored by the transducer's likelihood over the frames; the hot word is written where it is not much less likely. It only replaces written words, so silence stays silence. Greedy bias during decoding was not built: it cannot take back a half-written word and can write words that were not there.
- Measured (after the review fixes): synthetic voices, rare and made-up names 22 to 80 of 104 right, two wrong hot words; LibriSpeech test-clean (300 clips, 40 distractors each) 347 to 416 of 443, words wrong 3.15 to 1.95 %; noise clips unchanged; about 0.07 s more per clip on 4 x86 cores. Other voices and names not tuned on, measured before the review fixes: 23 to 57 of 63. A phone was not timed.

## 2026-12-29: saving a model works on Windows
- `io/checkpoint`: `Save` and `Bytes` removed their scratch file while still holding it open. Linux allows that, Windows refuses (`os.Error.Denied`), so the Odysx PC app could never convert the new speech model: it redid the conversion at every start and left a 645 MB file behind. The reading now happens in functions of its own, which close the file.
- Regression test `Writer.Save "the scratch file is closed and removed"`; it fails only in a Windows build: `olang test -target x86_64-windows-gnu io/checkpoint.olang` (runs under Wine).

## 2026-12-23: Whisper's encoder leaves nothing behind
- `speech/whisper`: the encoder's passes are spawned directly instead of through lambdas: what a lambda given to a task captured was copied beside it and kept as long as the model, 8 KB a window (olang fault, reported). Found as slow growth in a program that listens all day. A test reads 300 windows and pins the memory.

## 2026-12-23: a system's rules are read through a writable system
- `System.AttachedAt` takes the system writable, and with it the learner's `pruneRoom` and `slotsOf`: the `Rule` it gives back can hold a writable reference (`Rule.Custom`), which a read-only system may not hand out (olang T25c). `dyn/learn`, `dyn/store` and `examples/mnist_learn` did not build since olang 2c4793fdd (2026-11-29), which reads `rules[i]` in place and so began to see it.
- `dyn/learn`'s own tests are the regression test: they do not build without the change.

## 2026-12-21: research programme dropped
- Oscar: "we're not actually doing any research at all anymore for any kind of language model or anything. We dropped this." oann stays a library; settling and language-model research as a programme ends. README, PLAN, SPECIFICATION and DECISIONS marked.

## 2026-12-01: Whisper keeps its confidence
- `speech`: greedy decoding keeps each chosen token's log-probability (`Whisper.Scores`, `Segment.Logp`, `Least`), so a caller can see how sure the model was.

## 2026-11-28: Vulkan backend and open-weight models
- `kernels/vk` (`-define Vulkan=true`) reaches AMD, Intel and integrated GPUs; products by tiled plans, checked on software Vulkan, an RTX 4060 and a Radeon integrated GPU (`docs/vulkan.md`).
- `llm/` decodes on a Vulkan device and on CUDA; CPUs without AMX get split one-row products and 4/8-bit weight dots.
- `image/` runs FLUX.2 klein text-to-image on the CPU and on Vulkan; `speech/` gained speaker vectors and who-spoke-when.

## 2026-11-27: Fine-tuning
- Qwen3 fine-tuning merged: frozen weights, LoRA, NF4 QLoRA, chunked cross entropy, recompute (`make qlora`); GPU language-model training (GP9) with BF16 graphs.

## 2026-11-23 to 2026-11-26: speech and CPU kernels
- Whisper (INT8 decoder, prompts), text to speech (G2P, VITS, English and Swedish voices), keyword spotting.
- BF16 pair-dot GEMM (`vdpbf16ps`), INT8 dots on `vpdpbusd`/`sdot`; Windows target fixes (64-bit seek, core count).
- Migrated to olang's `~` links and `is null`.

## 2026-11-21: settling research tools
- Products split under one join, halting on a stable answer, message passing over sparse graphs, best-of-N by a model's own score, pinned allocation-free settles (`PROGRESS.md`).

## 2026-12-28: Parakeet TDT 0.6b v3 in olang (`speech/parakeet`)
- Ported for dictation that Oscar can use: on 220 test clips (FLEURS en_us clean and 15 dB noisy, LibriSpeech under 4 s) 5.3 / 7.7 / 2.6 % words wrong against whisper-base's 13.8 / 21.0 / 8.4; the reference (sherpa-onnx) 5.6 / 7.1 / 2.5.
- INT8 products quantize each input row and total the bytes with the target's byte dot (olang: sdot on aarch64 as of 2026-12-28); summing whole rows instead of 16 bytes a helper call made it 5x faster.

## 2026-11-18: GPU route finished
- GP1 to GP8: cuBLAS and cuBLASLt products, own kernels by NVRTC, the settle and `ad` on the GPU, CUDA graphs; GP4 sets the default device as PyTorch does (`device.SetDefault`).
- One graph energy with three trainers (backprop through steps, exact implicit gradient, equilibrium propagation); Anderson acceleration for the exact adjoint.
- The agent's store and sleep mechanisms live in `dyn` (`dyn/store`, `dyn/sleep`, `dyn/recur`).

## 2026-11-16/17: kernels, pruning, certificates
- INT8 on `vpdpbusd` and the grouped lane total; pruning at run time (masks, tiles, ranks); settle options (Anderson, Gauss-Seidel) and the spectral then block-norm certificates.

## 2026-11-15: the redesign lands (C3)
- The round-3 design of `docs/redesign.md` replaces the round 1-2 modules; old code stays at tag/branch `pre-c3`. READMEs lose their history (moved to `PROGRESS.md`, 2026-11-16).
- oann starts building on olang version 1.
