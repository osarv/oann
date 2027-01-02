# Specification

What this project must do, current state only. The story of why is in `HISTORY.md`; the decisions are in `DECISIONS.md`.
Change it in the same commit as the behaviour. The full design is `DESIGN.md` (layers and rules), the module plans and
acceptance numbers `docs/redesign.md` (4.3), the settling model `docs/settling.md`, usage `README.md`. This file only
summarises and points.

> Research programme dropped 2026-12-21 (Oscar): no more research on language models or settling networks. oann stays as a library and framework; the settling and language-model parts are kept as code and history, not as a research line.

## Purpose
oann is a public neural-network framework in olang: tensors, kernels, autodiff, a dynamical-system core for settling
networks, models, training, data and checkpoints; plus inference for openly licensed language, speech and image models.

## Must do
- Layers `tensor`, `kernels/`, `ad/`, `dyn/`, `nn/` and `models/`, `data/`, `io/`, `tools/` as in `DESIGN.md`, each importing only the layers above it.
- Kernels generic over storage (F32, BF16, F16, F8, I8) and accumulator; every model tested in F32 and BF16.
- A step, a sweep, a settle and a lesson allocate nothing, each with a test that asserts resident memory did not grow.
- Results the same for every thread count; per-operation gradient checks in F64.
- Choose the device once (`device.SetDefault`); GPU through CUDA (`-define Gpu=true`) and Vulkan (`-define Vulkan=true`).
- Run open-weight models: `llm/` (Qwen2/3), `speech/` (Whisper, Parakeet, VITS, Kokoro), `image/` (FLUX.2 klein); `make test` passes.
- Parakeet leans to hot words: one only replaces words the model wrote, where its score on the sound allows; no words written, nothing added (`speech/hotword.olang`).

- Kokoro follows onnxruntime on the same export (`speech/kokoro.olang` test, where the files are).

## Must never do
- Link a BLAS or use code other than olang (a kernel is olang; GPU kernels compile by NVRTC or SPIR-V from olang).
- Check shapes inside kernels; a caller's shapes are checked once where given (`? ShapeError`).
- Hold private material: weights, created datasets and agent recipes belong to a separate private repository.

## Targets
Linux, Windows and aarch64 (CPU, with AMX/AVX-512/dotprod paths); NVIDIA GPUs (CUDA); Vulkan GPUs; FPGA via the fixed-point `board/` backend. MIT licence (`LICENSE`).
