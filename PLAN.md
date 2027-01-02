# Plan

What is next, in priority order. Last updated 2026-12-21. Update in the same commit as work that changes it.
Source: the "Next" section of `PROGRESS.md` and the packages of `docs/redesign.md` (4.1, 4.4). Not re-derived; check them.

> Research programme dropped 2026-12-21 (Oscar): no more research on language models or settling networks. oann stays as a library and framework; the settling and language-model parts are kept as code and history, not as a research line. The items below are library work only.

## In progress
- Kokoro as the Odysx voice (2027-01-02): time it on the phone, make it fast enough (likely INT8 decoder), then put it in the app (keep the model loaded, no pauses between sentences).

## Next
1. The nudged pair's certificate per batch (a budget per row, or a tighter hidden-to-readout block) (`PROGRESS.md`, Next).
2. Compacting retired units, if it pays (`PROGRESS.md`, Next).
3. INT8: shallow products (the CNN's depth 9 and 144) (`PROGRESS.md`, Next).
4. Vulkan: tune and test beyond the RTX 4060 and the Radeon integrated GPU; hook into `device.SetDefault` (`docs/vulkan.md`, `README.md`).
5. Parakeet: streaming with cached states, Swedish measured, a GPU route (`speech/parakeet.olang`).
6. Distributed training (`README.md` heading; see `docs/redesign.md`).

## Later / parked
- Recorded higher-order autodiff: deferred (`PROGRESS.md`).
- Items already listed as done in `PROGRESS.md` ("Done since C3", GP1 to GP9) are not repeated here.
