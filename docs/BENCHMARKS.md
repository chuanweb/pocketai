# Benchmarks (2026-12-14)
Model: SmolLM2-135M-Instruct Q8_0 (138.1 MiB file; heap 25 MiB for KV cache/buffers at ctx cap 512; vocab 49152, 30 layers). Greedy decoding, batch 1, single thread, PocketAI scalar-C runtime compiled with clang -O2 (no -march flags; AVX2 kernel selected at run time).
Host: i7-13700T (hybrid P+E cores), Windows 11, host build of the same runtime code (NOT the UEFI environment). TSC 1.38 GHz (invariant TSC, not the boost clock). Temperature: **not measured**. Reproduce: `build\bench.exe <model> 96 <logical_cpu>` (source `tests/bench.c`).

| core | kernel | prompt tok | prefill tok/s | generation tok/s | 480-token prefill tok/s | gen ids (first 8) |
|---|---|---|---|---|---|---|
| P-core (cpu 0) | scalar C | 41 | 20.1 | 19.9 | 19.7 | 8241 20714 1789 2859 359 253 1502 282 |
| P-core (cpu 0) | AVX2+FMA+F16C | 41 | 103.6 | 94.8 | 89.2 | identical |
| E-core (cpu 17) | scalar C | 41 | 12.3 | 12.1 | 11.8 | identical |
| E-core (cpu 17) | AVX2+FMA+F16C | 41 | 37.0 | 35.6 | 33.5 | identical |

Notes
- AVX2 gives ~4.8x on the P-core; 95 tok/s x 138 MiB ≈ 13 GB/s ≈ the single-thread read bandwidth measured on this machine (12.4 GB/s), so Q8_0 decoding is now **memory-bandwidth bound**. More SIMD tuning will not help; smaller quantisation (Q4) or multiple cores would.
- Prefill is processed token by token (no batching), hence prefill tok/s ≈ generation tok/s. Batched prefill (matrix-matrix) is not implemented.
- Unpinned runs land on E-cores and are 2.5-3x slower: an unpinned first measurement gave 12 -> 37 tok/s; on hybrid CPUs always report the core.
- Tried and removed: 4-row blocking (slower), int8-activation `maddubs` kernel (74 tok/s on P-core, slower than the f32-activation kernel, and less accurate).
- Context length affects speed little at 512 (attention is a small part): 89 vs 95 tok/s.
- **UEFI/QEMU (TCG software emulation, 1 GiB, no KVM): scalar 0.18 tok/s, AVX2 0.33 tok/s (16 tokens, prompt 37 tokens: 112 s)** — emulation speed, not hardware speed. No real-hardware UEFI benchmark exists yet.
- Hardware AVX state: in QEMU/EDK2 the firmware leaves YMM state disabled; the `avx on` command enables CR4.OSXSAVE + XCR0 (ring 0). Not verified on real firmware.

## Accuracy vs PyTorch
`tools/testing/ref_logits.py`: transformers (PyTorch, GGUF dequantised to fp32) vs PocketAI on the 37-token chat prompt, all positions: max |logit diff| 1.5e-4 (scalar) / 1.3e-4 (AVX2) with logits spanning -31..41; mean abs diff 1.4e-5; argmax identical 37/37; top-5 set identical 37/37; mean cosine 1.00000000. (Differences are float summation order.)

## Gemma 4 E2B Q4_K_M (2026-12-15)
| Where | Kernel | Result |
|---|---|---|
| Host (i7-13700T, native, P-core not pinned), 16-token prompt forward | scalar K-quant | ~33 s total |
| same | AVX2 Q4_K/Q6_K | ~5 s total (includes ~1 GB of file reads at start) |
| UEFI in QEMU+WHPX, 8 GB | scalar | prompt 18 tok 70 s; reply 0.15 tok/s |
| UEFI in QEMU+WHPX, 8 GB | AVX2 | prompt 16 tok 8.3 s; reply 1.4-1.8 tok/s (8 and 27 tokens) |
Virtualised numbers only; not comparable to bare metal. Accuracy: see `docs/TESTING.md` "Gemma 4 E2B".
