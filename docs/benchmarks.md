# Benchmarks

Measured on 24 December 2026 at commit `e9ff6c4`.

## Setup

| | |
| --- | --- |
| Machine | Apple M1, 8 GB memory, on battery with Low Power Mode off |
| System | macOS 27.3, Apple clang 17.0.0, Release build |
| Work | Single-precision `C = A × B` on square matrices |
| Baseline | Apple Accelerate `cblas_sgemm` |
| GPU | Metal through wgpu-native 27.0.4.0 |

Each program was run three times. Within a CPU run, every kernel gets one warm-up and five timed repetitions, and the fastest counts. The tables show the median of the three runs, with the lowest and highest in parentheses. Other programs were open (load average 5 to 6), so expect somewhat different numbers on an idle machine.

## CPU

GFLOPS, higher is better.

| Level | Kernel | 256³ | 512³ | 1024³ |
| --- | --- | --- | --- | --- |
| L1 | naive | 2.2 (2.0–2.2) | 1.9 (1.8–1.9) | 1.7 (1.7–1.7) |
| L2 | reordered loops | 2.2 (1.9–2.2) | 1.9 (1.8–1.9) | 1.7 (1.7–1.7) |
| L3 | register accumulation | 5.7 (5.3–5.7) | 5.9 (5.9–6.0) | 6.0 (6.0–6.1) |
| L4 | 1×4 micro-kernel | 8.6 (8.1–8.7) | 7.4 (7.3–7.5) | 6.7 (6.6–6.8) |
| L5 | cache blocking | 13.9 (13.6–14.2) | 13.4 (13.4–13.7) | 11.1 (11.1–11.1) |
| L6 | packing | 13.9 (13.7–14.0) | 14.0 (14.0–14.0) | 13.6 (13.6–13.7) |
| L7 | NEON 4×4 | 36.0 (35.3–36.3) | 35.9 (35.9–36.2) | 33.9 (33.9–33.9) |
| L8 | OpenMP | 124.4 (124.2–131.6) | 163.6 (160.5–166.0) | 182.4 (140.2–183.1) |
| L9 | wide micro-kernel | 73.5 (70.2–75.8) | 74.6 (73.5–74.7) | 69.3 (68.4–70.6) |
| L10 | prefetch and pipelining | 76.6 (74.0–80.0) | 79.5 (79.0–79.5) | 73.1 (72.9–73.1) |
| L11 | BLIS five-loop | 52.1 (50.9–52.5) | 65.0 (64.5–65.1) | 64.0 (62.4–64.5) |
| L12 | autotuned | 61.7 (60.6–61.8) | 65.4 (65.1–65.9) | 67.0 (66.7–67.1) |
| L14 | Strassen, one level | 25.5 (25.2–26.5) | 58.7 (57.2–61.2) | 68.6 (68.3–68.9) |
| | Accelerate | 1124.4 (1023.4–1273.2) | 1323.6 (1320.0–1331.5) | 999.0 (996.8–1002.3) |

L8 uses several threads. The other fastBLAS kernels use one. L13 is roofline analysis, so it has no kernel.

## GPU

| Kernel | 256³ | 512³ | 1024³ |
| --- | --- | --- | --- |
| naive WGSL | 22.1 (22.1–27.1) | 78.1 (77.9–78.2) | 84.5 (84.5–84.5) |

## What the numbers show

- At 1024³, the best single-threaded kernel (L10) is about 43 times faster than the naive one. OpenMP (L8) reaches about 107 times.
- Reordering the loops (L2) made no measurable difference here. We have not investigated why.
- L11 and L12 are slower than L10 at these sizes. Larger matrices have not been measured.
- Accelerate is still about 5 times faster than our best result at 1024³. It uses Apple's AMX hardware, which these kernels do not.

## Reproduce

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target bench_gemm gpu_gemm
./build/cpu/bench_gemm
./build/gpu_gemm
```

## Pending

2048³ and larger, thread scaling, energy use, a comparison with MLX, and other Apple silicon chips.
