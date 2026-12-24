# fastBLAS

Matrix multiplication for Apple silicon, optimized one step at a time.

fastBLAS starts with three nested loops and adds one idea per level: register use, cache blocking, packing, NEON, threads. Every level is its own kernel, so you can read it, test it and measure what it gained. A second track does the same on the GPU with WebGPU.

**Status:** Experimental. All CPU kernels are implemented and tested. On the GPU, only the naive kernel is done. This is a project for learning and measurement, not a replacement for a production BLAS.

## Results

Single-precision multiplication of two 1024 × 1024 matrices on an Apple M1:

| Kernel | GFLOPS | Compared with naive |
| --- | --- | --- |
| L1 naive | 1.7 | 1× |
| L3 register accumulation | 6.0 | 4× |
| L6 cache blocking and packing | 13.6 | 8× |
| L7 NEON | 33.9 | 20× |
| L10 wide kernel with prefetching | 73.1 | 43× |
| L8 NEON with OpenMP | 182.4 | 107× |
| Apple Accelerate, for reference | 999.0 | 588× |

Accelerate uses Apple's AMX hardware, which these kernels do not. [docs/benchmarks.md](docs/benchmarks.md) has every kernel and size, the setup, the spread between runs, and what did not help.

## Quickstart

You need an Apple silicon Mac, the Xcode command-line tools, CMake 3.20+ and OpenMP:

```sh
brew install cmake libomp
git clone https://github.com/fluxions-labs/fastBLAS
cd fastBLAS
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test_gemm bench_gemm gpu_gemm
```

Check that every CPU kernel gives the right answer, then measure them:

```sh
ctest --test-dir build --output-on-failure
./build/cpu/bench_gemm
```

Run the GPU kernel, which is checked against a CPU reference:

```sh
./build/gpu_gemm
```

## Levels

| CPU level | Idea | Status |
| --- | --- | --- |
| L1–L3 | Naive loops, loop order, register accumulation | Done |
| L4–L6 | Micro-kernel, cache blocking, packing | Done |
| L7–L8 | NEON, OpenMP | Done |
| L9–L10 | Wider kernels, prefetching and pipelining | Done |
| L11–L12 | BLIS five-loop structure, autotuning | Done |
| L13 | Roofline analysis | Measurement exercise, no kernel |
| L14 | One level of Strassen | Done |

| GPU level | Idea | Status |
| --- | --- | --- |
| G1–G2 | Benchmark harness, naive kernel | Done |
| G3–G8 | Coalesced access, tiling, double buffering, tuning | Planned; the tiled shaders are stubs |

[cpu/JOURNEY.md](cpu/JOURNEY.md) and [gpu/JOURNEY_GPU.md](gpu/JOURNEY_GPU.md) explain each level and the problem it solves.

## Layout

```text
cpu/        CPU kernels, tests, benchmark and guide
gpu/        WGSL kernels and guide
benchmark/  GPU benchmark
docs/       Measured results
external/   Prebuilt wgpu-native library and headers
```

## Limitations

- It targets Apple silicon Macs only.
- It supports single precision and row-major matrices, with no transpose options.
- Kernels from L4 up are tested at one matrix size each.

## Contributing

Corrections, new measurements and GPU kernels are welcome. See the [contributing guide](https://github.com/fluxions-labs/.github/blob/main/CONTRIBUTING.md).

## License

[MIT](LICENSE). The bundled [wgpu-native](https://github.com/gfx-rs/wgpu-native) library and WebGPU headers keep their own licenses, in [external/wgpu-native](external/wgpu-native).

fastBLAS is a [Fluxions Labs](https://github.com/fluxions-labs) project.
