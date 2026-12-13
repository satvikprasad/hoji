# hoji
A PagedAttention-based inference engine designed for M-series chips with kernels in Metal.

## Status

Work in progress. The engine currently includes the command-line interface, the model configuration loader, a `.npy` reader, a tensor allocator, and register-tiled matrix multiplication kernels for the CPU (NEON) and the GPU (Metal). Text generation is not implemented yet.

## Build

Building requires an Apple silicon Mac, CMake 3.23 or later, a C++23 compiler, and the Metal toolchain, which is installed separately from Xcode with `xcodebuild -downloadComponent MetalToolchain`.

```sh
cmake -B build
cmake --build build
./build/hoji --help
```

The `hoji_bench` target runs the Metal matrix multiplication kernel on a small test case.

```sh
cmake --build build --target hoji_bench
./build/hoji_bench
```

## Matrix multiplication performance

Register tiling computes a `T_M × T_N` block of outputs per pass, so each loaded operand is reused across several multiply-adds. The figure below shows the throughput of the NEON kernel on an Apple M4 for the matrix shapes of Qwen2-0.5B, against a peak of 63 GFLOP/s.

![Throughput of the NEON matmul kernel by matrix shape and register tile](docs/matmul_register_tiling.png)

The derivation and the full measurements, including the scalar and Metal kernels, are in the [write-up on optimizing this kernel](https://satvikprasad.com/brain/inference/matmul_e2e).
