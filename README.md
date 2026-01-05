# Neural Network Implementation in Rust

A high-performance neural network implementation in Rust, featuring FP16 (half-precision floating point) support and SIMD optimizations.

## Features

- FP16 (half-precision) support for reduced memory usage and improved performance
- SIMD-optimized matrix operations using CPU vector instructions
- Automatic CPU feature detection for optimal performance
- Benchmarking suite for comparing FP16 vs FP32 performance
- Memory-aligned data structures for efficient SIMD operations

## Requirements

- Rust nightly (required for SIMD features)
- CPU with SSE4.2/AVX2 support (for optimal performance)
- Cargo and standard Rust toolchain

## Installation

Add the following to your `Cargo.toml`:

```toml
[dependencies]
nn = { git = "https://github.com/yourusername/nn" }
```

## Usage

```rust
use nn::{NeuralNetwork, matmul_f16_simd};
use half::f16;

// Create a neural network with FP16 precision
let mut nn = NeuralNetwork::new(&[784, 128, 10]);

// Train the network
nn.train(training_data, labels, learning_rate, epochs);

// Make predictions
let predictions = nn.forward(&input_data);
```

## Performance Optimization

The library uses several optimization techniques:

1. FP16 (half-precision) arithmetic for reduced memory bandwidth
2. SIMD vectorization for parallel processing
3. Memory alignment for optimal cache usage
4. Link-time optimization (LTO)
5. Runtime CPU feature detection

## Benchmarking

Run the benchmarks to compare FP16 vs FP32 performance:

```bash
cargo bench
```

This will generate HTML reports in `target/criterion/report/`.

## CPU Feature Support

The library automatically detects and utilizes the following CPU features:
- SSE/SSE2/SSE3/SSSE3/SSE4.1/SSE4.2
- AVX/AVX2
- FMA

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details. 