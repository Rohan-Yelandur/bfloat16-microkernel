# High Performance Bfloat16 GEMM Microkernel

This project implements a high-performance GEMM (General Matrix-Matrix Multiplication) microkernel for the Bfloat16 datatype using AVX2 and intrinsics. It was developed as a final project for CS 333P (Science of High Performance Computing).

## Dependencies

**BLIS**: To install BLIS, follow the instructions at https://github.com/flame/blis

**Hardware**: An x86 CPU with support for AVX2 FMA

## Compilation

Make sure to fetch the BLIS sandbox submodule:
```bash
git submodule update --init --recursive
```

To compile the project run:

```bash
make
```

This will produce the `test.x` executable. To clean the build:

```bash
make clean
```

## Usage

Run the tester using the following format:
`./test.x (test_num) (nrepeats) (first) (last) (inc)`

- `test_num`: The specific test to run (1-4).
- `nrepeats`: Number of times to repeat each size for timing.
- `first`: Smallest matrix size.
- `last`: Largest matrix size.
- `inc`: Increment between sizes.

**Example**:
```bash
./test.x 3 2 100 500 50
```
This tests the optimized bf16 microkernel vs. BLIS fp32 for sizes 100 to 500, incrementing by 50, repeating each test twice.

#### Test Cases
1. **bf16 microkernel vs. bf16 naive**: Verifies correctness and shows optimization speedup.
2. **bf16 microkernel vs. Goto fp32**: Compares our bf16 implementation with a standard Goto's algorithm fp32 implementation.
3. **bf16 microkernel vs. BLIS fp32**: Compares our implementation with the BLIS library.
4. **Goto fp32 vs. BLIS fp32**: Compares the two fp32 implementations.


# Blis Sandbox
We have provided a sandbox of our bf16 implementation to be used in the blis repository. The code is in the src/blis-bf16 directory. To run this do the following:

1. Clone the flame/blis repo https://github.com/flame/blis
2. Move the "src/blis-bf16" directory to the blis "sandbox" directory
3. Rename it to just "blis" so the path should be "path_to_blis/sandbox/blis"
4. Follow the instructions in the directory's readme to run

## Collaborators

- Rohan Yelandur
- Arnav Balaji
- Matthew Johnson