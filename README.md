# High Performance Bfloat16 GEMM Microkernel

A high-performance GEMM (General Matrix-to-Matrix Multiplication) microkernel for the Bfloat16 datatype. We implement hand-written AVX2 intrinsics, cache-aware blocking, loop unrolling, and parallelism.

We achieve a **110x** speedup over a naive baseline and a peak **229 GFLOPS** in multithreaded performance, while maintaining **100%** correctness.

<p align="center">
  <img src="report/roofline.png" width="700" alt="Roofline plot of the BF16 microkernel from 1 to 16 threads">
</p>

*Roofline model on an Intel Xeon W-1270 (8 cores, 3.4 GHz). Every measured point sits in the compute-bound region.*

📄 Read the full paper here: [CS_333P_Final_Project.pdf](report/CS_333P_Final_Project.pdf)


Developed at The University of Texas at Austin for the course Science of High Performance Computing.

## Dependencies

**BLIS**: To install BLIS, follow the instructions at https://github.com/flame/blis

**Hardware**: An x86 CPU with support for AVX2 FMA

## Compilation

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

- [Rohan Yelandur](https://www.linkedin.com/in/rohan-yelandur/)
- [Arnav Balaji](https://www.linkedin.com/in/arnavbalaji/)
- [Matthew Johnson](https://www.linkedin.com/in/mj315/)