# High Performance Bfloat16 GEMM Microkernel

This project was for the Science of High Performance Computing final project.

This repository implements a GEMM algorithm for the bfloat16 datatype.

## Usage

Run ./test.x <# repetitions> <smallest matrix size> <largest matrix size> <increment>

Example: ./test.x 100 10 100000 50

- The smallest matrix size must be less than or equal to the largest matrix size.
- Increment must be a positive integer.

## Collaborators

- Rohan Yelandur
- Arnav Balaji
- Matthew Johnson