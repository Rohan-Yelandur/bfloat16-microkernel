# High Performance Bfloat16 GEMM Microkernel

This project was for the Science of High Performance Computing final project. It implements a GEMM microkernel for the bfloat16 datatype.

## Usage

Run ./test.x (test number) (# repetitions) (smallest matrix size) (largest matrix size) (increment)

Example: ```./test.x 3 2 100 500 50``` 
Tests bf16 microkernel vs Blis fp32 for sizes 100 to 500 incrementing by 50, repeating each test 2 times.

#### Tests to choose between

1: bf16 microkernel vs bf16 naive

2: bf16 microkernel vs Goto fp32

3: bf16 microkernel vs Blis fp32

4: Goto fp32 vs Blis fp32

## Collaborators

- Rohan Yelandur
- Arnav Balaji
- Matthew Johnson