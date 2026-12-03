# Matt: strictly greedy O(N²) algorithms for QUBO ground states

Two greedy algorithms for the QUBO ensemble of Fig. 6 in [1]. In both, every spin is fixed once along its local field, and afterwards only flips that lower the energy are made. They differ in the order in which spins are fixed. The writeup explains both step by step and compares them with the Fig. 6 table.

## Results on the Fig. 6 ensemble of [1]

The comparisons use instances generated exactly as in the program behind Fig. 6 of [1]: values from −99 to +99 and a 10%-filled diagonal. The errors are averaged over the 11 table sizes, N = 31 to 4095.

| Method | Error vs the Fig. 6 table |
|---|---|
| Greedy alignment of [1] (largest field first) | +0.59% |
| Confidence greedy | +0.40% |
| Look-ahead greedy | +0.18% |

Positive means a higher energy than the table, which is the reference. None of the greedy algorithms goes below it beyond the error bars. At N = 31 both greedy algorithms agree with the table within error, and the gap grows to +0.8% (confidence) and +0.5% (look-ahead) at N ≥ 1023.

## Files

| Path | What it is |
|---|---|
| `writeup/2026-11-18_greedy_qubo.pdf` | The writeup: setup, both algorithms step by step, error table and figures (LaTeX source and figures alongside) |
| `c/confidence_greedy.c` | Confidence greedy, **plain C** (CPU) |
| `c/lookahead_greedy.c` | Look-ahead greedy, **plain C** (CPU) |
| `cuda/confidence_greedy.cu` | Confidence greedy, **CUDA C** (NVIDIA GPU) |
| `cuda/lookahead_greedy.cu` | Look-ahead greedy, **CUDA C** (NVIDIA GPU) |

The C and CUDA versions of each algorithm run the same operations in the same order. Built with the flags below, they give identical solutions. This was checked on an RTX 4090 (CUDA 12.9) against gcc 13.3, on every instance of `-gen` runs at N = 31, 127, 511, 1023 and 4095: none of the per-instance energies differ. On the GPU, one thread block solves one instance, and `-gen` runs many instances at once.

Time per instance on that run, in ms (the GPU time includes the transfers to and from the GPU):

| N | 127 | 511 | 1023 | 4095 |
|---|---|---|---|---|
| Confidence greedy, CPU (one core) | 0.057 | 0.97 | 4.0 | 68 |
| Confidence greedy, GPU | 0.015 | 0.19 | 0.89 | 27 |
| Look-ahead greedy, CPU (one core) | 0.074 | 1.2 | 4.8 | 81 |
| Look-ahead greedy, GPU | 0.018 | 0.25 | 0.96 | 36 |

For a single small instance the GPU is slower, because starting CUDA takes about 0.1 s.

## Build and run

```
# plain C (CPU)
cc -O3 -ffp-contract=off -o confidence_greedy c/confidence_greedy.c -lm
cc -O3 -ffp-contract=off -o lookahead_greedy  c/lookahead_greedy.c  -lm

# CUDA C (NVIDIA GPU)
nvcc -O3 -fmad=false -o confidence_greedy_gpu cuda/confidence_greedy.cu
nvcc -O3 -fmad=false -o lookahead_greedy_gpu  cuda/lookahead_greedy.cu
```

Each program has two modes:

```
./lookahead_greedy instance.txt       # first line N, then "i j q_ij" per nonzero entry (1-based, i <= j; i == j is the diagonal)
./lookahead_greedy -gen 1023 100 1    # 100 random instances of the ensemble of [1] at N = 1023: mean ± SE and the table value
```

The energy is E = −Σ_{i,j} q_ij x_i x_j, summed over both orders of each off-diagonal pair and with each diagonal term once. Results are reported as E/N^{3/2}.

## References

[1] S. Boettcher, "Analysis of the relation between quadratic unconstrained binary optimization and the spin-glass ground-state problem," Phys. Rev. Research **1**, 033142 (2019), [doi:10.1103/PhysRevResearch.1.033142](https://doi.org/10.1103/PhysRevResearch.1.033142).
