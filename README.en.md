**Language:** [Español](README.md) · **English**

# Matrix multiplication: from sequential to distributed

A performance study of dense matrix multiplication in four stages: sequential, optimised/sparse, parallel (OpenMP + SIMD) and distributed (PySpark).

**Alejandro Delgado Valera** · *Big Data* · ULPGC

## Main finding

On a Spark cluster running on a single machine, distributing **does not pay off** against single-process NumPy/BLAS: at n = 2000, most of the time is framework overhead.

![Comparison between implementations](reports/figures/fig6_compare.png)

## Contents

- `src/`: C kernels and the PySpark version
- `scripts/`: input generation, cluster and benchmarks
- `data/results/`: measurements
- [Full report](reports/Assignment04_DelgadoValera_Report.pdf)
- [How to reproduce](docs/reproduce.md)

Earlier deliveries are kept under the tags `assignment-1`, `assignment-2` and `assignment-3`.

<p align="center">
  <img width="50%" alt="ULPGC" src="https://github.com/user-attachments/assets/b4c47d04-6ee6-4bc7-af93-7d05c473e2d6" />
</p>
