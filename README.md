**Idioma:** **Español** · [English](README.en.md)

# Multiplicación de matrices: de secuencial a distribuida

Estudio de rendimiento de la multiplicación de matrices densas en cuatro etapas: secuencial, optimizada/dispersa, paralela (OpenMP + SIMD) y distribuida (PySpark).

**Alejandro Delgado Valera** · *Big Data* · ULPGC

## Resultado principal

En un clúster Spark ejecutado en una sola máquina, distribuir **no compensa** frente a NumPy/BLAS en un único proceso: con n = 2000, la mayor parte del tiempo es sobrecarga del framework.

![Comparación entre implementaciones](reports/figures/fig6_compare.png)

## Contenido

- `src/`: kernels en C y versión PySpark
- `scripts/`: generación de datos, clúster y benchmarks
- `data/results/`: medidas obtenidas
- [Informe completo](reports/Assignment04_DelgadoValera_Report.pdf)
- [Cómo reproducir el experimento](docs/reproduce.md) (en inglés)

Las entregas anteriores están en las etiquetas `assignment-1`, `assignment-2` y `assignment-3`.

<p align="center">
  <img width="50%" alt="ULPGC" src="https://github.com/user-attachments/assets/b4c47d04-6ee6-4bc7-af93-7d05c473e2d6" />
</p>
