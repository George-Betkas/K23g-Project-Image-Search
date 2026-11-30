# K23g: Software Development for Algorithmic Problems (2026–27)

**Students:**
* Georgios Betkas (`sdi2000143`)
* Evangelos Karounos (`sdi2300066`)

This repository contains both programming assignments for **K23g**, implementing a complete two-stage image retrieval and geometric verification pipeline in C++ on the HPatches and MIRFlickr-25K datasets.

## Repository Structure

| Directory | Assignment | Focus | Documentation |
|---|---|---|---|
| [`Project-1/`](./Project-1) | 1st Programming Assignment | BoVW image representation & Approximate Nearest Neighbor retrieval (`Exact`, `LSH`, `Hypercube`, `IVFFlat`, `IVFPQ`) | [`Project-1/README.md`](./Project-1/README.md) |
| [`Project-2/`](./Project-2) | 2nd Programming Assignment | Geometric verification & reranking of retrieved candidates with SIFT matching, normalized DLT/SVD, and RANSAC | [`Project-2/README.md`](./Project-2/README.md) |

## Relationship & Code Reuse Between Project 1 and Project 2

`Project-2` directly extends `Project-1`. To ensure each assignment compiles and executes as a self-contained project with its own `Makefile`, dataset paths, and deliverables, the core retrieval codebase from `Project-1` is reused directly inside `Project-2`.

* **Reused from Project 1:**
  * All five retrieval algorithms and index structures (`Exact Search`, `LSH`, `Hypercube`, `IVFFlat`, `IVFPQ`) along with their best-performing BoVW and ANN configurations (`vocab=256`, `S=2000`).
  * Visual vocabulary training (k-means), BoVW histogram construction, HPatches/MIRFlickr-25K dataset handling (`split.txt`), and retrieval metrics (`Recall@5`, `Recall@10`, `mAP@10`).
* **Refactored & Extended in Project 2:**
  * Unified image/SIFT loading (`ImageVector`, `ReadHPatchesData`) and added compact binary SIFT caching (`data/sift/*.bin`) for fast, low-footprint reuse during verification.
  * Added custom implementations of SIFT descriptor matching (Lowe's ratio test), normalized DLT homography estimation via SVD, adaptive RANSAC with inlier refitting, candidate reranking, and ground-truth corner error evaluation.

## Pipeline Overview

1. **Stage 1 (`Project-1`):** Extract SIFT features, construct normalized BoVW vectors using a shared training vocabulary, and retrieve the top-$C$ candidate images for each query via Exact or ANN search.
2. **Stage 2 (`Project-2`):** Match raw 128-D SIFT descriptors between each query and its top-$C$ candidates, estimate homographies with normalized DLT/SVD inside RANSAC, rerank candidates by inlier count and median reprojection error, and evaluate both retrieval gains and homography accuracy.

## Environment & Dependencies

* **OS & Compiler:** Linux, `g++` (C++17), `make`
* **Libraries:** OpenCV (image I/O and SIFT extraction), Eigen (SVD and matrix operations)

For detailed compilation flags, CLI arguments, caching details, and experimental scripts, see [`Project-1/README.md`](./Project-1/README.md) and [`Project-2/README.md`](./Project-2/README.md).
