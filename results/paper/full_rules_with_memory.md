# Full test sets: direction rules vs baselines (same documents in each column)


## cnn_dailymail: 11490 documents
Best baseline: PacSum (unnormalized). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| PacSum (unnormalized) | 38.67 | 16.91 | 35.20 | - | - |
| Lead | 38.65 | 17.00 | 35.26 | +0.10 [-0.06, +0.27] | -0.02 [-0.17, +0.12] |
| dir_pacsum_news | 38.54 | 16.85 | 35.14 | - | - |
| PacSum (normalized) | 38.54 | 16.85 | 35.14 | +0.00 [+0.00, +0.00] | -0.13 [-0.24, -0.01] (worse) |
| dir_pacsum__pagerank | 38.43 | 16.79 | 35.03 | -0.11 [-0.26, +0.03] | -0.24 [-0.37, -0.11] (worse) |
| dir_half_penalty | 38.24 | 16.70 | 34.86 | -0.31 [-0.38, -0.23] (worse) | -0.43 [-0.56, -0.31] (worse) |
| dir_end_credit_8 | 37.71 | 16.09 | 34.34 | -0.83 [-0.92, -0.74] (worse) | -0.96 [-1.09, -0.83] (worse) |
| dir_end_credit_4 | 37.66 | 16.02 | 34.28 | -0.89 [-0.99, -0.78] (worse) | -1.01 [-1.15, -0.88] (worse) |
| dir_pacsum__pagetrust | 37.51 | 15.80 | 34.06 | -1.03 [-1.19, -0.88] (worse) | -1.16 [-1.31, -1.01] (worse) |
| LexPageRank (per-article idf) | 37.39 | 16.17 | 34.07 | -1.15 [-1.32, -0.98] (worse) | -1.28 [-1.44, -1.11] (worse) |
| dir_asym_boundary_penalty__degree | 37.29 | 15.72 | 33.92 | -1.25 [-1.37, -1.14] (worse) | -1.38 [-1.52, -1.24] (worse) |
| dir_boundary_penalty__degree | 36.74 | 15.20 | 33.36 | -1.80 [-1.93, -1.67] (worse) | -1.93 [-2.07, -1.78] (worse) |
| dir_asym_boundary_penalty__pagerank | 36.64 | 15.08 | 33.29 | -1.91 [-2.07, -1.75] (worse) | -2.03 [-2.19, -1.88] (worse) |
| dir_boundary_penalty__pagerank | 35.36 | 13.96 | 32.04 | -3.18 [-3.35, -3.02] (worse) | -3.31 [-3.48, -3.15] (worse) |
| dir_pacsum__pagetrust_g1_m0.5 | 34.76 | 13.59 | 31.35 | -3.78 [-3.97, -3.60] (worse) | -3.91 [-4.09, -3.73] (worse) |
| dir_asym_boundary_penalty__pagetrust | 34.35 | 13.02 | 31.04 | -4.20 [-4.38, -4.02] (worse) | -4.32 [-4.50, -4.15] (worse) |
| TextRank (normalized) | 34.27 | 13.79 | 31.00 | -4.27 [-4.45, -4.09] (worse) | -4.40 [-4.58, -4.21] (worse) |
| LexPageRank (corpus idf) | 33.58 | 12.82 | 30.48 | -4.97 [-5.17, -4.76] (worse) | -5.09 [-5.30, -4.89] (worse) |
| DegreeCentrality (normalized) | 33.56 | 13.49 | 30.37 | -4.99 [-5.17, -4.80] (worse) | -5.11 [-5.31, -4.91] (worse) |
| TextRank (unnormalized) | 33.14 | 13.09 | 29.89 | -5.40 [-5.58, -5.22] (worse) | -5.53 [-5.70, -5.35] (worse) |
| dir_boundary_penalty__pagetrust | 33.13 | 11.99 | 29.87 | -5.42 [-5.61, -5.23] (worse) | -5.54 [-5.73, -5.36] (worse) |
| DegreeCentrality (unnormalized) | 32.96 | 13.07 | 29.73 | -5.59 [-5.77, -5.41] (worse) | -5.71 [-5.89, -5.54] (worse) |
| dir_penalty_only | 32.79 | 12.43 | 29.53 | -5.75 [-5.96, -5.55] (worse) | -5.88 [-6.08, -5.68] (worse) |
| TextRank (Mihalcea 2004) | 31.97 | 11.79 | 28.65 | -6.58 [-6.76, -6.39] (worse) | -6.70 [-6.88, -6.52] (worse) |
| dir_pacsum__pagetrust_g1_m1 | 31.49 | 11.08 | 28.29 | -7.05 [-7.25, -6.85] (worse) | -7.18 [-7.37, -6.98] (worse) |

## pubmed: 6658 documents
Best baseline: LexPageRank (corpus idf). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| dir_asym_boundary_penalty__degree | 40.84 | 16.08 | 36.54 | +1.32 [+1.18, +1.47] ** | +0.60 [+0.39, +0.80] ** |
| dir_end_credit_4 | 40.80 | 16.26 | 36.54 | +1.29 [+1.17, +1.41] ** | +0.57 [+0.36, +0.77] ** |
| dir_boundary_penalty__degree | 40.77 | 15.82 | 36.45 | +1.26 [+1.10, +1.42] ** | +0.54 [+0.34, +0.73] ** |
| dir_end_credit_8 | 40.57 | 16.14 | 36.34 | +1.05 [+0.95, +1.16] ** | +0.33 [+0.11, +0.54] ** |
| LexPageRank (corpus idf) | 40.24 | 14.87 | 35.56 | - | - |
| dir_boundary_penalty__pagerank | 39.75 | 15.17 | 35.68 | +0.24 [+0.04, +0.44] ** | -0.49 [-0.70, -0.27] (worse) |
| dir_half_penalty | 39.64 | 15.27 | 35.37 | +0.13 [+0.05, +0.21] ** | -0.60 [-0.81, -0.39] (worse) |
| PacSum (normalized) | 39.63 | 15.26 | 35.36 | +0.12 [+0.03, +0.20] ** | -0.61 [-0.82, -0.40] (worse) |
| LexPageRank (per-article idf) | 39.59 | 14.18 | 34.52 | +0.07 [-0.14, +0.29] | -0.65 [-0.81, -0.49] (worse) |
| dir_pacsum_news | 39.51 | 15.10 | 35.30 | - | - |
| dir_asym_boundary_penalty__pagerank | 39.37 | 15.12 | 35.38 | -0.14 [-0.33, +0.05] | -0.86 [-1.09, -0.64] (worse) |
| dir_boundary_penalty__pagetrust | 39.26 | 14.77 | 35.29 | -0.26 [-0.46, -0.06] (worse) | -0.98 [-1.20, -0.77] (worse) |
| dir_asym_boundary_penalty__pagetrust | 38.86 | 14.67 | 34.94 | -0.66 [-0.85, -0.46] (worse) | -1.38 [-1.61, -1.16] (worse) |
| TextRank (normalized) | 38.48 | 14.03 | 33.54 | -1.04 [-1.25, -0.82] (worse) | -1.76 [-1.95, -1.57] (worse) |
| DegreeCentrality (normalized) | 37.91 | 13.77 | 33.10 | -1.60 [-1.82, -1.39] (worse) | -2.33 [-2.53, -2.13] (worse) |
| TextRank (Mihalcea 2004) | 37.64 | 12.41 | 32.12 | -1.87 [-2.09, -1.65] (worse) | -2.59 [-2.77, -2.42] (worse) |
| dir_pacsum__pagerank | 37.03 | 13.30 | 33.22 | -2.48 [-2.66, -2.30] (worse) | -3.21 [-3.46, -2.96] (worse) |
| dir_pacsum__pagetrust | 36.76 | 13.01 | 32.96 | -2.76 [-2.93, -2.58] (worse) | -3.48 [-3.73, -3.23] (worse) |
| PacSum (unnormalized) | 36.40 | 12.84 | 32.10 | -3.11 [-3.27, -2.96] (worse) | -3.84 [-4.09, -3.59] (worse) |
| dir_pacsum__pagetrust_g1_m0.5 | 36.14 | 12.48 | 32.40 | -3.37 [-3.55, -3.19] (worse) | -4.10 [-4.34, -3.85] (worse) |
| Lead | 35.22 | 12.06 | 31.77 | -4.29 [-4.50, -4.08] (worse) | -5.02 [-5.30, -4.74] (worse) |
| TextRank (unnormalized) | 34.20 | 10.51 | 29.06 | -5.31 [-5.54, -5.08] (worse) | -6.04 [-6.26, -5.81] (worse) |
| dir_penalty_only | 34.00 | 10.64 | 30.64 | -5.51 [-5.72, -5.31] (worse) | -6.24 [-6.49, -5.99] (worse) |
| DegreeCentrality (unnormalized) | 33.86 | 10.39 | 28.79 | -5.65 [-5.89, -5.42] (worse) | -6.38 [-6.61, -6.15] (worse) |
| dir_pacsum__pagetrust_g1_m1 | 33.05 | 9.64 | 29.68 | -6.46 [-6.68, -6.25] (worse) | -7.19 [-7.42, -6.96] (worse) |

## arxiv: 6440 documents
Best baseline: LexPageRank (corpus idf). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| LexPageRank (corpus idf) | 37.93 | 12.21 | 32.85 | - | - |
| LexPageRank (per-article idf) | 37.65 | 11.89 | 32.34 | +0.42 [+0.22, +0.62] ** | -0.28 [-0.43, -0.13] (worse) |
| dir_pacsum_news | 37.23 | 11.73 | 32.49 | - | - |
| PacSum (normalized) | 37.23 | 11.73 | 32.49 | +0.00 [+0.00, +0.00] | -0.70 [-0.89, -0.50] (worse) |
| dir_half_penalty | 36.85 | 11.62 | 32.10 | -0.37 [-0.45, -0.30] (worse) | -1.07 [-1.27, -0.87] (worse) |
| dir_end_credit_8 | 36.42 | 11.47 | 31.79 | -0.81 [-0.94, -0.68] (worse) | -1.51 [-1.73, -1.28] (worse) |
| dir_asym_boundary_penalty__degree | 36.42 | 11.61 | 31.82 | -0.81 [-0.97, -0.65] (worse) | -1.51 [-1.74, -1.28] (worse) |
| dir_end_credit_4 | 36.40 | 11.51 | 31.79 | -0.83 [-0.97, -0.69] (worse) | -1.53 [-1.76, -1.30] (worse) |
| dir_boundary_penalty__degree | 36.33 | 11.60 | 31.78 | -0.89 [-1.08, -0.71] (worse) | -1.59 [-1.83, -1.36] (worse) |
| dir_pacsum__pagerank | 35.39 | 10.01 | 31.09 | -1.83 [-2.02, -1.65] (worse) | -2.53 [-2.73, -2.34] (worse) |
| TextRank (Mihalcea 2004) | 35.36 | 9.73 | 29.61 | -1.87 [-2.06, -1.67] (worse) | -2.57 [-2.73, -2.40] (worse) |
| dir_pacsum__pagetrust | 35.16 | 9.88 | 30.89 | -2.07 [-2.25, -1.88] (worse) | -2.77 [-2.96, -2.57] (worse) |
| dir_asym_boundary_penalty__pagerank | 34.44 | 9.68 | 30.24 | -2.79 [-3.00, -2.58] (worse) | -3.48 [-3.70, -3.27] (worse) |
| TextRank (normalized) | 34.39 | 10.04 | 29.56 | -2.84 [-3.04, -2.64] (worse) | -3.54 [-3.73, -3.35] (worse) |
| dir_pacsum__pagetrust_g1_m0.5 | 34.36 | 9.41 | 30.19 | -2.87 [-3.06, -2.68] (worse) | -3.57 [-3.77, -3.36] (worse) |
| PacSum (unnormalized) | 34.31 | 9.41 | 30.05 | -2.92 [-3.10, -2.73] (worse) | -3.61 [-3.83, -3.40] (worse) |
| dir_boundary_penalty__pagerank | 34.30 | 9.68 | 30.12 | -2.93 [-3.15, -2.71] (worse) | -3.63 [-3.85, -3.41] (worse) |
| Lead | 33.73 | 8.91 | 29.82 | -3.49 [-3.69, -3.29] (worse) | -4.19 [-4.40, -3.99] (worse) |
| dir_asym_boundary_penalty__pagetrust | 33.55 | 9.24 | 29.47 | -3.68 [-3.90, -3.45] (worse) | -4.37 [-4.60, -4.15] (worse) |
| DegreeCentrality (normalized) | 33.37 | 9.68 | 28.77 | -3.85 [-4.06, -3.65] (worse) | -4.55 [-4.78, -4.33] (worse) |
| dir_boundary_penalty__pagetrust | 33.25 | 9.15 | 29.22 | -3.97 [-4.20, -3.74] (worse) | -4.67 [-4.91, -4.44] (worse) |
| TextRank (unnormalized) | 29.47 | 7.44 | 24.66 | -7.76 [-8.04, -7.48] (worse) | -8.46 [-8.74, -8.18] (worse) |
| DegreeCentrality (unnormalized) | 29.10 | 7.33 | 24.38 | -8.13 [-8.41, -7.84] (worse) | -8.82 [-9.11, -8.54] (worse) |
| dir_pacsum__pagetrust_g1_m1 | 27.60 | 5.94 | 24.64 | -9.63 [-9.87, -9.39] (worse) | -10.33 [-10.57, -10.08] (worse) |
| dir_penalty_only | 27.22 | 6.22 | 24.19 | -10.00 [-10.27, -9.73] (worse) | -10.70 [-10.98, -10.43] (worse) |

## billsum: 3269 documents
Best baseline: LexPageRank (corpus idf). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| LexPageRank (corpus idf) | 40.57 | 18.44 | 31.23 | - | - |
| dir_pacsum__pagerank | 40.43 | 18.92 | 31.88 | +0.40 [+0.21, +0.58] ** | -0.14 [-0.46, +0.18] |
| dir_pacsum__pagetrust | 40.24 | 18.68 | 31.86 | +0.21 [+0.03, +0.39] ** | -0.33 [-0.65, -0.00] (worse) |
| LexPageRank (per-article idf) | 40.19 | 17.90 | 30.52 | +0.16 [-0.15, +0.47] | -0.38 [-0.64, -0.11] (worse) |
| PacSum (normalized) | 40.16 | 18.40 | 31.29 | +0.13 [-0.05, +0.30] | -0.41 [-0.69, -0.13] (worse) |
| dir_half_penalty | 40.13 | 18.31 | 31.43 | +0.10 [-0.01, +0.22] | -0.43 [-0.72, -0.15] (worse) |
| dir_pacsum_news | 40.03 | 18.12 | 31.49 | - | - |
| TextRank (normalized) | 39.88 | 18.21 | 30.35 | -0.15 [-0.46, +0.17] | -0.68 [-0.95, -0.41] (worse) |
| dir_end_credit_8 | 39.79 | 17.75 | 31.24 | -0.24 [-0.39, -0.08] (worse) | -0.77 [-1.06, -0.48] (worse) |
| dir_pacsum__pagetrust_g1_m0.5 | 39.71 | 18.13 | 31.65 | -0.32 [-0.52, -0.12] (worse) | -0.86 [-1.19, -0.53] (worse) |
| dir_end_credit_4 | 39.66 | 17.64 | 31.09 | -0.37 [-0.57, -0.17] (worse) | -0.91 [-1.20, -0.61] (worse) |
| PacSum (unnormalized) | 39.35 | 17.30 | 29.80 | -0.68 [-0.97, -0.40] (worse) | -1.22 [-1.53, -0.91] (worse) |
| dir_asym_boundary_penalty__degree | 39.33 | 17.27 | 30.77 | -0.70 [-0.94, -0.45] (worse) | -1.23 [-1.53, -0.93] (worse) |
| TextRank (Mihalcea 2004) | 39.28 | 17.00 | 29.27 | -0.75 [-1.07, -0.43] (worse) | -1.28 [-1.57, -1.00] (worse) |
| dir_asym_boundary_penalty__pagerank | 39.22 | 17.45 | 30.74 | -0.81 [-1.07, -0.54] (worse) | -1.34 [-1.66, -1.02] (worse) |
| DegreeCentrality (normalized) | 39.00 | 17.67 | 29.62 | -1.03 [-1.35, -0.71] (worse) | -1.57 [-1.85, -1.28] (worse) |
| Lead | 38.94 | 17.86 | 31.14 | -1.09 [-1.31, -0.87] (worse) | -1.63 [-1.98, -1.27] (worse) |
| dir_boundary_penalty__degree | 38.89 | 16.77 | 30.35 | -1.14 [-1.43, -0.86] (worse) | -1.68 [-1.98, -1.38] (worse) |
| dir_asym_boundary_penalty__pagetrust | 38.88 | 17.12 | 30.76 | -1.15 [-1.42, -0.88] (worse) | -1.69 [-2.01, -1.36] (worse) |
| TextRank (unnormalized) | 38.63 | 16.39 | 28.66 | -1.40 [-1.74, -1.06] (worse) | -1.94 [-2.26, -1.62] (worse) |
| DegreeCentrality (unnormalized) | 38.48 | 16.26 | 28.53 | -1.55 [-1.89, -1.21] (worse) | -2.09 [-2.41, -1.76] (worse) |
| dir_boundary_penalty__pagerank | 38.29 | 16.49 | 30.02 | -1.74 [-2.05, -1.43] (worse) | -2.28 [-2.59, -1.96] (worse) |
| dir_boundary_penalty__pagetrust | 38.10 | 16.32 | 30.08 | -1.93 [-2.24, -1.62] (worse) | -2.46 [-2.79, -2.14] (worse) |
| dir_penalty_only | 37.77 | 16.02 | 30.53 | -2.26 [-2.49, -2.03] (worse) | -2.80 [-3.14, -2.45] (worse) |
| dir_pacsum__pagetrust_g1_m1 | 36.08 | 14.37 | 29.19 | -3.95 [-4.24, -3.65] (worse) | -4.48 [-4.81, -4.15] (worse) |

## wikihow: 213293 documents
Best baseline: LexPageRank (corpus idf). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| LexPageRank (corpus idf) | 24.91 | 6.13 | 22.95 | - | - |
| LexPageRank (per-article idf) | 24.66 | 5.94 | 22.63 | +0.59 [+0.56, +0.61] ** | -0.25 [-0.27, -0.22] (worse) |
| TextRank (normalized) | 24.63 | 6.04 | 22.71 | +0.55 [+0.53, +0.58] ** | -0.28 [-0.30, -0.25] (worse) |
| DegreeCentrality (normalized) | 24.39 | 5.98 | 22.52 | +0.31 [+0.29, +0.34] ** | -0.52 [-0.54, -0.49] (worse) |
| PacSum (normalized) | 24.37 | 5.85 | 22.53 | +0.30 [+0.28, +0.31] ** | -0.54 [-0.56, -0.51] (worse) |
| dir_half_penalty | 24.24 | 5.74 | 22.42 | +0.16 [+0.15, +0.18] ** | -0.67 [-0.69, -0.64] (worse) |
| TextRank (Mihalcea 2004) | 24.23 | 5.67 | 21.97 | +0.16 [+0.13, +0.18] ** | -0.68 [-0.70, -0.65] (worse) |
| dir_pacsum_news | 24.07 | 5.62 | 22.28 | - | - |
| dir_end_credit_8 | 24.03 | 5.54 | 22.22 | -0.04 [-0.06, -0.03] (worse) | -0.88 [-0.90, -0.85] (worse) |
| dir_end_credit_4 | 24.00 | 5.52 | 22.19 | -0.07 [-0.09, -0.05] (worse) | -0.90 [-0.93, -0.88] (worse) |
| dir_asym_boundary_penalty__degree | 23.99 | 5.50 | 22.18 | -0.08 [-0.10, -0.06] (worse) | -0.92 [-0.94, -0.89] (worse) |
| dir_boundary_penalty__degree | 23.98 | 5.48 | 22.16 | -0.09 [-0.11, -0.07] (worse) | -0.93 [-0.95, -0.90] (worse) |
| TextRank (unnormalized) | 23.69 | 5.51 | 21.59 | -0.38 [-0.41, -0.35] (worse) | -1.21 [-1.24, -1.19] (worse) |
| dir_boundary_penalty__pagerank | 23.63 | 5.36 | 21.82 | -0.45 [-0.47, -0.42] (worse) | -1.28 [-1.31, -1.25] (worse) |
| dir_asym_boundary_penalty__pagerank | 23.62 | 5.38 | 21.82 | -0.45 [-0.47, -0.43] (worse) | -1.29 [-1.31, -1.26] (worse) |
| dir_pacsum__pagerank | 23.60 | 5.48 | 21.85 | -0.47 [-0.49, -0.45] (worse) | -1.30 [-1.33, -1.28] (worse) |
| DegreeCentrality (unnormalized) | 23.56 | 5.48 | 21.48 | -0.51 [-0.54, -0.48] (worse) | -1.34 [-1.37, -1.32] (worse) |
| PacSum (unnormalized) | 23.53 | 5.34 | 21.67 | -0.55 [-0.56, -0.53] (worse) | -1.38 [-1.41, -1.35] (worse) |
| dir_pacsum__pagetrust | 23.47 | 5.31 | 21.74 | -0.60 [-0.62, -0.58] (worse) | -1.44 [-1.46, -1.41] (worse) |
| dir_asym_boundary_penalty__pagetrust | 23.30 | 5.10 | 21.54 | -0.78 [-0.80, -0.75] (worse) | -1.61 [-1.64, -1.58] (worse) |
| dir_boundary_penalty__pagetrust | 23.26 | 5.07 | 21.51 | -0.81 [-0.84, -0.79] (worse) | -1.65 [-1.67, -1.62] (worse) |
| dir_pacsum__pagetrust_g1_m0.5 | 23.14 | 5.09 | 21.45 | -0.93 [-0.95, -0.91] (worse) | -1.76 [-1.79, -1.73] (worse) |
| Lead | 22.57 | 4.99 | 20.94 | -1.50 [-1.52, -1.48] (worse) | -2.33 [-2.36, -2.31] (worse) |
| dir_pacsum__pagetrust_g1_m1 | 22.56 | 4.73 | 20.91 | -1.52 [-1.54, -1.49] (worse) | -2.35 [-2.38, -2.32] (worse) |
| dir_penalty_only | 22.31 | 4.74 | 20.71 | -1.76 [-1.79, -1.74] (worse) | -2.60 [-2.63, -2.57] (worse) |

## tldr17: 1923665 documents
Best baseline: TextRank (Mihalcea 2004). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| TextRank (Mihalcea 2004) | 14.50 | 2.22 | 10.77 | - | - |
| TextRank (unnormalized) | 13.64 | 2.24 | 10.44 | +1.08 [+1.07, +1.10] ** | -0.86 [-0.87, -0.85] (worse) |
| DegreeCentrality (unnormalized) | 13.62 | 2.24 | 10.43 | +1.06 [+1.05, +1.07] ** | -0.88 [-0.89, -0.87] (worse) |
| LexPageRank (per-article idf) | 13.32 | 2.32 | 10.45 | +0.76 [+0.75, +0.78] ** | -1.18 [-1.19, -1.16] (worse) |
| TextRank (normalized) | 13.26 | 2.29 | 10.42 | +0.70 [+0.68, +0.71] ** | -1.24 [-1.26, -1.23] (worse) |
| PacSum (unnormalized) | 13.24 | 2.19 | 10.31 | +0.68 [+0.67, +0.69] ** | -1.26 [-1.27, -1.25] (worse) |
| LexPageRank (corpus idf) | 13.14 | 2.33 | 10.39 | +0.58 [+0.56, +0.59] ** | -1.36 [-1.38, -1.35] (worse) |
| dir_boundary_penalty__pagerank | 13.05 | 2.29 | 10.33 | +0.49 [+0.47, +0.50] ** | -1.45 [-1.47, -1.44] (worse) |
| DegreeCentrality (normalized) | 13.05 | 2.28 | 10.31 | +0.48 [+0.47, +0.50] ** | -1.45 [-1.47, -1.44] (worse) |
| dir_asym_boundary_penalty__pagerank | 13.03 | 2.29 | 10.33 | +0.46 [+0.45, +0.48] ** | -1.47 [-1.49, -1.46] (worse) |
| dir_boundary_penalty__pagetrust | 13.01 | 2.28 | 10.31 | +0.45 [+0.44, +0.46] ** | -1.49 [-1.50, -1.47] (worse) |
| dir_asym_boundary_penalty__pagetrust | 12.99 | 2.28 | 10.31 | +0.42 [+0.41, +0.44] ** | -1.51 [-1.53, -1.50] (worse) |
| dir_pacsum__pagerank | 12.92 | 2.33 | 10.37 | +0.36 [+0.35, +0.37] ** | -1.58 [-1.59, -1.56] (worse) |
| dir_pacsum__pagetrust_g1_m0.5 | 12.87 | 2.32 | 10.34 | +0.31 [+0.30, +0.32] ** | -1.63 [-1.64, -1.61] (worse) |
| dir_pacsum__pagetrust | 12.87 | 2.32 | 10.34 | +0.31 [+0.30, +0.32] ** | -1.63 [-1.65, -1.62] (worse) |
| dir_boundary_penalty__degree | 12.71 | 2.28 | 10.14 | +0.14 [+0.13, +0.16] ** | -1.80 [-1.81, -1.78] (worse) |
| dir_asym_boundary_penalty__degree | 12.69 | 2.27 | 10.14 | +0.13 [+0.11, +0.14] ** | -1.81 [-1.83, -1.80] (worse) |
| dir_half_penalty | 12.68 | 2.29 | 10.20 | +0.12 [+0.11, +0.13] ** | -1.82 [-1.83, -1.80] (worse) |
| PacSum (normalized) | 12.67 | 2.23 | 10.13 | +0.11 [+0.10, +0.12] ** | -1.83 [-1.84, -1.82] (worse) |
| dir_end_credit_4 | 12.67 | 2.27 | 10.13 | +0.10 [+0.09, +0.11] ** | -1.83 [-1.85, -1.82] (worse) |
| dir_end_credit_8 | 12.65 | 2.26 | 10.12 | +0.08 [+0.07, +0.09] ** | -1.85 [-1.87, -1.84] (worse) |
| dir_pacsum_news | 12.56 | 2.23 | 10.09 | - | - |
| dir_pacsum__pagetrust_g1_m1 | 12.44 | 2.13 | 9.99 | -0.13 [-0.14, -0.11] (worse) | -2.07 [-2.08, -2.05] (worse) |
| dir_penalty_only | 11.75 | 2.25 | 9.67 | -0.81 [-0.82, -0.79] (worse) | -2.75 [-2.76, -2.73] (worse) |
| Lead | 11.75 | 2.25 | 9.67 | -0.81 [-0.82, -0.79] (worse) | -2.75 [-2.76, -2.73] (worse) |

** = significantly better (whole 95% CI above 0); (worse) = significantly worse.
