# Full test sets: direction rules vs baselines (same documents in each column)


## cnn_dailymail: 11490 documents
Best baseline: PacSum (unnormalized). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| PacSum (unnormalized) | 38.67 | 16.91 | 35.20 | - | - |
| Lead | 38.65 | 17.00 | 35.26 | +0.10 [-0.06, +0.27] | -0.02 [-0.17, +0.12] |
| dir_pacsum_news | 38.54 | 16.85 | 35.14 | - | - |
| dir_pacsum_tuned | 38.54 | 16.85 | 35.14 | +0.00 [+0.00, +0.00] | -0.13 [-0.24, -0.01] (worse) |
| PacSum (normalized) | 38.54 | 16.85 | 35.14 | +0.00 [+0.00, +0.00] | -0.13 [-0.24, -0.01] (worse) |
| LexPageRank (per-article idf) | 37.39 | 16.17 | 34.07 | -1.15 [-1.32, -0.98] (worse) | -1.28 [-1.44, -1.11] (worse) |
| dir_lead | 37.31 | 16.11 | 33.99 | -1.24 [-1.36, -1.12] (worse) | -1.36 [-1.51, -1.21] (worse) |
| dir_asym_boundary_penalty | 37.29 | 15.72 | 33.92 | -1.25 [-1.37, -1.14] (worse) | -1.38 [-1.52, -1.24] (worse) |
| dir_boundary_penalty | 36.74 | 15.20 | 33.36 | -1.80 [-1.93, -1.67] (worse) | -1.93 [-2.07, -1.78] (worse) |
| dir_boundary | 36.55 | 15.35 | 33.25 | -1.99 [-2.13, -1.85] (worse) | -2.12 [-2.28, -1.95] (worse) |
| TextRank (normalized) | 34.27 | 13.79 | 31.00 | -4.27 [-4.45, -4.09] (worse) | -4.40 [-4.58, -4.21] (worse) |
| LexPageRank (corpus idf) | 33.58 | 12.82 | 30.48 | -4.97 [-5.17, -4.76] (worse) | -5.09 [-5.30, -4.89] (worse) |
| dir_none | 33.56 | 13.49 | 30.37 | -4.99 [-5.17, -4.80] (worse) | -5.11 [-5.31, -4.91] (worse) |
| DegreeCentrality (normalized) | 33.56 | 13.49 | 30.37 | -4.99 [-5.17, -4.80] (worse) | -5.11 [-5.31, -4.91] (worse) |
| dir_subsumption | 33.50 | 13.34 | 30.18 | -5.04 [-5.21, -4.87] (worse) | -5.17 [-5.35, -4.99] (worse) |
| TextRank (unnormalized) | 33.14 | 13.09 | 29.89 | -5.40 [-5.58, -5.22] (worse) | -5.53 [-5.70, -5.35] (worse) |
| DegreeCentrality (unnormalized) | 32.96 | 13.07 | 29.73 | -5.59 [-5.77, -5.41] (worse) | -5.71 [-5.89, -5.54] (worse) |
| dir_subsumption_penalty | 32.89 | 12.63 | 29.58 | -5.65 [-5.83, -5.48] (worse) | -5.78 [-5.95, -5.61] (worse) |
| TextRank (Mihalcea 2004) | 31.97 | 11.79 | 28.65 | -6.58 [-6.76, -6.39] (worse) | -6.70 [-6.88, -6.52] (worse) |

## pubmed: 6658 documents
Best baseline: LexPageRank (corpus idf). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| dir_asym_boundary_penalty | 40.84 | 16.08 | 36.54 | +1.32 [+1.18, +1.47] ** | +0.60 [+0.39, +0.80] ** |
| dir_boundary_penalty | 40.77 | 15.82 | 36.45 | +1.26 [+1.10, +1.42] ** | +0.54 [+0.34, +0.73] ** |
| dir_boundary | 40.46 | 15.70 | 35.99 | +0.95 [+0.78, +1.12] ** | +0.22 [+0.03, +0.42] ** |
| LexPageRank (corpus idf) | 40.24 | 14.87 | 35.56 | - | - |
| dir_pacsum_tuned | 39.63 | 15.26 | 35.36 | +0.12 [+0.03, +0.20] ** | -0.61 [-0.82, -0.40] (worse) |
| PacSum (normalized) | 39.63 | 15.26 | 35.36 | +0.12 [+0.03, +0.20] ** | -0.61 [-0.82, -0.40] (worse) |
| LexPageRank (per-article idf) | 39.59 | 14.18 | 34.52 | +0.07 [-0.14, +0.29] | -0.65 [-0.81, -0.49] (worse) |
| dir_pacsum_news | 39.51 | 15.10 | 35.30 | - | - |
| dir_lead | 39.40 | 15.11 | 35.04 | -0.12 [-0.25, +0.02] | -0.84 [-1.05, -0.63] (worse) |
| TextRank (normalized) | 38.48 | 14.03 | 33.54 | -1.04 [-1.25, -0.82] (worse) | -1.76 [-1.95, -1.57] (worse) |
| dir_none | 37.91 | 13.77 | 33.10 | -1.60 [-1.82, -1.39] (worse) | -2.33 [-2.53, -2.13] (worse) |
| DegreeCentrality (normalized) | 37.91 | 13.77 | 33.10 | -1.60 [-1.82, -1.39] (worse) | -2.33 [-2.53, -2.13] (worse) |
| TextRank (Mihalcea 2004) | 37.64 | 12.41 | 32.12 | -1.87 [-2.09, -1.65] (worse) | -2.59 [-2.77, -2.42] (worse) |
| dir_subsumption | 36.78 | 12.28 | 31.48 | -2.73 [-2.94, -2.53] (worse) | -3.46 [-3.66, -3.26] (worse) |
| PacSum (unnormalized) | 36.40 | 12.84 | 32.10 | -3.11 [-3.27, -2.96] (worse) | -3.84 [-4.09, -3.59] (worse) |
| dir_subsumption_penalty | 36.35 | 11.51 | 31.01 | -3.16 [-3.37, -2.96] (worse) | -3.89 [-4.08, -3.69] (worse) |
| Lead | 35.22 | 12.06 | 31.77 | -4.29 [-4.50, -4.08] (worse) | -5.02 [-5.30, -4.74] (worse) |
| TextRank (unnormalized) | 34.20 | 10.51 | 29.06 | -5.31 [-5.54, -5.08] (worse) | -6.04 [-6.26, -5.81] (worse) |
| DegreeCentrality (unnormalized) | 33.86 | 10.39 | 28.79 | -5.65 [-5.89, -5.42] (worse) | -6.38 [-6.61, -6.15] (worse) |

## arxiv: 6440 documents
Best baseline: LexPageRank (corpus idf). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| LexPageRank (corpus idf) | 37.93 | 12.21 | 32.85 | - | - |
| LexPageRank (per-article idf) | 37.65 | 11.89 | 32.34 | +0.42 [+0.22, +0.62] ** | -0.28 [-0.43, -0.13] (worse) |
| dir_pacsum_news | 37.23 | 11.73 | 32.49 | - | - |
| dir_pacsum_tuned | 37.23 | 11.73 | 32.49 | +0.00 [+0.00, +0.00] | -0.70 [-0.89, -0.50] (worse) |
| PacSum (normalized) | 37.23 | 11.73 | 32.49 | +0.00 [+0.00, +0.00] | -0.70 [-0.89, -0.50] (worse) |
| dir_asym_boundary_penalty | 36.42 | 11.61 | 31.82 | -0.81 [-0.97, -0.65] (worse) | -1.51 [-1.74, -1.28] (worse) |
| dir_boundary_penalty | 36.33 | 11.60 | 31.78 | -0.89 [-1.08, -0.71] (worse) | -1.59 [-1.83, -1.36] (worse) |
| dir_boundary | 35.90 | 11.58 | 31.25 | -1.33 [-1.51, -1.14] (worse) | -2.02 [-2.26, -1.79] (worse) |
| dir_lead | 35.85 | 11.07 | 31.17 | -1.38 [-1.50, -1.26] (worse) | -2.08 [-2.29, -1.87] (worse) |
| TextRank (Mihalcea 2004) | 35.36 | 9.73 | 29.61 | -1.87 [-2.06, -1.67] (worse) | -2.57 [-2.73, -2.40] (worse) |
| TextRank (normalized) | 34.39 | 10.04 | 29.56 | -2.84 [-3.04, -2.64] (worse) | -3.54 [-3.73, -3.35] (worse) |
| PacSum (unnormalized) | 34.31 | 9.41 | 30.05 | -2.92 [-3.10, -2.73] (worse) | -3.61 [-3.83, -3.40] (worse) |
| dir_subsumption_penalty | 34.00 | 9.22 | 28.46 | -3.23 [-3.42, -3.05] (worse) | -3.93 [-4.11, -3.75] (worse) |
| Lead | 33.73 | 8.91 | 29.82 | -3.49 [-3.69, -3.29] (worse) | -4.19 [-4.40, -3.99] (worse) |
| dir_subsumption | 33.55 | 9.31 | 28.26 | -3.68 [-3.87, -3.49] (worse) | -4.38 [-4.59, -4.17] (worse) |
| dir_none | 33.37 | 9.68 | 28.77 | -3.85 [-4.06, -3.65] (worse) | -4.55 [-4.78, -4.33] (worse) |
| DegreeCentrality (normalized) | 33.37 | 9.68 | 28.77 | -3.85 [-4.06, -3.65] (worse) | -4.55 [-4.78, -4.33] (worse) |
| TextRank (unnormalized) | 29.47 | 7.44 | 24.66 | -7.76 [-8.04, -7.48] (worse) | -8.46 [-8.74, -8.18] (worse) |
| DegreeCentrality (unnormalized) | 29.10 | 7.33 | 24.38 | -8.13 [-8.41, -7.84] (worse) | -8.82 [-9.11, -8.54] (worse) |

## billsum: 3269 documents
Best baseline: LexPageRank (corpus idf). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| LexPageRank (corpus idf) | 40.57 | 18.44 | 31.23 | - | - |
| LexPageRank (per-article idf) | 40.19 | 17.90 | 30.52 | +0.16 [-0.15, +0.47] | -0.38 [-0.64, -0.11] (worse) |
| dir_pacsum_tuned | 40.16 | 18.40 | 31.29 | +0.13 [-0.05, +0.30] | -0.41 [-0.69, -0.13] (worse) |
| PacSum (normalized) | 40.16 | 18.40 | 31.29 | +0.13 [-0.05, +0.30] | -0.41 [-0.69, -0.13] (worse) |
| dir_lead | 40.09 | 18.42 | 31.14 | +0.06 [-0.14, +0.26] | -0.48 [-0.75, -0.20] (worse) |
| dir_pacsum_news | 40.03 | 18.12 | 31.49 | - | - |
| TextRank (normalized) | 39.88 | 18.21 | 30.35 | -0.15 [-0.46, +0.17] | -0.68 [-0.95, -0.41] (worse) |
| dir_subsumption_penalty | 39.86 | 17.46 | 29.81 | -0.17 [-0.48, +0.14] | -0.70 [-0.99, -0.41] (worse) |
| dir_subsumption | 39.51 | 17.65 | 29.66 | -0.52 [-0.84, -0.20] (worse) | -1.06 [-1.34, -0.77] (worse) |
| PacSum (unnormalized) | 39.35 | 17.30 | 29.80 | -0.68 [-0.97, -0.40] (worse) | -1.22 [-1.53, -0.91] (worse) |
| dir_asym_boundary_penalty | 39.33 | 17.27 | 30.77 | -0.70 [-0.94, -0.45] (worse) | -1.23 [-1.53, -0.93] (worse) |
| TextRank (Mihalcea 2004) | 39.28 | 17.00 | 29.27 | -0.75 [-1.07, -0.43] (worse) | -1.28 [-1.57, -1.00] (worse) |
| dir_boundary | 39.22 | 17.25 | 30.15 | -0.81 [-1.10, -0.53] (worse) | -1.35 [-1.64, -1.06] (worse) |
| dir_none | 39.00 | 17.67 | 29.62 | -1.03 [-1.35, -0.71] (worse) | -1.57 [-1.85, -1.28] (worse) |
| DegreeCentrality (normalized) | 39.00 | 17.67 | 29.62 | -1.03 [-1.35, -0.71] (worse) | -1.57 [-1.85, -1.28] (worse) |
| Lead | 38.94 | 17.86 | 31.14 | -1.09 [-1.31, -0.87] (worse) | -1.63 [-1.98, -1.27] (worse) |
| dir_boundary_penalty | 38.89 | 16.77 | 30.35 | -1.14 [-1.43, -0.86] (worse) | -1.68 [-1.98, -1.38] (worse) |
| TextRank (unnormalized) | 38.63 | 16.39 | 28.66 | -1.40 [-1.74, -1.06] (worse) | -1.94 [-2.26, -1.62] (worse) |
| DegreeCentrality (unnormalized) | 38.48 | 16.26 | 28.53 | -1.55 [-1.89, -1.21] (worse) | -2.09 [-2.41, -1.76] (worse) |

## wikihow: 213293 documents
Best baseline: LexPageRank (corpus idf). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| LexPageRank (corpus idf) | 24.91 | 6.13 | 22.95 | - | - |
| LexPageRank (per-article idf) | 24.66 | 5.94 | 22.63 | +0.59 [+0.56, +0.61] ** | -0.25 [-0.27, -0.22] (worse) |
| TextRank (normalized) | 24.63 | 6.04 | 22.71 | +0.55 [+0.53, +0.58] ** | -0.28 [-0.30, -0.25] (worse) |
| dir_lead | 24.40 | 5.88 | 22.55 | +0.32 [+0.31, +0.34] ** | -0.51 [-0.53, -0.48] (worse) |
| DegreeCentrality (normalized) | 24.39 | 5.98 | 22.52 | +0.31 [+0.29, +0.34] ** | -0.52 [-0.54, -0.49] (worse) |
| dir_none | 24.39 | 5.98 | 22.52 | +0.31 [+0.29, +0.34] ** | -0.52 [-0.54, -0.49] (worse) |
| dir_pacsum_tuned | 24.37 | 5.85 | 22.53 | +0.30 [+0.28, +0.31] ** | -0.54 [-0.56, -0.51] (worse) |
| PacSum (normalized) | 24.37 | 5.85 | 22.53 | +0.30 [+0.28, +0.31] ** | -0.54 [-0.56, -0.51] (worse) |
| dir_boundary | 24.28 | 5.76 | 22.42 | +0.20 [+0.18, +0.23] ** | -0.63 [-0.65, -0.60] (worse) |
| TextRank (Mihalcea 2004) | 24.23 | 5.67 | 21.97 | +0.16 [+0.13, +0.18] ** | -0.68 [-0.70, -0.65] (worse) |
| dir_pacsum_news | 24.07 | 5.62 | 22.28 | - | - |
| dir_asym_boundary_penalty | 23.99 | 5.50 | 22.18 | -0.08 [-0.10, -0.06] (worse) | -0.92 [-0.94, -0.89] (worse) |
| dir_boundary_penalty | 23.98 | 5.48 | 22.16 | -0.09 [-0.11, -0.07] (worse) | -0.93 [-0.95, -0.90] (worse) |
| dir_subsumption | 23.85 | 5.53 | 21.76 | -0.23 [-0.25, -0.20] (worse) | -1.06 [-1.09, -1.04] (worse) |
| TextRank (unnormalized) | 23.69 | 5.51 | 21.59 | -0.38 [-0.41, -0.35] (worse) | -1.21 [-1.24, -1.19] (worse) |
| DegreeCentrality (unnormalized) | 23.56 | 5.48 | 21.48 | -0.51 [-0.54, -0.48] (worse) | -1.34 [-1.37, -1.32] (worse) |
| PacSum (unnormalized) | 23.53 | 5.34 | 21.67 | -0.55 [-0.56, -0.53] (worse) | -1.38 [-1.41, -1.35] (worse) |
| dir_subsumption_penalty | 23.46 | 5.26 | 21.32 | -0.62 [-0.64, -0.59] (worse) | -1.45 [-1.48, -1.43] (worse) |
| Lead | 22.57 | 4.99 | 20.94 | -1.50 [-1.52, -1.48] (worse) | -2.33 [-2.36, -2.31] (worse) |

## tldr17: 1923665 documents
Best baseline: TextRank (Mihalcea 2004). Differences are ROUGE-1, rule minus reference, with paired 95% CI.

| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |
|---|---|---|---|---|---|
| TextRank (Mihalcea 2004) | 14.50 | 2.22 | 10.77 | - | - |
| TextRank (unnormalized) | 13.64 | 2.24 | 10.44 | +1.08 [+1.07, +1.10] ** | -0.86 [-0.87, -0.85] (worse) |
| DegreeCentrality (unnormalized) | 13.62 | 2.24 | 10.43 | +1.06 [+1.05, +1.07] ** | -0.88 [-0.89, -0.87] (worse) |
| LexPageRank (per-article idf) | 13.32 | 2.32 | 10.45 | +0.76 [+0.75, +0.78] ** | -1.18 [-1.19, -1.16] (worse) |
| dir_subsumption | 13.31 | 2.19 | 10.27 | +0.75 [+0.74, +0.76] ** | -1.19 [-1.20, -1.18] (worse) |
| dir_subsumption_penalty | 13.29 | 2.15 | 10.21 | +0.73 [+0.72, +0.75] ** | -1.21 [-1.22, -1.19] (worse) |
| TextRank (normalized) | 13.26 | 2.29 | 10.42 | +0.70 [+0.68, +0.71] ** | -1.24 [-1.26, -1.23] (worse) |
| PacSum (unnormalized) | 13.24 | 2.19 | 10.31 | +0.68 [+0.67, +0.69] ** | -1.26 [-1.27, -1.25] (worse) |
| LexPageRank (corpus idf) | 13.14 | 2.33 | 10.39 | +0.58 [+0.56, +0.59] ** | -1.36 [-1.38, -1.35] (worse) |
| dir_none | 13.05 | 2.28 | 10.31 | +0.48 [+0.47, +0.50] ** | -1.45 [-1.47, -1.44] (worse) |
| DegreeCentrality (normalized) | 13.05 | 2.28 | 10.31 | +0.48 [+0.47, +0.50] ** | -1.45 [-1.47, -1.44] (worse) |
| dir_boundary | 12.83 | 2.30 | 10.21 | +0.27 [+0.25, +0.28] ** | -1.67 [-1.69, -1.66] (worse) |
| dir_lead | 12.75 | 2.29 | 10.22 | +0.19 [+0.18, +0.20] ** | -1.75 [-1.76, -1.73] (worse) |
| dir_boundary_penalty | 12.71 | 2.28 | 10.14 | +0.14 [+0.13, +0.16] ** | -1.80 [-1.81, -1.78] (worse) |
| dir_asym_boundary_penalty | 12.69 | 2.27 | 10.14 | +0.13 [+0.11, +0.14] ** | -1.81 [-1.83, -1.80] (worse) |
| dir_pacsum_tuned | 12.67 | 2.23 | 10.13 | +0.11 [+0.10, +0.12] ** | -1.83 [-1.84, -1.82] (worse) |
| PacSum (normalized) | 12.67 | 2.23 | 10.13 | +0.11 [+0.10, +0.12] ** | -1.83 [-1.84, -1.82] (worse) |
| dir_pacsum_news | 12.56 | 2.23 | 10.09 | - | - |
| Lead | 11.75 | 2.25 | 9.67 | -0.81 [-0.82, -0.79] (worse) | -2.75 [-2.76, -2.73] (worse) |

** = significantly better (whole 95% CI above 0); (worse) = significantly worse.
