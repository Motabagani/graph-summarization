# Pairwise ordering accuracy on unseen development documents 300-499 (%)

| Model | pairs | All | 1 | 2-3 | 4-7 | 8-15 | 16+ |
|---|---|---|---|---|---|---|---|
| albert_collapsed | 44404 | 51.8 | 51.2 | 51.7 | 50.9 | 51.8 | 52.4 |
| albert_fp32_1e-5 | 44404 | 67.4 | 64.6 | 61.9 | 63.2 | 65.5 | 72.3 |
| albert_fp32_2e-5 | 44404 | 67.3 | 63.5 | 61.9 | 62.1 | 65.6 | 72.5 |
| albert_untrained | 44404 | 53.0 | 62.5 | 55.1 | 53.6 | 52.5 | 50.9 |
| bert_trained | 44404 | 65.2 | 57.8 | 58.9 | 60.4 | 63.5 | 71.2 |
| bert_untrained | 44404 | 50.9 | 60.3 | 51.9 | 49.7 | 50.0 | 50.1 |
