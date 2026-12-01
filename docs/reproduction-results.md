# Reproducing Table 1

We reran the released Scaffold3D checkpoint on the same 134 scenes as Table 1.

| Dataset | Scenes | Paper AUC@10 | Release rerun AUC@10 |
|---|---:|---:|---:|
| ScanNet++ | 29 | 69.6 | 69.46 |
| ETH3D | 26 | 66.4 | 66.17 |
| Tanks & Temples | 32 | 60.9 | 60.46 |
| 4D-DRESS | 24 | 92.9 | 93.05 |
| MV-dVRK | 23 | 90.4 | 90.37 |

The largest difference from the paper in dataset-average AUC@10 was 0.44 points on Tanks & Temples. A second ETH3D run scored 66.10 AUC@10, with differences of up to 2.33 points between runs on individual scenes.

[Run the benchmark](../BENCHMARK.md) or [download the archived scores behind the paper tables](https://huggingface.co/ethz-vlg/scaffold3d/tree/0e3cd910643df684255ff2319145a0b86d8fc02e/paper-results).
