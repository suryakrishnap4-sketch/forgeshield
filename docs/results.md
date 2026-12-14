# ForgeShield Final Evaluation Results (`v0.7`)

- **Overall Calibrated Test AUROC:** **1.0000**
- **Overall Test Brier Score:** **0.0031**

## 1. Known Vendors vs. Cold-Start (New Vendors)
| Vendor Regime | Samples | AUROC | Fraud Recall (@ 0.50) | False Positive Rate (@ 0.50) |
| :--- | :---: | :---: | :---: | :---: |
| Known Vendors (>= 5 templates) | 50 | **N/A** | 0.0% | 0.0% |
| Cold-Start / New Vendors (< 5 templates) | 50 | **N/A** | 100.0% | 0.0% |

## 2. Performance Across Image Degradation Conditions
| Image Condition | Samples | AUROC | Fraud Recall (@ 0.50) | False Positive Rate (@ 0.50) |
| :--- | :---: | :---: | :---: | :---: |
| `clean` | 100 | **1.0000** | 100.0% | 0.0% |