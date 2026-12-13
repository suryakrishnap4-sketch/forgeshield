# Day 45: Vendor Template Memory — Impostor Evaluation & Cold-Start Rule

- **Evaluated Pairs:** 78 genuine vs. 78 layout-impostor receipts
- **Cold-Start Rule (`< 5` genuine receipts):** 0 low-volume vendor receipts safely abstained (`status = insufficient_data`)
- **Impostor Detection AUROC:** `0.6697`
- **At `p95` Operating Threshold (`deviation_score > 0.50`):** Detection Rate (TPR) = `57.69%`, False Alarm Rate (FPR) = `28.21%`
- **ROC Curve Artifact:** `docs/vendor_impostor_roc.png`

| Threshold | False Alarm Rate (FPR) | Impostor Detection Rate (TPR) |
| :---: | :---: | :---: |
| `0.00` | `100.00%` | `100.00%` |
| `0.20` | `87.18%` | `100.00%` |
| `0.40` | `58.97%` | `78.21%` |
| `0.60` | `21.79%` | `38.46%` |
| `0.80` | `2.56%` | `17.95%` |
| `1.00` | `0.00%` | `5.13%` |