# Day 29: ELA Baseline Evaluation (`val.csv`)

- **Validation Samples:** 152
- **Overall Image-Level AUROC:** `0.5178`

## AUROC Breakdown by JPEG Compression Quality
| JPEG Quality | Samples | Val AUROC | Observation |
| :---: | :---: | :---: | :--- |
| Q=55 | 22 | `0.3974` | Heavy compression masks local tamper residuals |
| Q=65 | 37 | `0.5078` | Heavy compression masks local tamper residuals |
| Q=75 | 25 | `0.4767` | Higher quality preserves sharper JPEG grid differences |
| Q=85 | 38 | `0.5213` | Higher quality preserves sharper JPEG grid differences |
| Q=92 | 30 | `0.6116` | Higher quality preserves sharper JPEG grid differences |

## Key Failure Modes of Classical ELA
1. **Low-Quality JPEG Re-Compression (`Q <= 65`):** Global quantization noise swamps localized edit residuals, collapsing separation between clean and tampered receipts.
2. **Copy-Move Cloning (`copy_move`):** Because cloned patches originate from the same receipt at the identical compression level, ELA shows almost zero differential residual.
3. **Global Affine Transforms:** Slight rotation and sensor noise applied during phone capture alter the entire DCT block grid uniformly, drowning out small 1-word edits.