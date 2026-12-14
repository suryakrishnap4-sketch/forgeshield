# ForgeShield — Multi-Signal Expense Receipt Fraud Detection

ForgeShield detects tampered, fabricated, post-dated, and duplicate expense receipts by fusing five independent forensic signals into a calibrated, SHAP-explainable fraud risk score.

## Architecture

```mermaid
flowchart LR
    A[Receipt Image] --> B[1. OCR & Business Rules]
    A --> C[2. ONNX TamperUNet ResNet34]
    A --> D[3. DINOv2 Vendor Memory]
    A --> E[4. SHA-256 + pHash Duplicate DB]
    B & C & D & E --> F[5. Calibrated GBDT + SHAP]
    F --> G[FastAPI + React Forensic Dashboard]