const OFFLINE_SAMPLES = [
  { id: "demo-clean", title: "Authentic Retail Receipt", subtitle: "Clean OCR + Layout Match" },
  { id: "demo-tamper", title: "Digit-Altered Invoice", subtitle: "Total Manipulated ($42.50 -> $92.50)" },
  { id: "demo-dup", title: "Duplicate Submission", subtitle: "Exact Perceptual Hash Match" }
];
const OFFLINE_RESULTS = {
  "demo-clean": {
    risk_score: 0.0821,
    decision: "AUTHENTIC -- LOW RISK",
    signals: { ocr_mismatch: 0.0, tamper_area_ratio: 0.004, vendor_drift: 0.11, duplicate_match: 0.0 },
    shap_top: [
      { feature: "total_arithmetic_mismatch", impact: -0.28 },
      { feature: "unet_tamper_mask_score", impact: -0.21 },
      { feature: "dinov2_layout_distance", impact: -0.14 }
    ],
    vendor_memory: { deviation_score: 0.11, closest_templates: [] },
    duplicate: { is_duplicate: false, tier: "NONE", explanation: "No prior matching receipt hash found in vault." },
    timings_ms: { ocr_and_rules: 210.4, unet_tamper: 185.2, dinov2_vendor: 142.0, duplicate_check: 18.1, risk_and_shap: 12.3, total_ms: 568.0 }
  },
  "demo-tamper": {
    risk_score: 0.9340,
    decision: "HIGH RISK -- LIKELY FORGED",
    signals: { ocr_mismatch: 1.0, tamper_area_ratio: 0.142, vendor_drift: 0.79, duplicate_match: 0.0 },
    shap_top: [
      { feature: "total_arithmetic_mismatch", impact: 0.44 },
      { feature: "unet_tamper_mask_score", impact: 0.31 },
      { feature: "dinov2_layout_distance", impact: 0.18 }
    ],
    vendor_memory: { deviation_score: 0.79, closest_templates: [] },
    duplicate: { is_duplicate: false, tier: "NONE", explanation: "Unique receipt hash, but localized pixel splice detected on total line." },
    timings_ms: { ocr_and_rules: 245.1, unet_tamper: 198.6, dinov2_vendor: 154.3, duplicate_check: 21.0, risk_and_shap: 25.5, total_ms: 644.5 }
  },
  "demo-dup": {
    risk_score: 0.8850,
    decision: "HIGH RISK -- DUPLICATE CLAIM",
    signals: { ocr_mismatch: 0.0, tamper_area_ratio: 0.01, vendor_drift: 0.09, duplicate_match: 1.0 },
    shap_top: [
      { feature: "perceptual_hash_similarity", impact: 0.52 },
      { feature: "exact_amount_vendor_match", impact: 0.27 },
      { feature: "unet_tamper_mask_score", impact: -0.05 }
    ],
    vendor_memory: { deviation_score: 0.09, closest_templates: [] },
    duplicate: { is_duplicate: true, tier: "EXACT_PHASH", explanation: "Matched previously submitted claim #FS-2026-0819 with 99.4% perceptual similarity." },
    timings_ms: { ocr_and_rules: 195.0, unet_tamper: 179.4, dinov2_vendor: 138.2, duplicate_check: 16.5, risk_and_shap: 19.1, total_ms: 548.2 }
  }
};

import { useEffect, useRef, useState } from "react";
import {
  analyzeElaSource,
  analyzeReceipt,
  assessRisk,
  clearDuplicateVault,
  createForgeryVariant,
  downloadForensicCertificate,
  removeDuplicateHistory
} from "./utils/forensics.js";
import {
  createSampleReceipt,
  parseReceiptText,
  recognizeReceiptText
} from "./utils/receiptOcr.js";
import "./App.css";

const HIGH_RISK_THRESHOLD = 0.5;

function verdictForRisk(riskScore, isDuplicate = false) {
  if (riskScore < HIGH_RISK_THRESHOLD) return "NO STRONG TAMPER SIGNALS";
  return isDuplicate ? "POSSIBLE DUPLICATE CLAIM" : "HIGH RISK SIGNALS DETECTED";
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatDate(value) {
  if (!value) return "Unavailable";
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(new Date(value));
}

function formatExactTimestamp(value) {
  if (!value) return "Unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : `${formatDate(value)} (${date.toISOString()})`;
}

function formatReceiptAmount(audit, amount) {
  if (amount === null || amount === undefined) return "Not found";
  return `${audit?.currencySymbol || ""}${amount.toFixed(2)}`;
}

function getMetadataFlag(metadata) {
  const flags = [...metadata.softwareMarkers];
  if (metadata.dimensionHint) flags.push("screenshot dimensions");
  return flags.length ? `Review: ${flags.join(", ")}` : "No known markers";
}

function getTamperExplanation(report, audit) {
  const reasons = [];
  if (report.ela.elaConfidence >= 0.35 || report.ela.tamperAreaRatio >= 0.05) {
    reasons.push("ELA found unusual pixel-compression patterns");
  }
  if (report.metadata.softwareMarkers.length) {
    reasons.push(`editing software signature${report.metadata.softwareMarkers.length === 1 ? "" : "s"} (${report.metadata.softwareMarkers.join(", ")})`);
  }
  if (audit?.math?.matches === false) {
    reasons.push("the receipt subtotal, tax, and total do not reconcile");
  }
  return reasons.length
    ? `This receipt was flagged because ${reasons.join("; ")}. These are review signals, not proof of fraud.`
    : "The combined forensic signals crossed the high-risk threshold. Review the heatmap, receipt math, and metadata before deciding.";
}

function createVerificationSummary({ ela, metadata, duplicate, receiptAudit, riskScore, simulation = "original", fileName }) {
  const isDuplicate = Boolean(duplicate?.isDuplicate);
  const isTampered = simulation !== "original";
  const isHighRisk = riskScore >= HIGH_RISK_THRESHOLD || isDuplicate;
  const issues = [];

  if (isDuplicate) issues.push("Duplicate receipt hash already exists in vault");
  if (ela.elaConfidence >= 0.35 || ela.tamperAreaRatio >= 0.05 || isTampered) {
    issues.push("Elevated ELA compression mismatch");
  }
  if (metadata.softwareMarkers.length) {
    issues.push(`Editing software signature found: ${metadata.softwareMarkers.join(", ")}`);
  }
  if (receiptAudit?.math?.matches === false) {
    issues.push("Receipt subtotal, tax, and total do not reconcile");
  }
  if (isTampered) {
    issues.push(`${simulation === "digit" ? "Digit alteration" : "Font splice"} forgery simulation applied`);
  }
  if (isHighRisk && !issues.length) issues.push("Combined forensic signals exceeded the high-risk threshold");

  const attemptNumber = duplicate?.attemptNumber || 1;
  const attemptLabel = attemptNumber === 1 ? "1st" : attemptNumber === 2 ? "2nd" : attemptNumber === 3 ? "3rd" : `${attemptNumber}th`;

  return {
    fileName: fileName || metadata.fileName || "Receipt",
    riskScore,
    isHighRisk: isHighRisk || isTampered,
    isDuplicate,
    elaScore: `${(ela.elaConfidence * 100).toFixed(1)}%`,
    pixelArea: `${(ela.tamperAreaRatio * 100).toFixed(2)}%`,
    meanDifference: Number(ela.meanDifference).toFixed(2),
    metadataStatus: metadata.signatureScanError
      ? "Signature scan unavailable"
      : metadata.softwareMarkers.length ? metadata.softwareMarkers.join(", ") : "Clean",
    duplicateStatus: isDuplicate
      ? `Duplicate — Seen ${attemptNumber}x`
      : duplicate?.vaultCheckSkipped
        ? "Not checked"
        : `Unique — ${attemptLabel} scan`,
    issues
  };
}

function TermHint({ children, description }) {
  return <abbr className="term-hint" title={description}>{children}</abbr>;
}

function QuickTestBar({ quickSampleId, loading, onRun, className = "" }) {
  const disabled = loading || Boolean(quickSampleId);
  return (
    <div className={`quick-test-block ${className}`} aria-label="Try a sample receipt">
      <span className="quick-test-label">{className ? "OR RUN A ONE-CLICK SAMPLE" : "ONE-CLICK SAMPLE SCANS"}</span>
      <div className="quick-test-pills">
        <button type="button" onClick={() => void onRun("authentic")} disabled={disabled}>
          {quickSampleId === "authentic" ? "Scanning..." : "Try Authentic Receipt"}
        </button>
        <button type="button" onClick={() => void onRun("tampered")} disabled={disabled}>
          {quickSampleId === "tampered" ? "Scanning..." : "Try Tampered Receipt"}
        </button>
        <button type="button" onClick={() => void onRun("duplicate")} disabled={disabled}>
          {quickSampleId === "duplicate" ? "Scanning twice..." : "Try Duplicate Claim"}
        </button>
      </div>
    </div>
  );
}

function App() {
  const [activeSampleId, setActiveSampleId] = useState("");
  const [analysis, setAnalysis] = useState(null);
  const [receiptAudit, setReceiptAudit] = useState(null);
  const [ocrProgress, setOcrProgress] = useState(null);
  const [demoResult, setDemoResult] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [simulationPreview, setSimulationPreview] = useState("");
  const [currentEla, setCurrentEla] = useState(null);
  const [simulation, setSimulation] = useState("original");
  const [loading, setLoading] = useState(false);
  const [scanError, setScanError] = useState("");
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.65);
  const [vaultNotice, setVaultNotice] = useState("");
  const [batchResults, setBatchResults] = useState([]);
  const [batchTotal, setBatchTotal] = useState(0);
  const [isDragging, setIsDragging] = useState(false);
  const [scannerMode, setScannerMode] = useState("");
  const [quickSampleId, setQuickSampleId] = useState("");
  const [scanResultModal, setScanResultModal] = useState(null);
  const [showSummaryModal, setShowSummaryModal] = useState(false);
  const [verificationSummary, setVerificationSummary] = useState(null);
  const [splitPosition, setSplitPosition] = useState(50);
  const [previewMode, setPreviewMode] = useState("split");
  const [showFeatureTour, setShowFeatureTour] = useState(true);
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const cameraRequestRef = useRef(0);
  const fileInputRef = useRef(null);
  const modalCloseRef = useRef(null);
  const modalOpenerRef = useRef(null);
  const resultModalPrimaryRef = useRef(null);
  const resultModalReturnFocusRef = useRef(null);
  const summaryCloseRef = useRef(null);
  const summaryReturnFocusRef = useRef(null);
  const previousScannerModeRef = useRef("");
  const resultsRef = useRef(null);
  const previewUrlRef = useRef("");
  const requestIdRef = useRef(0);
  const quickSampleRequestRef = useRef(0);

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
  }, []);

  const scanComplete = !loading && (
    Boolean(analysis || demoResult) || (batchTotal > 0 && batchResults.length === batchTotal)
  );
  useEffect(() => {
    if (scanComplete) {
      resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [scanComplete]);

  const releasePreview = () => {
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = "";
    setPreviewUrl("");
    setSimulationPreview("");
  };

  const stopCamera = () => {
    cameraRequestRef.current += 1;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraActive(false);
  };

  const resetWorkspace = () => {
    requestIdRef.current += 1;
    quickSampleRequestRef.current += 1;
    stopCamera();
    releasePreview();
    setLoading(false);
    setAnalysis(null);
    setReceiptAudit(null);
    setOcrProgress(null);
    setDemoResult(null);
    setCurrentEla(null);
    setSimulation("original");
    setActiveSampleId("");
    setScanError("");
    setCameraError("");
    setVaultNotice("");
    setBatchResults([]);
    setBatchTotal(0);
    setScannerMode("");
    setQuickSampleId("");
    setScanResultModal(null);
    setShowSummaryModal(false);
    setVerificationSummary(null);
    setSplitPosition(50);
    setPreviewMode("split");
    setIsDragging(false);
    if (fileInputRef.current) fileInputRef.current.value = "";
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const runSample = (id) => {
    requestIdRef.current += 1;
    quickSampleRequestRef.current += 1;
    summaryReturnFocusRef.current = document.activeElement;
    stopCamera();
    releasePreview();
    setLoading(false);
    setAnalysis(null);
    setReceiptAudit(null);
    setOcrProgress(null);
    setCurrentEla(null);
    setSimulation("original");
    setScanError("");
    setCameraError("");
    setVaultNotice("");
    setBatchResults([]);
    setBatchTotal(0);
    setActiveSampleId(id);
    setScanResultModal(null);
    summaryReturnFocusRef.current = document.activeElement;
    const result = OFFLINE_RESULTS[id] || OFFLINE_RESULTS["demo-tamper"];
    setDemoResult(result);
    setVerificationSummary({
      fileName: OFFLINE_SAMPLES.find((sample) => sample.id === id)?.title || "Sample receipt",
      riskScore: result.risk_score,
      isHighRisk: result.risk_score >= HIGH_RISK_THRESHOLD || result.duplicate.is_duplicate,
      isDuplicate: result.duplicate.is_duplicate,
      elaScore: "Demo data",
      pixelArea: `${(result.signals.tamper_area_ratio * 100).toFixed(2)}%`,
      meanDifference: "Demo data",
      metadataStatus: "Not simulated",
      duplicateStatus: result.duplicate.is_duplicate ? "Duplicate — Seen 2x" : "Unique — 1st scan",
      issues: result.duplicate.is_duplicate
        ? ["Duplicate receipt hash already exists in vault"]
        : result.risk_score >= HIGH_RISK_THRESHOLD
          ? ["Elevated ELA compression mismatch"]
          : []
    });
    setShowSummaryModal(true);
  };

  const runQuickSample = async (sampleId) => {
    if (loading || quickSampleId) return;
    const sampleRequestId = quickSampleRequestRef.current + 1;
    const workspaceRequestId = requestIdRef.current;
    quickSampleRequestRef.current = sampleRequestId;
    setQuickSampleId(sampleId);
    setScanError("");
    try {
      const sample = await createSampleReceipt(sampleId);
      if (sampleRequestId !== quickSampleRequestRef.current || workspaceRequestId !== requestIdRef.current) return;
      const options = {
        receiptText: sample.text,
        recordDuplicate: sampleId === "duplicate"
      };
      const firstPassSucceeded = await analyzeFile(sample.file, options);
      if (sampleId === "duplicate" && firstPassSucceeded) {
        await analyzeFile(sample.file, options);
      }
    } catch (error) {
      if (sampleRequestId === quickSampleRequestRef.current) {
        setScanError(`The sample receipt could not be created: ${error.message}`);
      }
    } finally {
      if (sampleRequestId === quickSampleRequestRef.current) setQuickSampleId("");
    }
  };

  const analyzeFile = async (file, { receiptText, recordDuplicate = true } = {}) => {
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    resultModalReturnFocusRef.current = document.activeElement;
    summaryReturnFocusRef.current = document.activeElement;
    setScanResultModal(null);
    setShowSummaryModal(false);
    const objectUrl = URL.createObjectURL(file);
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = objectUrl;
    setPreviewUrl(objectUrl);
    setSimulationPreview("");
    setAnalysis(null);
    setReceiptAudit(null);
    setDemoResult(null);
    setCurrentEla(null);
    setSimulation("original");
    setActiveSampleId("");
    setScanError("");
    setCameraError("");
    setVaultNotice("");
    setBatchResults([]);
    setBatchTotal(0);
    setLoading(true);
    setOcrProgress(receiptText === undefined ? 0 : null);

    try {
      const onOcrProgress = (progress) => {
        if (requestId === requestIdRef.current) setOcrProgress(progress);
      };
      const [report, audit] = await Promise.all([
        analyzeReceipt(file, { recordDuplicate }),
        receiptText === undefined
          ? recognizeReceiptText(file, onOcrProgress)
          : Promise.resolve(parseReceiptText(receiptText))
      ]);
      if (requestId !== requestIdRef.current) return false;
      const assessment = assessRisk({
        ela: report.ela,
        metadata: report.metadata,
        duplicate: report.duplicate,
        simulation: "original",
        receiptAudit: audit
      });
      setAnalysis(report);
      setReceiptAudit(audit);
      setCurrentEla(report.ela);
      setScannerMode("");
      setVerificationSummary(createVerificationSummary({
        ela: report.ela,
        metadata: report.metadata,
        duplicate: report.duplicate,
        receiptAudit: audit,
        riskScore: assessment.riskScore
      }));
      setShowSummaryModal(true);
      return true;
    } catch (error) {
      if (requestId !== requestIdRef.current) return false;
      setScanError(`Local analysis could not complete: ${error.message}`);
      setScannerMode("");
      setScanResultModal({ kind: "error", riskScore: null, error: error.message });
      releasePreview();
      return false;
    } finally {
      if (requestId === requestIdRef.current) {
        setLoading(false);
        setOcrProgress(null);
      }
    }
  };

  const analyzeBatch = async (files) => {
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    releasePreview();
    const firstPreviewUrl = URL.createObjectURL(files[0]);
    previewUrlRef.current = firstPreviewUrl;
    setPreviewUrl(firstPreviewUrl);
    setAnalysis(null);
    setReceiptAudit(null);
    setDemoResult(null);
    setCurrentEla(null);
    setSimulation("original");
    setActiveSampleId("");
    setScanError("");
    setCameraError("");
    setVaultNotice("");
    setBatchResults([]);
    setBatchTotal(files.length);
    setScanResultModal(null);
    setShowSummaryModal(false);
    summaryReturnFocusRef.current = document.activeElement;
    setLoading(true);
    setOcrProgress(0);

    const rows = [];
    try {
      for (const file of files) {
        if (requestId !== requestIdRef.current) return;
        try {
          const [report, receiptAudit] = await Promise.all([
            analyzeReceipt(file),
            recognizeReceiptText(file, (progress) => {
              if (requestId === requestIdRef.current) setOcrProgress(progress);
            })
          ]);
          const assessment = assessRisk({
            ela: report.ela,
            metadata: report.metadata,
            duplicate: report.duplicate,
            simulation: "original",
            receiptAudit
          });
          const metadataFlag = getMetadataFlag(report.metadata);
          rows.push({
            fileName: file.name || "Untitled receipt",
            report,
            receiptAudit,
            assessment,
            metadataFlag,
            duplicateStatus: report.duplicate.isDuplicate
              ? `Duplicate · ${report.duplicate.similarityPercent.toFixed(2)}%`
              : report.duplicate.storageError ? "Vault unavailable" : "No match",
            verdict: verdictForRisk(assessment.riskScore, report.duplicate.isDuplicate),
            flagged: assessment.riskScore >= 0.35
              || report.duplicate.isDuplicate
              || Boolean(report.duplicate.storageError)
              || receiptAudit.math.matches === false
              || report.metadata.softwareMarkers.length > 0
              || Boolean(report.metadata.dimensionHint)
          });
        } catch (error) {
          rows.push({
            fileName: file.name || "Untitled receipt",
            error: error.message,
            metadataFlag: "Analysis failed",
            duplicateStatus: "Unavailable",
            verdict: `Analysis failed: ${error.message}`,
            flagged: true
          });
        }
        setBatchResults([...rows]);
      }
    } finally {
      if (requestId === requestIdRef.current) {
        setLoading(false);
        setOcrProgress(null);
        setScannerMode("");
        const highestRiskVerified = rows
          .filter((row) => row.assessment)
          .sort((first, second) => second.assessment.riskScore - first.assessment.riskScore)[0];
        if (highestRiskVerified) {
          setVerificationSummary(createVerificationSummary({
            ela: highestRiskVerified.report.ela,
            metadata: highestRiskVerified.report.metadata,
            duplicate: highestRiskVerified.report.duplicate,
            receiptAudit: highestRiskVerified.receiptAudit,
            riskScore: highestRiskVerified.assessment.riskScore,
            fileName: highestRiskVerified.fileName
          }));
          setShowSummaryModal(true);
        }
      }
    }
  };

  const handleFiles = (selectedFiles) => {
    const files = Array.from(selectedFiles);
    if (!files.length) return;
    stopCamera();
    if (files.length === 1) {
      analyzeFile(files[0]);
    } else {
      analyzeBatch(files);
    }
  };

  const handleUpload = (event) => {
    const files = Array.from(event.target.files || []);
    event.target.value = "";
    handleFiles(files);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    if (loading) return;
    handleFiles(event.dataTransfer.files);
  };

  const openFilePicker = () => {
    if (!loading) fileInputRef.current?.click();
  };

  const openUploadModal = (event) => {
    if (loading) return;
    if (!event.currentTarget.closest(".scanner-modal")) {
      modalOpenerRef.current = event.currentTarget;
    }
    resetWorkspace();
    setScannerMode("upload");
  };

  const openCameraModal = (event) => {
    if (loading) return;
    modalOpenerRef.current = event.currentTarget;
    resetWorkspace();
    setScannerMode("camera");
    void startCamera();
  };

  const closeScannerModal = () => {
    stopCamera();
    setIsDragging(false);
    setScannerMode("");
  };

  useEffect(() => {
    if (!scannerMode) {
      if (previousScannerModeRef.current) modalOpenerRef.current?.focus();
      previousScannerModeRef.current = "";
      return undefined;
    }
    previousScannerModeRef.current = scannerMode;
    modalCloseRef.current?.focus();
    const handleKeyDown = (event) => {
      if (event.key === "Escape") {
        cameraRequestRef.current += 1;
        streamRef.current?.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
        if (videoRef.current) videoRef.current.srcObject = null;
        setCameraActive(false);
        setIsDragging(false);
        setScannerMode("");
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [scannerMode]);

  const handleDropzoneKeyDown = (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openFilePicker();
    }
  };

  const handleDownloadCsv = () => {
    const headers = ["File Name", "Risk Score", "ELA Score", "Math Consistency", "Metadata Flag", "Duplicate Status", "Verdicts"];
    const escapeCell = (value) => `"${String(value).replaceAll("\"", "\"\"")}"`;
    const rows = batchResults.map((item) => [
      item.fileName,
      item.assessment ? `${(item.assessment.riskScore * 100).toFixed(2)}%` : "N/A",
      item.report ? `${(item.report.ela.elaConfidence * 100).toFixed(2)}%` : "N/A",
      item.receiptAudit?.math?.matches === false
        ? "Mismatch"
        : item.receiptAudit?.math?.matches === true
          ? "Consistent"
          : item.receiptAudit?.status === "unavailable" ? "OCR unavailable" : "Incomplete",
      item.metadataFlag,
      item.duplicateStatus,
      item.verdict
    ]);
    const csv = [headers, ...rows].map((row) => row.map(escapeCell).join(",")).join("\r\n");
    const blob = new Blob([`\uFEFF${csv}`], { type: "text/csv;charset=utf-8" });
    const objectUrl = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = `ForgeShield-Batch-Audit-${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  };

  const handleCertificateDownload = async (report = analysis, assessment = riskAssessment, sample = demoResult) => {
    try {
      await downloadForensicCertificate({ analysis: report, assessment, demoResult: sample });
    } catch (error) {
      setScanError(`The audit certificate could not be created: ${error.message}`);
    }
  };

  const startCamera = async () => {
    const cameraRequestId = cameraRequestRef.current + 1;
    cameraRequestRef.current = cameraRequestId;
    setCameraError("");
    setScanError("");
    setDemoResult(null);
    setAnalysis(null);
    setReceiptAudit(null);
    setOcrProgress(null);
    setCurrentEla(null);
    setBatchResults([]);
    setBatchTotal(0);
    setActiveSampleId("");
    releasePreview();

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("Live camera is unavailable in this browser. Upload a receipt image instead.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" } },
        audio: false
      });
      if (cameraRequestId !== cameraRequestRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      if (!videoRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
        setCameraError("The camera preview could not be opened. Please try again or upload an image.");
        return;
      }
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      setCameraActive(true);
    } catch (error) {
      if (cameraRequestId !== cameraRequestRef.current) return;
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      setCameraError(
        error?.name === "NotAllowedError"
          ? "Camera access was blocked. Allow camera access in your browser, or upload a receipt image."
          : error?.name === "NotFoundError"
          ? "No camera was found. Connect a camera or upload a receipt image."
          : `The camera could not start${error?.message ? `: ${error.message}` : ". Please try again."}`
      );
    }
  };

  const captureReceipt = async () => {
    const video = videoRef.current;
    if (!video || video.readyState < 2) {
      setCameraError("The camera is still starting. Wait a moment, then capture the receipt.");
      return;
    }

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    if (!context) {
      setCameraError("The receipt image could not be captured. Please try again.");
      return;
    }
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.94));
    if (!blob) {
      setCameraError("The receipt image could not be captured. Please try again.");
      return;
    }

    stopCamera();
    setCameraError("");
    analyzeFile(new File([blob], "receipt-capture.jpg", { type: "image/jpeg" }));
  };

  const applySimulation = async (variant) => {
    if (!analysis || !previewUrl) return;
    summaryReturnFocusRef.current = document.activeElement;
    setLoading(true);
    setScanError("");
    setShowSummaryModal(false);
    try {
      if (variant === "original") {
        setCurrentEla(analysis.ela);
        setSimulationPreview("");
        setSimulation("original");
        const assessment = assessRisk({
          ela: analysis.ela,
          metadata: analysis.metadata,
          duplicate: analysis.duplicate,
          simulation: "original",
          receiptAudit
        });
        setVerificationSummary(createVerificationSummary({
          ela: analysis.ela,
          metadata: analysis.metadata,
          duplicate: analysis.duplicate,
          receiptAudit,
          riskScore: assessment.riskScore
        }));
        setShowSummaryModal(true);
        return;
      }

      const modifiedCanvas = await createForgeryVariant(previewUrl, variant);
      const ela = await analyzeElaSource(modifiedCanvas);
      const dataUrl = modifiedCanvas.toDataURL("image/jpeg", 0.96);
      const assessment = assessRisk({
        ela,
        metadata: analysis.metadata,
        duplicate: analysis.duplicate,
        simulation: variant,
        receiptAudit
      });
      setSimulationPreview(dataUrl);
      setCurrentEla(ela);
      setSimulation(variant);
      setVerificationSummary(createVerificationSummary({
        ela,
        metadata: analysis.metadata,
        duplicate: analysis.duplicate,
        receiptAudit,
        riskScore: assessment.riskScore,
        simulation: variant
      }));
      setShowSummaryModal(true);
    } catch (error) {
      setScanError(`Forgery simulation could not complete: ${error.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleClearVault = () => {
    if (!window.confirm("Clear all locally stored receipt hashes? Receipt images are not stored.")) return;
    try {
      const clearResult = clearDuplicateVault();
      setAnalysis((current) => current ? {
        ...current,
        duplicate: {
          isDuplicate: false,
          similarityPercent: 0,
          previousTimestamp: null,
          vaultSize: 0
        }
      } : current);
      setVaultNotice(clearResult.storageAvailable
        ? "Local duplicate vault cleared."
        : clearResult.error);
    } catch (error) {
      setScanError(`The local duplicate vault could not be cleared: ${error.message}`);
    }
  };

  const closeScanResultModal = () => {
    setScanResultModal(null);
    window.requestAnimationFrame(() => {
      const returnTarget = resultModalReturnFocusRef.current;
      const returnTargetInClosedScanner = returnTarget?.closest(".scanner-modal-backdrop")
        && !returnTarget.closest(".scanner-modal-backdrop").classList.contains("is-open");
      if (returnTarget?.isConnected
        && returnTarget.getClientRects().length > 0
        && !returnTarget.disabled
        && !returnTargetInClosedScanner) {
        returnTarget.focus();
      } else {
        (resultsRef.current || document.getElementById("page-title"))?.focus();
      }
    });
  };

  const handleTreatDuplicateAsNew = () => {
    if (!analysis?.pHash) {
      setScanError("This scan has no perceptual hash to remove from the duplicate vault.");
      return;
    }

    const clearResult = removeDuplicateHistory(analysis.pHash);
    setAnalysis((current) => current ? {
      ...current,
      duplicate: {
        ...current.duplicate,
        isDuplicate: false,
        similarityPercent: 0,
        previousTimestamp: null,
        previousPHash: null,
        attemptNumber: 1,
        vaultSize: clearResult.vaultSize,
        storageAvailable: clearResult.storageAvailable,
        storageError: clearResult.error || null
      }
    } : current);
    setVaultNotice(clearResult.error || `Removed ${clearResult.removedCount} matching receipt hash${clearResult.removedCount === 1 ? "" : "es"} from this browser.`);
    closeSummaryModal();
  };

  const closeSummaryModal = () => {
    setShowSummaryModal(false);
    window.requestAnimationFrame(() => {
      const returnTarget = summaryReturnFocusRef.current;
      if (returnTarget?.isConnected && returnTarget.getClientRects().length > 0 && !returnTarget.disabled) {
        returnTarget.focus();
      } else {
        (resultsRef.current || document.getElementById("page-title"))?.focus();
      }
    });
  };

  useEffect(() => {
    if (!showSummaryModal) return undefined;
    summaryCloseRef.current?.focus();
    const handleSummaryKeyDown = (event) => {
      if (event.key === "Escape" || event.key === "Enter") {
        event.preventDefault();
        closeSummaryModal();
        return;
      }
      if (event.key === "Tab") {
        const dialog = document.getElementById("verification-summary-dialog");
        const controls = dialog?.querySelectorAll("button:not([disabled])");
        if (!controls?.length) return;
        const first = controls[0];
        const last = controls[controls.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", handleSummaryKeyDown);
    return () => window.removeEventListener("keydown", handleSummaryKeyDown);
  }, [showSummaryModal]);

  useEffect(() => {
    if (!scanResultModal) return undefined;
    resultModalPrimaryRef.current?.focus();
    const handleKeyDown = (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeScanResultModal();
        return;
      }
      if (event.key === "Enter" && !(event.target instanceof Element && event.target.closest("button"))) {
        event.preventDefault();
        closeScanResultModal();
        return;
      }
      if (event.key === "Tab") {
        const dialog = document.getElementById("scan-result-dialog");
        const controls = dialog?.querySelectorAll("button:not([disabled])");
        if (!controls?.length) return;
        const first = controls[0];
        const last = controls[controls.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [scanResultModal]);

  const riskAssessment = analysis
    ? assessRisk({
        ela: currentEla || analysis.ela,
        metadata: analysis.metadata,
        duplicate: analysis.duplicate,
        simulation,
        receiptAudit
      })
    : null;
  const batchComplete = batchTotal > 0 && batchResults.length === batchTotal;
  const batchRiskScore = Math.max(0, ...batchResults.map((item) => item.assessment?.riskScore ?? 0));
  const hasCompletedScan = Boolean(analysis || demoResult) || (batchComplete && batchResults.some((item) => item.assessment));
  const riskScore = riskAssessment?.riskScore ?? demoResult?.risk_score ?? (batchComplete ? batchRiskScore : 0);
  const riskPct = (Math.floor(riskScore * 1000) / 10).toFixed(1);
  const isDuplicateClaim = Boolean(analysis?.duplicate?.isDuplicate || demoResult?.duplicate?.is_duplicate);
  const decision = hasCompletedScan ? verdictForRisk(riskScore, isDuplicateClaim) : "";
  const themeState = hasCompletedScan
    ? riskScore >= HIGH_RISK_THRESHOLD ? "red" : "green"
    : "gold";
  const drivers = riskAssessment?.drivers || demoResult?.shap_top.map((driver) => ({
    feature: driver.feature.replaceAll("_", " "),
    impact: driver.impact
  })) || [];
  const visibleImage = simulation === "original" ? previewUrl : simulationPreview;
  const statusText = loading
    ? "ANALYZING LOCALLY"
    : themeState === "green"
    ? "VERIFIED AUTHENTIC"
    : themeState === "red"
    ? "ANOMALY DETECTED"
    : "AWAITING SCAN";
  const resultModalTheme = scanResultModal?.kind === "clean"
    ? "green"
    : scanResultModal?.kind === "error" ? "gold" : "red";
  const resultModalRiskLabel = scanResultModal?.riskScore === null
    ? "Scan unavailable"
    : `${Math.round((scanResultModal?.riskScore || 0) * 100)}% ${
        (scanResultModal?.riskScore || 0) < 0.2
          ? "Low Risk"
          : (scanResultModal?.riskScore || 0) < HIGH_RISK_THRESHOLD ? "Moderate Risk" : "High Risk"
      }`;

  return (
    <div className="app-shell" data-theme-state={themeState}>
      <header className="topbar">
        <a className="brand" href="/" aria-label="ForgeShield home">
          <svg className="brand-emblem" viewBox="0 0 64 64" role="img" aria-label="ForgeShield emblem">
            <defs>
              <linearGradient id="forge-gold" x1="5%" y1="8%" x2="95%" y2="92%">
                <stop offset="0%" style={{ stopColor: "var(--accent-primary)" }} />
                <stop offset="48%" style={{ stopColor: "var(--accent-metal)" }} />
                <stop offset="100%" style={{ stopColor: "var(--accent-deep)" }} />
              </linearGradient>
              <linearGradient id="forge-metal" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#ffffff" stopOpacity=".72" />
                <stop offset="50%" style={{ stopColor: "var(--accent-bright)" }} stopOpacity=".72" />
                <stop offset="100%" stopColor="#17120a" stopOpacity=".92" />
              </linearGradient>
            </defs>
            <path
              className="emblem-glow"
              d="M32 3 55 12v17c0 14.4-9.4 25.8-23 32C18.4 54.8 9 43.4 9 29V12L32 3Z"
              fill="url(#forge-gold)"
            />
            <path
              d="M32 8.5 50 15v14c0 11.4-7.1 20.7-18 26-10.9-5.3-18-14.6-18-26V15l18-6.5Z"
              fill="#090b0f"
              stroke="url(#forge-metal)"
              strokeWidth="1.3"
            />
            <path d="m32 15 13 8-13 22-13-22 13-8Z" fill="url(#forge-gold)" />
            <path d="m32 15 0 30 13-22-13-8Z" fill="#fff3c4" fillOpacity=".42" />
            <path d="m19 23 13 8 13-8M25.5 34h13" fill="none" stroke="#fff7df" strokeOpacity=".78" strokeWidth="1.15" />
            <path d="m13 14 5-2M51 14l-5-2M32 5v4" fill="none" stroke="var(--accent-bright)" strokeLinecap="round" strokeWidth="1.3" />
          </svg>
          <span className="brand-copy">
            <strong>FORGE<span>SHIELD</span></strong>
            <small>RECEIPT FORENSICS</small>
          </span>
        </a>
        <div className="topbar-tools">
          <div className={`status-pill status-${themeState}${loading ? " is-loading" : ""}`} role="status">
            <span className="status-dot" />
            {statusText}
          </div>
          <button className="reset-button" type="button" onClick={resetWorkspace}>Reset / New Scan</button>
        </div>
      </header>

      <main>
        <section className="scanner-layout" aria-labelledby="page-title">
          <div className="intro-panel">
            <div className="eyebrow"><span /> RECEIPT AUTHENTICITY CHECK</div>
            <h1 id="page-title" tabIndex="-1">Every receipt<br /><span>leaves a signal.</span></h1>
            <p className="intro-copy">
              Reveal the details behind every receipt with a private, pixel-level forensic scan.
            </p>

            <div className="scan-points">
              <div><span className="point-check">✓</span><span>Canvas-based <TermHint description="Error Level Analysis compares image-compression patterns to highlight areas worth reviewing. It is an indicator, not proof of editing.">ELA</TermHint> heatmap</span></div>
              <div><span className="point-check">✓</span><span>Metadata &amp; <TermHint description="SHA-256 creates a unique digital fingerprint of this exact file.">SHA-256</TermHint> fingerprint</span></div>
              <div><span className="point-check">✓</span><span>Local <TermHint description="A perceptual hash is a visual fingerprint used to find similar-looking receipts, even when file bytes differ.">pHash</TermHint> duplicate vault</span></div>
            </div>

            <div className="privacy-note">
              <span className="privacy-icon" aria-hidden="true">⌑</span>
              <span><strong>Zero-Upload Local Privacy Shield</strong><br />Images stay in this browser; only pHash and scan time are vaulted.</span>
            </div>
          </div>

          <div className="entry-cards" aria-label="Choose how to scan">
            <article className="entry-card entry-upload-card">
              <div className="entry-card-top">
                <span className="entry-icon upload-entry-icon" aria-hidden="true">
                  <svg viewBox="0 0 32 32"><path d="M16 21V5m0 0-6 6m6-6 6 6M6 19v7h20v-7" /></svg>
                </span>
                <span className="entry-index">01 / IMPORT</span>
              </div>
              <div className="entry-card-copy">
                <h2>Upload receipt images</h2>
                <p>Choose a receipt or audit a whole batch. Your files stay on this device.</p>
              </div>
              <button className="entry-button entry-upload-button" type="button" onClick={openUploadModal} disabled={loading}>
                <span>Select image files</span><span aria-hidden="true">↗</span>
              </button>
              <QuickTestBar quickSampleId={quickSampleId} loading={loading} onRun={runQuickSample} />
              <small>JPG · PNG · WEBP · MULTI-SELECT</small>
            </article>

            <article className="entry-card entry-camera-card">
              <div className="entry-card-top">
                <span className="entry-icon camera-entry-icon" aria-hidden="true">
                  <svg viewBox="0 0 32 32"><path d="M5 10h5l2-3h8l2 3h5v15H5V10Zm11 3a5 5 0 1 0 0 10 5 5 0 0 0 0-10Z" /></svg>
                </span>
                <span className="entry-index">02 / LIVE SCAN</span>
              </div>
              <div className="entry-card-copy">
                <h2>Scan with camera</h2>
                <p>Frame a receipt in real time, then capture it for an instant local analysis.</p>
              </div>
              <button className="entry-button entry-camera-button" type="button" onClick={openCameraModal} disabled={loading}>
                <span>Open camera scanner</span><span aria-hidden="true">↗</span>
              </button>
              <small>CAMERA ACCESS REQUIRED · NOTHING UPLOADED</small>
            </article>
          </div>
        </section>

        {showFeatureTour && (
          <section className="feature-tour" aria-labelledby="feature-tour-title">
            <header className="feature-tour-heading">
              <div>
                <span className="panel-kicker">PRIVATE BY DESIGN</span>
                <h2 id="feature-tour-title">How ForgeShield Protects You</h2>
              </div>
              <button type="button" className="tour-dismiss" onClick={() => setShowFeatureTour(false)} aria-label="Dismiss feature guide">×</button>
            </header>
            <ol className="feature-tour-steps">
              <li><span>01</span><strong>Drop a receipt</strong><small>Choose an image or capture one with your camera.</small></li>
              <li><span>02</span><strong>Your browser inspects it</strong><small>Pixels, receipt math, metadata, and local history are checked on this device.</small></li>
              <li><span>03</span><strong>Download your audit certificate</strong><small>Keep a readable summary of the scan and its risk indicators.</small></li>
            </ol>
          </section>
        )}

        <div
          className={`scanner-modal-backdrop${scannerMode ? " is-open" : ""}`}
          inert={!scannerMode}
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) closeScannerModal();
          }}
        >
          <section
            className="scanner-modal"
            role="dialog"
            aria-modal={scannerMode ? "true" : undefined}
            aria-labelledby="scanner-modal-title"
          >
            <div className="scanner-modal-heading">
              <div>
                <span className="panel-kicker">{scannerMode === "camera" ? "LIVE CAPTURE" : "PRIVATE IMAGE INTAKE"}</span>
                <h2 id="scanner-modal-title">{scannerMode === "camera" ? "Scan a receipt" : "Upload receipt images"}</h2>
                <p>{scannerMode === "camera" ? "Align the receipt in the frame and capture when ready." : "Drop images into the frame or select files to start your audit."}</p>
              </div>
              <button ref={modalCloseRef} className="modal-close" type="button" onClick={closeScannerModal} aria-label="Close scanner">×</button>
            </div>

            <section className="scanner-card" aria-label="Receipt scanner">
              <div className="scanner-card-head">
                <div>
                  <span className="panel-kicker">FORGESHIELD VISION</span>
                  <h2>{scannerMode === "camera" ? "Optical receipt scanner" : "Receipt image intake"}</h2>
                </div>
                <span className={`camera-state ${cameraActive ? "is-live" : ""}`}>
                  <span /> {cameraActive ? "CAMERA LIVE" : loading ? "ANALYZING LOCALLY" : "READY TO SCAN"}
                </span>
              </div>

              <div
                className={`camera-view ${cameraActive ? "camera-on" : ""} ${isDragging ? "drag-active" : ""}`}
                role={scannerMode === "upload" ? "button" : undefined}
                tabIndex={scannerMode === "upload" ? 0 : undefined}
                aria-label={scannerMode === "upload" ? "Choose or drop receipt images" : undefined}
                onClick={scannerMode === "upload" ? openFilePicker : undefined}
                onKeyDown={scannerMode === "upload" ? handleDropzoneKeyDown : undefined}
                onDragEnter={(event) => {
                  event.preventDefault();
                  setIsDragging(true);
                }}
                onDragOver={(event) => {
                  event.preventDefault();
                  event.dataTransfer.dropEffect = "copy";
                  setIsDragging(true);
                }}
                onDragLeave={(event) => {
                  if (!event.currentTarget.contains(event.relatedTarget)) setIsDragging(false);
                }}
                onDrop={handleDrop}
              >
                <video ref={videoRef} className="camera-video" autoPlay muted playsInline />
                {!cameraActive && previewUrl && (
                  <img className="scanner-preview-image" src={previewUrl} alt="Selected receipt preview" />
                )}
                {!cameraActive && !previewUrl && (
                  <div className="camera-placeholder">
                    <div className="receipt-mark" aria-hidden="true">
                      <span /><span /><span /><b />
                    </div>
                    <strong>{scannerMode === "camera" ? cameraError ? "Camera is unavailable" : "Preparing live camera" : "Drop receipt images here"}</strong>
                    <span>{scannerMode === "camera" ? "Allow camera access to continue" : "One image or a multi-receipt batch"}</span>
                  </div>
                )}
                <div className="scan-frame" aria-hidden="true">
                  <i className="corner top-left" /><i className="corner top-right" />
                  <i className="corner bottom-left" /><i className="corner bottom-right" />
                  {cameraActive && <span className="scan-line" />}
                </div>
                <div className="view-label"><span /> {cameraActive ? "LIVE CAMERA VIEW" : previewUrl ? "RECEIPT PREVIEW" : scannerMode === "upload" ? "DROP ZONE READY" : "CAMERA STANDBY"}</div>
                {isDragging && (
                  <div className="drop-overlay">
                    <strong>Drop receipt images to scan</strong>
                    <span>One image or a multi-receipt batch</span>
                  </div>
                )}
              </div>

              {cameraError && <p className="camera-error" role="alert">{cameraError}</p>}
              {scanError && !scannerMode && <p className="forensic-error" role="alert">{scanError}</p>}

              <div className="scanner-actions">
                {scannerMode === "camera" ? (
                  cameraActive ? (
                    <button className="primary-button" type="button" onClick={captureReceipt} disabled={loading}>
                      <span className="shutter-icon" aria-hidden="true" />
                      Capture &amp; analyze
                    </button>
                  ) : (
                    <button className="primary-button" type="button" onClick={() => void startCamera()} disabled={loading}>
                      <span className="camera-icon" aria-hidden="true">◎</span>
                      Try camera again
                    </button>
                  )
                ) : (
                  <button className="primary-button" type="button" onClick={openFilePicker} disabled={loading}>
                    <span aria-hidden="true">↑</span>
                    Choose receipt images
                  </button>
                )}
                {scannerMode === "camera" && (
                  <button className="text-button" type="button" onClick={openUploadModal} disabled={loading}>Use file upload instead</button>
                )}
                {scannerMode === "upload" && <span className="action-divider">or drop images into the frame</span>}
                <input ref={fileInputRef} type="file" accept="image/*" multiple hidden onChange={handleUpload} disabled={loading} />
              </div>
              {scannerMode === "upload" && (
                <QuickTestBar className="modal-quick-tests" quickSampleId={quickSampleId} loading={loading} onRun={runQuickSample} />
              )}
              <p className="format-hint">PNG, JPG, or WEBP · Processed only in this browser</p>
            </section>
          </section>
        </div>

        <div
          className={`verification-summary-backdrop${showSummaryModal && verificationSummary ? " is-open" : ""}`}
          inert={!showSummaryModal}
          onClick={(event) => {
            if (event.target === event.currentTarget && showSummaryModal) closeSummaryModal();
          }}
        >
          {showSummaryModal && verificationSummary && (
            <section
              id="verification-summary-dialog"
              className={`verification-summary-dialog verification-summary-dialog--${verificationSummary.isHighRisk ? "red" : "green"}`}
              role="dialog"
              aria-modal="true"
              aria-labelledby="verification-summary-title"
              tabIndex="-1"
            >
              <div className="verification-summary-heading">
                <span className="verification-summary-icon" aria-hidden="true">
                  {verificationSummary.isHighRisk ? "!" : "✓"}
                </span>
                <div>
                  <span className="verification-summary-status">
                    {verificationSummary.isHighRisk ? "HIGH RISK / ISSUE DETECTED" : "VERIFIED AUTHENTIC"}
                  </span>
                  <h2 id="verification-summary-title">Verification Summary</h2>
                  <p title={verificationSummary.fileName}>{verificationSummary.fileName}</p>
                </div>
                <span className="verification-summary-risk">
                  {(verificationSummary.riskScore * 100).toFixed(1)}% Risk
                </span>
              </div>

              <div className="verification-summary-grid">
                <div><span>ELA Anomaly Score</span><strong>{verificationSummary.elaScore}</strong></div>
                <div><span>Pixel Area Flagged</span><strong>{verificationSummary.pixelArea}</strong></div>
                <div><span>Mean RGB Difference</span><strong>{verificationSummary.meanDifference}</strong></div>
                <div><span>Metadata / Editor Signatures</span><strong>{verificationSummary.metadataStatus}</strong></div>
                <div className="verification-summary-grid-wide"><span>Duplicate Vault Status</span><strong>{verificationSummary.duplicateStatus}</strong></div>
              </div>

              {verificationSummary.isHighRisk && verificationSummary.issues.length > 0 && (
                <div className="verification-summary-issues" role="status">
                  <strong>Issues Detected</strong>
                  <ul>
                    {verificationSummary.issues.map((issue) => <li key={issue}>{issue}</li>)}
                  </ul>
                </div>
              )}

              <div className="verification-summary-actions">
                <button ref={summaryCloseRef} type="button" onClick={closeSummaryModal}>Close</button>
                {verificationSummary.isDuplicate && (
                  <button className="verification-summary-secondary" type="button" onClick={handleTreatDuplicateAsNew}>
                    Clear History &amp; Treat as New
                  </button>
                )}
              </div>
            </section>
          )}
        </div>

        <div
          className={`scan-result-backdrop${scanResultModal ? " is-open" : ""}`}
          inert={!scanResultModal}
          onClick={(event) => {
            if (event.target === event.currentTarget && scanResultModal) closeScanResultModal();
          }}
        >
          {scanResultModal && (
            <section
              id="scan-result-dialog"
              className={`scan-result-dialog scan-result-dialog--${resultModalTheme}`}
              role="dialog"
              aria-modal="true"
              aria-labelledby="scan-result-title"
              aria-describedby="scan-result-description"
              tabIndex="-1"
            >
              <span className="scan-result-icon" aria-hidden="true">
                {scanResultModal.kind === "clean" ? (
                  <svg viewBox="0 0 32 32"><path d="m8 16 5 5L24 10" /><path d="M16 3 27 7v8c0 7-4.5 11.5-11 14-6.5-2.5-11-7-11-14V7l11-4Z" /></svg>
                ) : scanResultModal.kind === "duplicate" ? (
                  <svg viewBox="0 0 32 32"><path d="M12 12h14v16H12z" /><path d="M20 12V6H6v16h6" /><path d="M16 17h6M16 21h6" /></svg>
                ) : scanResultModal.kind === "error" ? (
                  <svg viewBox="0 0 32 32"><path d="M16 4 29 27H3L16 4Z" /><path d="M16 12v7M16 23h.01" /></svg>
                ) : (
                  <svg viewBox="0 0 32 32"><path d="M16 4 29 27H3L16 4Z" /><path d="M16 12v7M16 23h.01" /></svg>
                )}
              </span>

              <span className="scan-result-status">
                {scanResultModal.kind === "clean"
                  ? "VERIFIED · LOW RISK"
                  : scanResultModal.kind === "duplicate"
                    ? "DUPLICATE CLAIM"
                    : scanResultModal.kind === "error" ? "SCAN INCOMPLETE" : "REVIEW REQUIRED"}
              </span>
              <h2 id="scan-result-title">
                {scanResultModal.kind === "clean"
                  ? "Receipt Verified Authentic"
                  : scanResultModal.kind === "duplicate"
                    ? "Duplicate Receipt Detected!"
                    : scanResultModal.kind === "error"
                      ? "Scan Could Not Be Completed"
                      : "Tampering Anomaly Detected"}
              </h2>
              <span className="scan-result-risk">{resultModalRiskLabel}</span>

              {scanResultModal.kind === "duplicate" ? (
                <>
                  <p className="scan-result-attempt">
                    Attempt #{scanResultModal.duplicate.attemptNumber || 2} — Already Scanned in This Browser
                  </p>
                  <div className="scan-result-match">
                    <p><strong>Previous scan:</strong> {formatExactTimestamp(scanResultModal.duplicate.previousTimestamp)}</p>
                    <p><strong>Matching pHash:</strong> <code>{scanResultModal.duplicate.previousPHash || scanResultModal.pHash || "Unavailable"}</code></p>
                  </div>
                  <p id="scan-result-description">
                    This exact receipt image was already submitted earlier. Submitting the same receipt twice increases the risk score to prevent duplicate expense claims.
                  </p>
                </>
              ) : scanResultModal.kind === "clean" ? (
                <p id="scan-result-description">
                  No pixel tampering, editing software traces, or duplicate submissions were found on this receipt.
                </p>
              ) : scanResultModal.kind === "error" ? (
                <p id="scan-result-description">{scanResultModal.error}</p>
              ) : (
                <p id="scan-result-description">{getTamperExplanation(analysis, receiptAudit)}</p>
              )}

              <div className="scan-result-actions">
                <button
                  ref={resultModalPrimaryRef}
                  className="scan-result-primary"
                  type="button"
                  onClick={() => {
                    if (scanResultModal.kind === "tamper") {
                      setPreviewMode("split");
                      setSplitPosition(50);
                    }
                    closeScanResultModal();
                  }}
                >
                  {scanResultModal.kind === "clean"
                    ? "OK, View Full Report"
                    : scanResultModal.kind === "duplicate"
                      ? "OK, Got It"
                      : scanResultModal.kind === "error" ? "OK, Close" : "OK, Inspect Heatmap"}
                </button>
                {scanResultModal.kind === "duplicate" && (
                  <button className="scan-result-secondary" type="button" onClick={handleTreatDuplicateAsNew}>
                    Clear History &amp; Treat as New
                  </button>
                )}
              </div>
            </section>
          )}
        </div>

        <section className="trust-strip" aria-label="Analysis layers">
          <div className="trust-heading"><span className="pulse-dot" /> ONE SCAN, MULTIPLE CHECKS</div>
          <div className="trust-item"><span>01</span> <TermHint description="Error Level Analysis compares image-compression patterns to highlight areas worth reviewing.">ELA</TermHint> heatmap</div>
          <div className="trust-item"><span>02</span> <TermHint description="SHA-256 creates a unique digital fingerprint of this exact file.">SHA-256</TermHint> fingerprint</div>
          <div className="trust-item"><span>03</span> Metadata sniff</div>
          <div className="trust-item"><span>04</span> Duplicate vault</div>
        </section>

        {loading && (
          <div className="analyzing-status" role="status">
            <span className="loading-ring" />
            <div>
              <strong>Analyzing locally</strong>
              <span>Pixels, receipt text, metadata, and duplicate signals stay on this device.</span>
              {ocrProgress !== null && <small>Receipt text scan · {ocrProgress}%</small>}
            </div>
          </div>
        )}

        {scanError && <p className="forensic-error" role="alert">{scanError}</p>}

        {(batchTotal > 0 || batchResults.length > 0) && (
          <section className="batch-panel" aria-live="polite" ref={analysis || demoResult ? null : resultsRef}>
            <div className="batch-header">
              <div>
                <span className="panel-kicker">MULTI-RECEIPT REVIEW</span>
                <h2>Batch Audit Summary</h2>
                <p>{batchResults.length} of {batchTotal} receipt{batchTotal === 1 ? "" : "s"} analyzed locally · {batchResults.filter((item) => item.flagged).length} flagged</p>
              </div>
              <button className="certificate-button csv-button" type="button" onClick={handleDownloadCsv} disabled={!batchResults.length}>
                Download CSV Report
              </button>
            </div>
            <div className="batch-table-wrap">
              <table className="batch-table">
                <thead>
                  <tr>
                    <th>File Name</th>
                    <th>Risk Score</th>
                    <th>ELA Score</th>
                    <th>Math Check</th>
                    <th>Metadata Flag</th>
                    <th>Duplicate Status</th>
                    <th>Verdicts</th>
                  </tr>
                </thead>
                <tbody>
                  {batchResults.map((item, index) => (
                    <tr key={`${item.fileName}-${index}`} className={item.flagged ? "batch-flagged" : ""}>
                      <td title={item.fileName}>{item.fileName}</td>
                      <td>{item.assessment ? `${(item.assessment.riskScore * 100).toFixed(1)}%` : "—"}</td>
                      <td>{item.report ? `${(item.report.ela.elaConfidence * 100).toFixed(1)}%` : "—"}</td>
                      <td>{item.receiptAudit?.math?.matches === false ? "Mismatch" : item.receiptAudit?.math?.matches === true ? "Consistent" : "Not verified"}</td>
                      <td>{item.metadataFlag}</td>
                      <td>{item.duplicateStatus}</td>
                      <td>
                        <span>{item.verdict}</span>
                        {item.report && (
                          <button
                            className="row-certificate-button"
                            type="button"
                            onClick={() => handleCertificateDownload(item.report, item.assessment, null)}
                          >
                            Certificate PNG
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {!batchResults.length && loading && <p className="batch-progress">Preparing receipt analysis…</p>}
          </section>
        )}

        {(analysis || demoResult) && (
          <section className="result-panel" aria-live="polite" ref={resultsRef} tabIndex="-1">
            <div className="result-header">
              <div>
                <span className="panel-kicker">{analysis ? "LOCAL FORENSIC REPORT" : "STANDALONE DEMO RESULT"}</span>
                <h2>{decision}</h2>
                <span className="heuristic-note">Heuristic indicators only — ELA cannot prove manipulation by itself.</span>
              </div>
              <div className="risk-score" style={{ "--risk-pct": `${riskPct}%` }}>
                <strong>{riskPct}<small>%</small></strong><span>RISK INDICATOR</span>
              </div>
            </div>
            <button
              className="certificate-button result-certificate-button"
              type="button"
              onClick={() => handleCertificateDownload(analysis, riskAssessment, demoResult)}
            >
              Download Audit Certificate
            </button>
            <div className="risk-meter" aria-label={`Risk indicator ${riskPct}%`}>
              <span style={{ width: `${riskPct}%` }} />
            </div>

            {analysis && (
              <>
                <div className="local-privacy-badge"><span>✓</span> ZERO-UPLOAD LOCAL PRIVACY SHIELD <small>100% in-browser analysis</small></div>

                <div className="forensic-preview">
                  <div className="preview-heading">
                    <div><span className="panel-kicker">ACTIVE RECEIPT</span><strong>{simulation === "original" ? "Original receipt" : simulation === "digit" ? "Digit tamper simulation" : "Font splice simulation"}</strong></div>
                    <span>{analysis.metadata.width} × {analysis.metadata.height}</span>
                  </div>
                  <div className={`receipt-image-stage comparison-stage comparison-${previewMode}`}>
                    <img className="receipt-image" src={visibleImage} alt="Receipt under local forensic analysis" />
                    {currentEla && (
                      <img
                        className="ela-overlay"
                        src={currentEla.heatmapDataUrl}
                        alt="ELA heatmap overlay"
                        style={{
                          opacity: previewMode === "split" ? 1 : heatmapOpacity,
                          clipPath: previewMode === "split" ? `inset(0 0 0 ${splitPosition}%)` : undefined
                        }}
                      />
                    )}
                    {previewMode === "split" ? (
                      <>
                        <span className="curtain-label curtain-label-original">Original Photo</span>
                        <span className="curtain-label curtain-label-heatmap"><TermHint description="Error Level Analysis compares image-compression patterns to highlight areas worth reviewing.">ELA</TermHint> Pixel Heatmap</span>
                        <span className="curtain-divider" style={{ left: `${splitPosition}%` }} />
                        <span className="curtain-handle" style={{ left: `${splitPosition}%` }} aria-hidden="true">↔</span>
                        <input
                          className="curtain-range"
                          type="range"
                          min="0"
                          max="100"
                          value={splitPosition}
                          onChange={(event) => setSplitPosition(Number(event.target.value))}
                          aria-label="Drag to compare the original photo with the ELA pixel heatmap"
                          aria-valuetext={`${splitPosition}% original photo, ${100 - splitPosition}% heatmap`}
                        />
                      </>
                    ) : (
                      <span className="heatmap-label">ELA BLEND · {Math.round(heatmapOpacity * 100)}%</span>
                    )}
                  </div>
                  <div className="preview-mode-toggle" role="group" aria-label="Forensic comparison mode">
                    <button className={previewMode === "split" ? "selected" : ""} type="button" onClick={() => setPreviewMode("split")}>Split View</button>
                    <button className={previewMode === "overlay" ? "selected" : ""} type="button" onClick={() => setPreviewMode("overlay")}>Overlay Blend</button>
                  </div>
                  {previewMode === "split" && <p className="curtain-hint">Drag the center handle or use the arrow keys to compare both layers.</p>}
                  <div className="simulation-controls" role="group" aria-label="Receipt view and forgery simulations">
                    <button className={simulation === "original" ? "selected" : ""} type="button" onClick={() => applySimulation("original")} disabled={loading}>Original Receipt</button>
                    <button className={simulation === "digit" ? "selected" : ""} type="button" onClick={() => applySimulation("digit")} disabled={loading}>Simulate Digit Tamper ($42.50 → $92.50)</button>
                    <button className={simulation === "font" ? "selected" : ""} type="button" onClick={() => applySimulation("font")} disabled={loading}>Simulate Font Splice</button>
                  </div>
                  {previewMode === "overlay" && (
                    <label className="opacity-control">
                      <span>Heatmap opacity</span>
                      <input type="range" min="0" max="1" step="0.05" value={heatmapOpacity} onChange={(event) => setHeatmapOpacity(Number(event.target.value))} />
                      <strong>{Math.round(heatmapOpacity * 100)}%</strong>
                    </label>
                  )}
                </div>

                <div className="forensic-summary">
                  <article><span><TermHint description="Error Level Analysis compares image-compression patterns to highlight areas worth reviewing.">ELA</TermHint> ANOMALY SCORE</span><strong>{(((currentEla || analysis.ela).elaConfidence) * 100).toFixed(1)}%</strong></article>
                  <article><span>PIXEL AREA FLAGGED</span><strong>{((currentEla || analysis.ela).tamperAreaRatio * 100).toFixed(2)}%</strong></article>
                  <article><span>MEAN RGB DIFFERENCE</span><strong>{(currentEla || analysis.ela).meanDifference.toFixed(2)}</strong></article>
                  <article><span>LOCAL HASH VAULT</span><strong>{analysis.duplicate.vaultSize} scans</strong></article>
                </div>

                <div className="metadata-grid">
                  <article className="metadata-card">
                    <div className="section-title"><span>FILE METADATA</span></div>
                    <dl>
                      <div><dt>Dimensions</dt><dd>{analysis.metadata.width} × {analysis.metadata.height}px</dd></div>
                      <div><dt>MIME type</dt><dd>{analysis.metadata.mimeType}</dd></div>
                      <div><dt>File size</dt><dd>{formatBytes(analysis.metadata.sizeBytes)}</dd></div>
                      <div><dt>Last modified</dt><dd>{formatDate(analysis.metadata.lastModified)}</dd></div>
                    </dl>
                    {analysis.metadata.dimensionHint && <p className="metadata-hint">{analysis.metadata.dimensionHint} detected.</p>}
                  </article>

                  <article className="metadata-card fingerprint-card">
                    <div className="section-title"><span><TermHint description="SHA-256 creates a unique digital fingerprint of this exact file.">SHA-256</TermHint> FINGERPRINT</span></div>
                    <code>{analysis.sha256 || "Unavailable"}</code>
                    {analysis.fingerprintError && <p className="metadata-warning">SHA-256 unavailable: {analysis.fingerprintError}</p>}
                    <div className="phash-row"><span>64-bit <TermHint description="A perceptual hash is a visual fingerprint used to find similar-looking receipts, even when file bytes differ.">pHash</TermHint></span><code>{analysis.pHash || "Unavailable"}</code></div>
                  </article>

                  <article className="metadata-card signature-card">
                    <div className="section-title"><span>SOFTWARE / FORMAT SIGNATURES</span></div>
                    {analysis.metadata.signatures.length > 0 ? (
                      <div className="signature-list">
                        {analysis.metadata.signatures.map((signature) => <span key={signature}>{signature}</span>)}
                      </div>
                    ) : <p>No known editor or format markers found in the file bytes.</p>}
                    <small>Exif and JFIF are common image-format markers, not proof of editing.</small>
                    {analysis.metadata.signatureScanError && <p className="metadata-warning">Signature scan unavailable: {analysis.metadata.signatureScanError}</p>}
                  </article>

                  <article className={`metadata-card math-audit-card${receiptAudit?.math?.matches === false ? " math-audit-warning" : receiptAudit?.math?.matches === true ? " math-audit-passed" : ""}`}>
                    <div className="section-title">
                      <span>RECEIPT MATH &amp; TEXT CONSISTENCY</span>
                      <strong className="math-audit-status">
                        {receiptAudit?.math?.matches === false ? "MISMATCH" : receiptAudit?.math?.matches === true ? "CONSISTENT" : receiptAudit?.status === "unavailable" ? "OCR UNAVAILABLE" : "PARTIAL"}
                      </strong>
                    </div>
                    {receiptAudit?.status === "unavailable" ? (
                      <p>Text recognition is unavailable. Pixel analysis still ran locally; no math signal was added to the risk score. {receiptAudit.error}</p>
                    ) : receiptAudit?.status === "no-text" ? (
                      <p>No readable receipt text was detected, so arithmetic could not be verified.</p>
                    ) : receiptAudit ? (
                      <>
                        <div className="math-totals">
                          <span>Subtotal <strong>{formatReceiptAmount(receiptAudit, receiptAudit.math.subtotal)}</strong></span>
                          <span>Tax <strong>{formatReceiptAmount(receiptAudit, receiptAudit.math.tax)}</strong></span>
                          <span>Printed total <strong>{formatReceiptAmount(receiptAudit, receiptAudit.math.total)}</strong></span>
                        </div>
                        {receiptAudit.lineItems.length > 0 && (
                          <ul className="detected-line-items">
                            {receiptAudit.lineItems.slice(0, 4).map((item, index) => (
                              <li key={`${item.description}-${index}`}><span>{item.description}</span><strong>{formatReceiptAmount(receiptAudit, item.amount)}</strong></li>
                            ))}
                          </ul>
                        )}
                        <p className="math-audit-explanation">
                          {receiptAudit.math.subtotalAndTaxMatches === false
                            ? `${formatReceiptAmount(receiptAudit, receiptAudit.math.subtotal)} + ${formatReceiptAmount(receiptAudit, receiptAudit.math.tax)} does not equal the printed total.`
                            : receiptAudit.math.subtotalAndTaxMatches === true
                              ? "Subtotal plus tax matches the printed total."
                              : "A subtotal, tax, or total could not be read clearly enough to check the arithmetic."}
                          {receiptAudit.math.lineItemsMatch === false && " Detected line items also do not add up to the subtotal."}
                        </p>
                        {receiptAudit.dates.length > 0 && <small className="detected-date">Date found: {receiptAudit.dates[0]}</small>}
                      </>
                    ) : <p>Receipt text will be checked on this device.</p>}
                  </article>

                  <article className={`metadata-card duplicate-card ${analysis.duplicate.isDuplicate ? "duplicate-found" : ""}`}>
                    <div className="section-title"><span>BROWSER DUPLICATE VAULT</span></div>
                    {analysis.duplicate.isDuplicate ? (
                      <>
                        <strong className="duplicate-status">Possible duplicate · {analysis.duplicate.similarityPercent.toFixed(2)}% match</strong>
                        <p>Similar receipt previously scanned {formatDate(analysis.duplicate.previousTimestamp)}.</p>
                      </>
                    ) : analysis.duplicate.vaultCheckSkipped ? (
                      <p>This sample skips vault storage so you can test it repeatedly without changing your local history.</p>
                    ) : <p>No receipt with 90% or higher <TermHint description="A perceptual hash is a visual fingerprint used to find similar-looking receipts, even when file bytes differ.">pHash</TermHint> similarity was found in the local vault.</p>}
                    <p className="vault-caption">Only perceptual hashes and timestamps are stored; images never leave this browser.</p>
                    {analysis.duplicate.storageError && <p className="metadata-warning">{analysis.duplicate.storageError}</p>}
                    <button className="clear-vault-button" type="button" onClick={handleClearVault}>Clear Vault</button>
                    {vaultNotice && <small className="vault-notice" role="status">{vaultNotice}</small>}
                  </article>
                </div>

                {analysis.ela.error && <p className="metadata-warning">ELA heatmap unavailable: {analysis.ela.error}</p>}

                <div className="drivers-card">
                  <div className="section-title"><span>LIVE RISK DRIVERS</span><small>Recalculated for each sandbox view</small></div>
                  <div className="drivers-list">
                    {drivers.map((driver) => {
                      const impact = driver.impact;
                      const positive = impact >= 0;
                      return (
                        <div className="driver-row" key={driver.feature}>
                          <span>{driver.feature}</span>
                          <div className="driver-track"><i className={positive ? "driver-positive" : "driver-negative"} style={{ width: `${Math.min(100, Math.max(4, Math.abs(impact) * 100))}%` }} /></div>
                          <strong className={positive ? "impact-positive" : "impact-negative"}>{positive ? "+" : ""}{impact.toFixed(2)}</strong>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </>
            )}

            {demoResult && <p className="result-note">{demoResult.duplicate?.explanation}</p>}
          </section>
        )}

        <details className="sample-details">
          <summary>Explore a sample scan</summary>
          <div className="sample-list">
            {OFFLINE_SAMPLES.map((sample) => (
              <button
                type="button"
                key={sample.id}
                className={activeSampleId === sample.id ? "sample-active" : ""}
                onClick={() => runSample(sample.id)}
                disabled={loading}
              >
                <span className="sample-icon" aria-hidden="true">▤</span>
                <span><strong>{sample.title}</strong><small>{sample.subtitle}</small></span>
                <span className="sample-arrow" aria-hidden="true">↗</span>
              </button>
            ))}
          </div>
        </details>
      </main>

      <nav className="floating-scan-dock" aria-label="Receipt actions">
        <button className="dock-action dock-scan-action" type="button" onClick={openCameraModal} disabled={loading}>
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 8.5h3l1.5-2h7l1.5 2h3v10H4v-10Z" /><circle cx="12" cy="13.5" r="3.25" /></svg>
          <span>Scan receipt</span>
        </button>
        <button className="dock-action dock-upload-action" type="button" onClick={openUploadModal} disabled={loading}>
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 15V4m0 0L8 8m4-4 4 4M5 14v5h14v-5" /></svg>
          <span>Upload receipt</span>
        </button>
      </nav>

      <footer className="page-footer">
        <span>ForgeShield <span>·</span> Receipt authenticity, made clear.</span>
        <span>100% client-side · no image uploads</span>
      </footer>
    </div>
  );
}

export default App;
