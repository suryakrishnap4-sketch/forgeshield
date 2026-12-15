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
  downloadForensicCertificate
} from "./utils/forensics.js";
import "./App.css";

function scoreColor(val) {
  if (val >= 0.65) return "#ff765f";
  if (val >= 0.35) return "#f5b84b";
  return "#42d6c3";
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

function getMetadataFlag(metadata) {
  const flags = [...metadata.softwareMarkers];
  if (metadata.dimensionHint) flags.push("screenshot dimensions");
  return flags.length ? `Review: ${flags.join(", ")}` : "No known markers";
}

function App() {
  const [activeSampleId, setActiveSampleId] = useState("");
  const [analysis, setAnalysis] = useState(null);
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
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const previewUrlRef = useRef("");
  const requestIdRef = useRef(0);

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
  }, []);

  const releasePreview = () => {
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = "";
    setPreviewUrl("");
    setSimulationPreview("");
  };

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraActive(false);
  };

  const runSample = (id) => {
    requestIdRef.current += 1;
    stopCamera();
    releasePreview();
    setAnalysis(null);
    setCurrentEla(null);
    setSimulation("original");
    setScanError("");
    setCameraError("");
    setVaultNotice("");
    setBatchResults([]);
    setBatchTotal(0);
    setActiveSampleId(id);
    setDemoResult(OFFLINE_RESULTS[id] || OFFLINE_RESULTS["demo-tamper"]);
  };

  const analyzeFile = async (file) => {
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    const objectUrl = URL.createObjectURL(file);
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = objectUrl;
    setPreviewUrl(objectUrl);
    setSimulationPreview("");
    setAnalysis(null);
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

    try {
      const report = await analyzeReceipt(file);
      if (requestId !== requestIdRef.current) return;
      setAnalysis(report);
      setCurrentEla(report.ela);
    } catch (error) {
      if (requestId !== requestIdRef.current) return;
      setScanError(`Local analysis could not complete: ${error.message}`);
      releasePreview();
    } finally {
      if (requestId === requestIdRef.current) setLoading(false);
    }
  };

  const analyzeBatch = async (files) => {
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    releasePreview();
    setAnalysis(null);
    setDemoResult(null);
    setCurrentEla(null);
    setSimulation("original");
    setActiveSampleId("");
    setScanError("");
    setCameraError("");
    setVaultNotice("");
    setBatchResults([]);
    setBatchTotal(files.length);
    setLoading(true);

    const rows = [];
    try {
      for (const file of files) {
        if (requestId !== requestIdRef.current) return;
        try {
          const report = await analyzeReceipt(file);
          const assessment = assessRisk({
            ela: report.ela,
            metadata: report.metadata,
            duplicate: report.duplicate,
            simulation: "original"
          });
          const metadataFlag = getMetadataFlag(report.metadata);
          rows.push({
            fileName: file.name || "Untitled receipt",
            report,
            assessment,
            metadataFlag,
            duplicateStatus: report.duplicate.isDuplicate
              ? `Duplicate · ${report.duplicate.similarityPercent.toFixed(2)}%`
              : "No match",
            verdict: assessment.decision,
            flagged: assessment.riskScore >= 0.35
              || report.duplicate.isDuplicate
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
      if (requestId === requestIdRef.current) setLoading(false);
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

  const handleDownloadCsv = () => {
    const headers = ["File Name", "Risk Score", "ELA Score", "Metadata Flag", "Duplicate Status", "Verdicts"];
    const escapeCell = (value) => `"${String(value).replaceAll("\"", "\"\"")}"`;
    const rows = batchResults.map((item) => [
      item.fileName,
      item.assessment ? `${(item.assessment.riskScore * 100).toFixed(2)}%` : "N/A",
      item.report ? `${(item.report.ela.elaConfidence * 100).toFixed(2)}%` : "N/A",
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
    setCameraError("");
    setScanError("");
    setDemoResult(null);
    setAnalysis(null);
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
    setLoading(true);
    setScanError("");
    try {
      if (variant === "original") {
        setCurrentEla(analysis.ela);
        setSimulationPreview("");
        setSimulation("original");
        return;
      }

      const modifiedCanvas = await createForgeryVariant(previewUrl, variant);
      const [ela, dataUrl] = await Promise.all([
        analyzeElaSource(modifiedCanvas),
        Promise.resolve(modifiedCanvas.toDataURL("image/jpeg", 0.96))
      ]);
      setSimulationPreview(dataUrl);
      setCurrentEla(ela);
      setSimulation(variant);
    } catch (error) {
      setScanError(`Forgery simulation could not complete: ${error.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleClearVault = () => {
    if (!window.confirm("Clear all locally stored receipt hashes? Receipt images are not stored.")) return;
    try {
      clearDuplicateVault();
      setAnalysis((current) => current ? {
        ...current,
        duplicate: {
          isDuplicate: false,
          similarityPercent: 0,
          previousTimestamp: null,
          vaultSize: 0
        }
      } : current);
      setVaultNotice("Local duplicate vault cleared.");
    } catch (error) {
      setScanError(`The local duplicate vault could not be cleared: ${error.message}`);
    }
  };

  const riskAssessment = analysis
    ? assessRisk({
        ela: currentEla || analysis.ela,
        metadata: analysis.metadata,
        duplicate: analysis.duplicate,
        simulation
      })
    : null;
  const riskScore = riskAssessment?.riskScore ?? demoResult?.risk_score ?? 0;
  const riskPct = Math.round(riskScore * 100);
  const decision = riskAssessment?.decision || demoResult?.decision || "";
  const drivers = riskAssessment?.drivers || demoResult?.shap_top.map((driver) => ({
    feature: driver.feature.replaceAll("_", " "),
    impact: driver.impact
  })) || [];
  const visibleImage = simulation === "original" ? previewUrl : simulationPreview;

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="ForgeShield home">
          <img src="/logo.png" alt="ForgeShield" />
          <span className="brand-divider" />
          <span className="brand-label">RECEIPT FORENSICS</span>
        </a>
        <div className="topbar-status">
          <span className="status-dot" />
          SECURE SCAN WORKSPACE
        </div>
      </header>

      <main>
        <section className="scanner-layout" aria-labelledby="page-title">
          <div className="intro-panel">
            <div className="eyebrow"><span /> RECEIPT AUTHENTICITY CHECK</div>
            <h1 id="page-title">Scan it.<br /><span>Know it’s real.</span></h1>
            <p className="intro-copy">
              Inspect receipt pixels, metadata, and duplicate signals privately in your browser.
            </p>

            <div className="scan-points">
              <div><span className="point-check">✓</span><span>Canvas-based ELA heatmap</span></div>
              <div><span className="point-check">✓</span><span>Metadata &amp; SHA-256 fingerprint</span></div>
              <div><span className="point-check">✓</span><span>Local perceptual duplicate vault</span></div>
            </div>

            <div className="privacy-note">
              <span className="privacy-icon" aria-hidden="true">⌑</span>
              <span><strong>Zero-Upload Local Privacy Shield</strong><br />Images stay in this browser; only pHash and scan time are vaulted.</span>
            </div>
          </div>

          <section className="scanner-card" aria-label="Receipt scanner">
            <div className="scanner-card-head">
              <div>
                <span className="panel-kicker">FORGESHIELD VISION</span>
                <h2>Receipt scanner</h2>
              </div>
              <span className={`camera-state ${cameraActive ? "is-live" : ""}`}>
                <span /> {cameraActive ? "CAMERA LIVE" : "READY TO SCAN"}
              </span>
            </div>

            <div
              className={`camera-view ${cameraActive ? "camera-on" : ""} ${isDragging ? "drag-active" : ""}`}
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
              {!cameraActive && (
                <div className="camera-placeholder">
                  <div className="receipt-mark" aria-hidden="true">
                    <span /><span /><span /><b />
                  </div>
                  <strong>Your scan starts here</strong>
                  <span>Position a receipt inside the frame</span>
                </div>
              )}
              <div className="scan-frame" aria-hidden="true">
                <i className="corner top-left" /><i className="corner top-right" />
                <i className="corner bottom-left" /><i className="corner bottom-right" />
                {cameraActive && <span className="scan-line" />}
              </div>
              <div className="view-label"><span /> LIVE CAMERA VIEW</div>
              {isDragging && (
                <div className="drop-overlay">
                  <strong>Drop receipt images to scan</strong>
                  <span>One image or a multi-receipt batch</span>
                </div>
              )}
            </div>

            {cameraError && <p className="camera-error" role="alert">{cameraError}</p>}

            <div className="scanner-actions">
              {cameraActive ? (
                <button className="primary-button" type="button" onClick={captureReceipt} disabled={loading}>
                  <span className="shutter-icon" aria-hidden="true" />
                  Capture &amp; analyze
                </button>
              ) : (
                <button className="primary-button" type="button" onClick={startCamera} disabled={loading}>
                  <span className="camera-icon" aria-hidden="true">◎</span>
                  {loading ? "Analyzing locally..." : "Start live scan"}
                </button>
              )}
              {cameraActive && (
                <button className="text-button" type="button" onClick={stopCamera}>Stop camera</button>
              )}
              <span className="action-divider">or</span>
              <label className="upload-button">
                <span aria-hidden="true">↑</span>
                Upload receipt
                <input type="file" accept="image/*" multiple onChange={handleUpload} disabled={loading} />
              </label>
            </div>
            <p className="format-hint">PNG, JPG, or WEBP · Processed only in this browser</p>
          </section>
        </section>

        <section className="trust-strip" aria-label="Analysis layers">
          <div className="trust-heading"><span className="pulse-dot" /> ONE SCAN, MULTIPLE CHECKS</div>
          <div className="trust-item"><span>01</span> ELA heatmap</div>
          <div className="trust-item"><span>02</span> SHA-256 fingerprint</div>
          <div className="trust-item"><span>03</span> Metadata sniff</div>
          <div className="trust-item"><span>04</span> Duplicate vault</div>
        </section>

        {loading && (
          <div className="analyzing-status" role="status">
            <span className="loading-ring" />
            <div><strong>Analyzing locally</strong><span>Pixels, metadata, fingerprint, and duplicate signals stay on this device.</span></div>
          </div>
        )}

        {scanError && <p className="forensic-error" role="alert">{scanError}</p>}

        {(batchTotal > 0 || batchResults.length > 0) && (
          <section className="batch-panel" aria-live="polite">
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
          <section className="result-panel" aria-live="polite">
            <div className="result-header">
              <div>
                <span className="panel-kicker">{analysis ? "LOCAL FORENSIC REPORT" : "STANDALONE DEMO RESULT"}</span>
                <h2>{decision}</h2>
                <span className="heuristic-note">Heuristic indicators only — ELA cannot prove manipulation by itself.</span>
              </div>
              <div className="risk-score" style={{ "--score-color": scoreColor(riskScore) }}>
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
              <span style={{ width: `${riskPct}%`, background: scoreColor(riskScore) }} />
            </div>

            {analysis && (
              <>
                <div className="local-privacy-badge"><span>✓</span> ZERO-UPLOAD LOCAL PRIVACY SHIELD <small>100% in-browser analysis</small></div>

                <div className="forensic-preview">
                  <div className="preview-heading">
                    <div><span className="panel-kicker">ACTIVE RECEIPT</span><strong>{simulation === "original" ? "Original receipt" : simulation === "digit" ? "Digit tamper simulation" : "Font splice simulation"}</strong></div>
                    <span>{analysis.metadata.width} × {analysis.metadata.height}</span>
                  </div>
                  <div className="receipt-image-stage">
                    <img className="receipt-image" src={visibleImage} alt="Receipt under local forensic analysis" />
                    {currentEla && (
                      <img
                        className="ela-overlay"
                        src={currentEla.heatmapDataUrl}
                        alt="ELA heatmap overlay"
                        style={{ opacity: heatmapOpacity }}
                      />
                    )}
                    <span className="heatmap-label">ELA OVERLAY · {Math.round(heatmapOpacity * 100)}%</span>
                  </div>
                  <div className="simulation-controls" role="group" aria-label="Receipt view and forgery simulations">
                    <button className={simulation === "original" ? "selected" : ""} type="button" onClick={() => applySimulation("original")} disabled={loading}>Original Receipt</button>
                    <button className={simulation === "digit" ? "selected" : ""} type="button" onClick={() => applySimulation("digit")} disabled={loading}>Simulate Digit Tamper ($42.50 → $92.50)</button>
                    <button className={simulation === "font" ? "selected" : ""} type="button" onClick={() => applySimulation("font")} disabled={loading}>Simulate Font Splice</button>
                  </div>
                  <label className="opacity-control">
                    <span>Heatmap opacity</span>
                    <input type="range" min="0" max="1" step="0.05" value={heatmapOpacity} onChange={(event) => setHeatmapOpacity(Number(event.target.value))} />
                    <strong>{Math.round(heatmapOpacity * 100)}%</strong>
                  </label>
                </div>

                <div className="forensic-summary">
                  <article><span>ELA ANOMALY SCORE</span><strong>{(((currentEla || analysis.ela).elaConfidence) * 100).toFixed(1)}%</strong></article>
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
                    <div className="section-title"><span>SHA-256 FINGERPRINT</span></div>
                    <code>{analysis.sha256}</code>
                    <div className="phash-row"><span>64-bit pHash</span><code>{analysis.pHash}</code></div>
                  </article>

                  <article className="metadata-card signature-card">
                    <div className="section-title"><span>SOFTWARE / FORMAT SIGNATURES</span></div>
                    {analysis.metadata.signatures.length > 0 ? (
                      <div className="signature-list">
                        {analysis.metadata.signatures.map((signature) => <span key={signature}>{signature}</span>)}
                      </div>
                    ) : <p>No known editor or format markers found in the file bytes.</p>}
                    <small>Exif and JFIF are common image-format markers, not proof of editing.</small>
                  </article>

                  <article className={`metadata-card duplicate-card ${analysis.duplicate.isDuplicate ? "duplicate-found" : ""}`}>
                    <div className="section-title"><span>BROWSER DUPLICATE VAULT</span></div>
                    {analysis.duplicate.isDuplicate ? (
                      <>
                        <strong className="duplicate-status">Possible duplicate · {analysis.duplicate.similarityPercent.toFixed(2)}% match</strong>
                        <p>Similar receipt previously scanned {formatDate(analysis.duplicate.previousTimestamp)}.</p>
                      </>
                    ) : <p>No receipt with 90% or higher pHash similarity was found in the local vault.</p>}
                    <p className="vault-caption">Only perceptual hashes and timestamps are stored; images never leave this browser.</p>
                    <button className="clear-vault-button" type="button" onClick={handleClearVault}>Clear Vault</button>
                    {vaultNotice && <small className="vault-notice" role="status">{vaultNotice}</small>}
                  </article>
                </div>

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

      <footer className="page-footer">
        <span>ForgeShield <span>·</span> Receipt authenticity, made clear.</span>
        <span>100% client-side · no image uploads</span>
      </footer>
    </div>
  );
}

export default App;
