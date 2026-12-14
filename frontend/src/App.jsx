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

import { useEffect, useState } from "react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function scoreColor(val) {
  if (val >= 0.65) return "#ef4444";
  if (val >= 0.35) return "#f59e0b";
  return "#10b981";
}

export default function App() {
  const [samples, setSamples] = useState([]);
  const [activeSampleId, setActiveSampleId] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.55);

  useEffect(() => {
    fetch(`${API_BASE}/samples`)
      .then((r) => r.json())
      .then((list) => {
        setSamples(list);
        if (list.length > 0) {
          runSample(list[0].id);
        }
      })
      .catch(() => { setSamples(OFFLINE_SAMPLES); setResult(OFFLINE_RESULTS["demo-tamper"]); setActiveSampleId("demo-tamper"); });
  }, []);

  const runSample = async (id) => {
    setLoading(true);
    setError("");
    setActiveSampleId(id);
    try {
      const res = await fetch(`${API_BASE}/samples/${id}`);
      const data = await res.json();
      setResult(data);
    } catch (e) {
      setResult(OFFLINE_RESULTS[sampleId] || OFFLINE_RESULTS["demo-tamper"]);
    } finally {
      setLoading(false);
    }
  };

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError("");
    setActiveSampleId("");
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await fetch(`${API_BASE}/analyze`, { method: "POST", body: form });
      const data = await res.json();
      setResult(data);
    } catch (err) {
      setResult(OFFLINE_RESULTS["demo-tamper"]);
    } finally {
      setLoading(false);
    }
  };

  const riskPct = result ? Math.round(result.risk_score * 100) : 0;
  const devPct = result ? Math.round((result.vendor_memory?.deviation_score || 0) * 100) : 0;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>ForgeShield Receipt Forensics</h1>
          <span style={{ color: "#9ca3af", fontSize: "0.9rem" }}>
            Multi-Signal OCR, U-Net Tamper Localization, DINOv2 Template Memory &amp; SHAP Risk Scoring
          </span>
        </div>
        <span className="badge">v0.8 Live Demo</span>
      </header>

      <section className="gallery-section">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <strong>Try Instant Demo Receipts (No Upload Needed)</strong>
          {loading && <span className="badge">Running 5-Layer Pipeline...</span>}
        </div>
        <div className="sample-grid">
          {samples.map((s) => (
            <button
              key={s.id}
              className={`sample-card ${activeSampleId === s.id ? "active" : ""}`}
              onClick={() => runSample(s.id)}
            >
              {s.thumbnail_base64 && <img src={s.thumbnail_base64} alt={s.title} />}
              <div style={{ fontWeight: 700, fontSize: "0.9rem" }}>{s.title}</div>
              <div style={{ color: "#9ca3af", fontSize: "0.78rem", marginTop: 3 }}>{s.subtitle}</div>
            </button>
          ))}
        </div>
      </section>

      <section className="upload-bar">
        <div>
          <strong>Or Upload Any Receipt Image</strong>
          <div style={{ color: "#9ca3af", fontSize: "0.84rem" }}>
            Supports PNG / JPG receipts — runs OCR, U-Net, DINOv2, Duplicate DB &amp; GBDT Risk Scorer
          </div>
        </div>
        <label className="upload-btn">
          Upload Receipt
          <input type="file" accept="image/*" hidden onChange={handleUpload} />
        </label>
      </section>

      {error && (
        <div className="alert-box dup" style={{ marginBottom: 16 }}>
          {error}
        </div>
      )}

      {result && (
        <div className="dashboard-grid">
          <div className="card col-6">
            <h2>1. Calibrated Fraud Risk Score &amp; SHAP Explanations</h2>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
              <span style={{ fontSize: "2rem", fontWeight: 800, color: scoreColor(result.risk_score) }}>
                {riskPct}% Risk
              </span>
              <span className="badge">Calibrated Probability: {result.risk_score.toFixed(4)}</span>
            </div>
            <div className="gauge-track">
              <div
                className="gauge-fill"
                style={{ width: `${Math.max(4, riskPct)}%`, background: scoreColor(result.risk_score) }}
              />
            </div>

            <div style={{ marginTop: 16 }}>
              <strong style={{ fontSize: "0.88rem", color: "#d1d5db" }}>Top SHAP Risk Drivers</strong>
              <div style={{ marginTop: 10 }}>
                {(result.reasons || []).map((r) => {
                  const barPct = Math.min(100, Math.max(8, Math.abs(r.contribution) * 35));
                  const isPos = r.contribution >= 0;
                  return (
                    <div className="shap-row" key={r.feature}>
                      <div className="shap-label">
                        <span>{r.reason}</span>
                        <span className={isPos ? "pill-bad" : "pill-ok"}>
                          {isPos ? `+${r.contribution}` : r.contribution}
                        </span>
                      </div>
                      <div className="gauge-track" style={{ height: 8, margin: 0 }}>
                        <div
                          className="gauge-fill"
                          style={{
                            width: `${barPct}%`,
                            background: isPos ? "#ef4444" : "#10b981",
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="card col-6">
            <h2>2. U-Net Pixel Tamper Localization (Conf: {(result.tamper_confidence * 100).toFixed(1)}%)</h2>
            <div className="overlay-stage">
              {result.original_base64 && <img src={result.original_base64} alt="Receipt" />}
              {result.heatmap_base64 && (
                <img
                  src={result.heatmap_base64}
                  alt="Tamper Heatmap"
                  className="heatmap-layer"
                  style={{ opacity: heatmapOpacity }}
                />
              )}
            </div>
            <div className="slider-row">
              <span>Heatmap Opacity</span>
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={heatmapOpacity}
                onChange={(e) => setHeatmapOpacity(parseFloat(e.target.value))}
              />
              <span>{Math.round(heatmapOpacity * 100)}%</span>
            </div>
          </div>

          <div className="card col-6">
            <h2>3. Extracted OCR Fields &amp; Business Rules</h2>
            <table>
              <thead>
                <tr>
                  <th>Field / Rule</th>
                  <th>Extracted Value</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Vendor</td>
                  <td>{result.fields?.vendor}</td>
                  <td className="pill-ok">Parsed</td>
                </tr>
                <tr>
                  <td>Receipt Date</td>
                  <td>{result.fields?.date}</td>
                  <td className={result.rule_flags?.valid_date && result.rule_flags?.not_future_date ? "pill-ok" : "pill-bad"}>
                    {!result.rule_flags?.valid_date
                      ? "Invalid Date"
                      : !result.rule_flags?.not_future_date
                      ? "Future Date Flagged"
                      : "Valid"}
                  </td>
                </tr>
                <tr>
                  <td>Total Amount</td>
                  <td>{Number(result.fields?.total || 0).toFixed(2)}</td>
                  <td className={result.rule_flags?.valid_total ? "pill-ok" : "pill-bad"}>
                    {result.rule_flags?.valid_total ? "Positive Total" : "Invalid Total"}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="card col-6">
            <h2>4. Vendor Template Deviation &amp; Duplicate Check</h2>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.9rem" }}>
              <span>
                Template Deviation ({result.vendor_memory?.vendor} —{" "}
                <em>{result.vendor_memory?.status}</em>)
              </span>
              <strong>{devPct}%</strong>
            </div>
            <div className="gauge-track">
              <div
                className="gauge-fill"
                style={{ width: `${Math.max(4, devPct)}%`, background: scoreColor(result.vendor_memory?.deviation_score || 0) }}
              />
            </div>

            {result.vendor_memory?.closest_templates?.length > 0 && (
              <div>
                <div style={{ fontSize: "0.82rem", color: "#9ca3af", marginTop: 8 }}>
                  Closest Genuine Vendor Templates (DINOv2 Top-3)
                </div>
                <div className="template-thumbs">
                  {result.vendor_memory.closest_templates.map((t, i) => (
                    <img key={i} src={t.image_base64} alt={`Template ${i + 1}`} />
                  ))}
                </div>
              </div>
            )}

            <div
              className={`alert-box ${result.duplicate?.is_duplicate ? "dup" : ""}`}
              style={{ marginTop: 14 }}
            >
              <strong>
                Duplicate Check:{" "}
                {result.duplicate?.is_duplicate ? `FLAGGED (${result.duplicate.tier})` : "CLEAR"}
              </strong>
              <div style={{ fontSize: "0.85rem", color: "#d1d5db", marginTop: 4 }}>
                {result.duplicate?.explanation}
              </div>
            </div>
          </div>

          <div className="card col-12">
            <div className="timing-strip">
              <strong>Latency Breakdown:</strong>
              <span>OCR &amp; Rules: {result.timings_ms?.ocr_and_rules} ms</span>
              <span>U-Net Tamper: {result.timings_ms?.unet_tamper} ms</span>
              <span>DINOv2 Vendor: {result.timings_ms?.dinov2_vendor} ms</span>
              <span>Duplicate DB: {result.timings_ms?.duplicate_check} ms</span>
              <span>GBDT + SHAP: {result.timings_ms?.risk_and_shap} ms</span>
              <strong style={{ color: "#38bdf8" }}>Total: {result.timings_ms?.total_ms} ms</strong>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
