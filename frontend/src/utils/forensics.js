const MAX_ANALYSIS_DIMENSION = 1400;
const RECEIPT_VALIDATION_WORDS = /\b(?:total|subtotal|sub-total|tax|gst|vat|receipt|invoice|bill|paid|cash|card|qty|amount)\b/gi;
const VAULT_KEY = "forgeshield.receipt-vault.v1";
const TRANSPARENT_PIXEL = "data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs=";
const KNOWN_SIGNATURES = ["Photoshop", "Canva", "GIMP", "Lavf", "Exif", "JFIF", "WhatsApp"];
let memoryVault = [];
const COMMON_SCREENSHOT_SIZES = new Set([
  "720x1280", "1080x1920", "1170x2532", "1179x2556", "1242x2688",
  "1284x2778", "1290x2796", "1440x3200", "1920x1080", "2560x1440"
]);

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function imageFromUrl(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("The selected file could not be decoded as an image."));
    image.src = url;
  });
}

async function sourceToCanvas(source) {
  let drawable = source;
  let objectUrl;

  if (source instanceof Blob || typeof source === "string") {
    objectUrl = source instanceof Blob ? URL.createObjectURL(source) : source;
    try {
      drawable = await imageFromUrl(objectUrl);
    } finally {
      if (source instanceof Blob) URL.revokeObjectURL(objectUrl);
    }
  }

  const sourceWidth = drawable instanceof HTMLCanvasElement ? drawable.width : drawable.naturalWidth;
  const sourceHeight = drawable instanceof HTMLCanvasElement ? drawable.height : drawable.naturalHeight;
  if (!sourceWidth || !sourceHeight) {
    throw new Error("The selected image has no readable pixel dimensions.");
  }

  const scale = Math.min(1, MAX_ANALYSIS_DIMENSION / Math.max(sourceWidth, sourceHeight));
  const width = Math.max(1, Math.round(sourceWidth * scale));
  const height = Math.max(1, Math.round(sourceHeight * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("This browser could not create an image-analysis canvas.");
  context.drawImage(drawable, 0, 0, width, height);

  return { canvas, sourceWidth, sourceHeight };
}

export async function validateReceiptImage(source, receiptAudit) {
  const { canvas } = await sourceToCanvas(source);
  const text = String(receiptAudit?.text || "");
  const receiptWords = new Set((text.match(RECEIPT_VALIDATION_WORDS) || []).map((word) => word.toLowerCase()));
  const amountCount = Math.max(
    receiptAudit?.amounts?.length || 0,
    (text.match(/(?:[$£€₹]\s*)?\b\d+(?:,\d{3})*(?:\.\d{2})\b/g) || []).length
  );
  const currencyCount = (text.match(/[$£€₹]/g) || []).length;
  const lineItemCount = receiptAudit?.lineItems?.length || 0;
  const hasReceiptText = (
    (receiptWords.size > 0 && (amountCount > 0 || currencyCount > 0))
    || lineItemCount >= 2
  );
  const hasStrongReceiptText = (
    (receiptWords.size >= 2 && (amountCount > 0 || currencyCount > 0))
    || lineItemCount >= 3
  );

  const sampleWidth = 160;
  const sampleHeight = 220;
  const sample = document.createElement("canvas");
  sample.width = sampleWidth;
  sample.height = sampleHeight;
  const context = sample.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("This browser could not validate the receipt image.");
  context.drawImage(canvas, 0, 0, sampleWidth, sampleHeight);
  const pixels = context.getImageData(0, 0, sampleWidth, sampleHeight).data;
  const rowHasText = new Array(sampleHeight).fill(false);
  const rowHasAmountAlignment = new Array(sampleHeight).fill(false);
  let brightPixels = 0;
  let darkPixels = 0;

  for (let y = 0; y < sampleHeight; y += 1) {
    let darkInRow = 0;
    let leftTextPixels = 0;
    let rightTextPixels = 0;
    for (let x = 0; x < sampleWidth; x += 1) {
      const offset = (y * sampleWidth + x) * 4;
      const luminance = pixels[offset] * 0.299 + pixels[offset + 1] * 0.587 + pixels[offset + 2] * 0.114;
      if (luminance >= 210) brightPixels += 1;
      if (luminance < 115) {
        darkPixels += 1;
        darkInRow += 1;
        if (x < sampleWidth * 0.7) leftTextPixels += 1;
        else rightTextPixels += 1;
      }
    }

    rowHasText[y] = darkInRow >= sampleWidth * 0.012 && darkInRow <= sampleWidth * 0.4;
    rowHasAmountAlignment[y] = rowHasText[y]
      && leftTextPixels >= sampleWidth * 0.006
      && rightTextPixels >= sampleWidth * 0.004;
  }

  let horizontalLineGroups = 0;
  let alignedAmountGroups = 0;
  let textGap = 0;
  let groupHasText = false;
  let groupHasAmountAlignment = false;
  for (let y = 0; y < sampleHeight; y += 1) {
    if (rowHasText[y]) {
      if (!groupHasText) horizontalLineGroups += 1;
      groupHasText = true;
      textGap = 0;
      if (rowHasAmountAlignment[y]) groupHasAmountAlignment = true;
    } else if (groupHasText && textGap < 2) {
      textGap += 1;
    } else if (groupHasText) {
      if (groupHasAmountAlignment) alignedAmountGroups += 1;
      groupHasText = false;
      groupHasAmountAlignment = false;
      textGap = 0;
    }
  }
  if (groupHasText && groupHasAmountAlignment) alignedAmountGroups += 1;

  const pixelCount = sampleWidth * sampleHeight;
  const paperRatio = brightPixels / pixelCount;
  const darkRatio = darkPixels / pixelCount;
  const paperAndTextLayout = paperRatio >= 0.45
    && darkRatio >= 0.008
    && horizontalLineGroups >= 5;
  const visualNumericDensity = amountCount >= 2 || currencyCount >= 2 || alignedAmountGroups >= 2;
  const visualReceiptFallback = paperAndTextLayout && visualNumericDensity;

  return {
    valid: (hasReceiptText && paperAndTextLayout) || hasStrongReceiptText || visualReceiptFallback,
    signals: {
      receiptKeywords: [...receiptWords],
      amountCount,
      currencyCount,
      lineItemCount,
      paperRatio,
      darkRatio,
      horizontalLineGroups,
      alignedAmountGroups
    }
  };
}

function canvasToJpeg(canvas, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("The browser could not encode the receipt image for ELA."));
    }, "image/jpeg", quality);
  });
}

async function analyzeCanvasEla(canvas) {
  try {
    const width = canvas.width;
    const height = canvas.height;
    const count = width * height;
    const originalContext = canvas.getContext("2d", { willReadFrequently: true });
    if (!originalContext) throw new Error("This browser could not read image pixels for ELA.");
    const original = originalContext.getImageData(0, 0, width, height).data;

    const jpeg = await canvasToJpeg(canvas, 0.9);
    const jpegUrl = URL.createObjectURL(jpeg);
    let recompressedImage;
    try {
      recompressedImage = await imageFromUrl(jpegUrl);
    } finally {
      URL.revokeObjectURL(jpegUrl);
    }

    const recompressedCanvas = document.createElement("canvas");
    recompressedCanvas.width = width;
    recompressedCanvas.height = height;
    const recompressedContext = recompressedCanvas.getContext("2d", { willReadFrequently: true });
    if (!recompressedContext) throw new Error("This browser could not compare re-encoded image pixels.");
    recompressedContext.drawImage(recompressedImage, 0, 0, width, height);
    const recompressed = recompressedContext.getImageData(0, 0, width, height).data;

    const differences = new Uint8Array(count);
    let sum = 0;
    let sumSquares = 0;
    for (let pixel = 0; pixel < count; pixel += 1) {
      const offset = pixel * 4;
      const difference = Math.round(
        (Math.abs(original[offset] - recompressed[offset])
          + Math.abs(original[offset + 1] - recompressed[offset + 1])
          + Math.abs(original[offset + 2] - recompressed[offset + 2])) / 3
      );
      differences[pixel] = difference;
      sum += difference;
      sumSquares += difference * difference;
    }

    const meanDifference = sum / count;
    const deviation = Math.sqrt(Math.max(0, sumSquares / count - meanDifference * meanDifference));
    const threshold = Math.max(12, meanDifference + deviation * 1.65);
    let changedPixels = 0;
    const heatmap = new ImageData(width, height);

    for (let pixel = 0; pixel < count; pixel += 1) {
      const difference = differences[pixel];
      if (difference < threshold) continue;

      changedPixels += 1;
      const offset = pixel * 4;
      const strength = clamp((difference - threshold) * 7 + 45, 0, 225);
      const isHotspot = difference >= threshold * 2;
      heatmap.data[offset] = isHotspot ? 255 : 40;
      heatmap.data[offset + 1] = isHotspot ? 180 : 225;
      heatmap.data[offset + 2] = isHotspot ? 45 : 255;
      heatmap.data[offset + 3] = strength;
    }

    const heatmapCanvas = document.createElement("canvas");
    heatmapCanvas.width = width;
    heatmapCanvas.height = height;
    const heatmapContext = heatmapCanvas.getContext("2d");
    if (!heatmapContext) throw new Error("This browser could not render the ELA heatmap.");
    heatmapContext.putImageData(heatmap, 0, 0);

    const tamperAreaRatio = changedPixels / count;
    const elaConfidence = clamp(
      tamperAreaRatio * 3.8 + Math.max(0, meanDifference - 3) / 85,
      0,
      0.99
    );

    return {
      width,
      height,
      meanDifference,
      threshold,
      tamperAreaRatio,
      elaConfidence,
      heatmapDataUrl: heatmapCanvas.toDataURL("image/png")
    };
  } catch (error) {
    return {
      width: canvas?.width || 1,
      height: canvas?.height || 1,
      meanDifference: 0,
      threshold: 0,
      tamperAreaRatio: 0,
      elaConfidence: 0,
      heatmapDataUrl: TRANSPARENT_PIXEL,
      error: error instanceof Error ? error.message : String(error)
    };
  }
}

function calculatePHash(canvas) {
  const smallCanvas = document.createElement("canvas");
  smallCanvas.width = 8;
  smallCanvas.height = 8;
  const context = smallCanvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("This browser could not create the perceptual-hash canvas.");
  context.imageSmoothingEnabled = true;
  context.drawImage(canvas, 0, 0, 8, 8);

  const pixels = context.getImageData(0, 0, 8, 8).data;
  const grayscale = [];
  let total = 0;
  for (let offset = 0; offset < pixels.length; offset += 4) {
    const value = Math.round(
      0.299 * pixels[offset] + 0.587 * pixels[offset + 1] + 0.114 * pixels[offset + 2]
    );
    grayscale.push(value);
    total += value;
  }

  const average = total / grayscale.length;
  let hash = 0n;
  for (const value of grayscale) {
    hash = (hash << 1n) | (value >= average ? 1n : 0n);
  }
  return hash.toString(16).padStart(16, "0");
}

function hammingDistance(first, second) {
  let value = BigInt(`0x${first}`) ^ BigInt(`0x${second}`);
  let distance = 0;
  while (value > 0n) {
    distance += Number(value & 1n);
    value >>= 1n;
  }
  return distance;
}

function readVault() {
  try {
    const stored = window.localStorage.getItem(VAULT_KEY);
    if (stored === null) return { entries: memoryVault, error: null };

    const entries = JSON.parse(stored);
    if (!Array.isArray(entries) || entries.some((entry) => (
      typeof entry?.pHash !== "string"
      || !/^[0-9a-f]{16}$/i.test(entry.pHash)
      || typeof entry.timestamp !== "string"
    ))) {
      return { entries: memoryVault, error: "The saved duplicate vault had an invalid format; using this-tab memory instead." };
    }
    memoryVault = entries;
    return { entries, error: null };
  } catch (error) {
    return {
      entries: memoryVault,
      error: `Browser storage is unavailable; duplicate checks are limited to this tab. ${error instanceof Error ? error.message : String(error)}`
    };
  }
}

function recordPerceptualHash(pHash) {
  const { entries, error: readError } = readVault();
  let bestMatch = null;
  const matchingEntries = [];
  for (const entry of entries) {
    const distance = hammingDistance(pHash, entry.pHash);
    if (distance <= 6) matchingEntries.push(entry);
    if (!bestMatch || distance < bestMatch.distance) {
      bestMatch = { ...entry, distance };
    }
  }

  const now = new Date().toISOString();
  const similarityPercent = bestMatch
    ? Number(((1 - bestMatch.distance / 64) * 100).toFixed(2))
    : 0;
  const match = bestMatch && similarityPercent >= 90
    ? {
        isDuplicate: true,
        similarityPercent,
        previousTimestamp: bestMatch.timestamp,
        previousPHash: bestMatch.pHash,
        attemptNumber: matchingEntries.length + 1
      }
    : {
        isDuplicate: false,
        similarityPercent: 0,
        previousTimestamp: null
      };

  const nextEntries = [{ pHash, timestamp: now }, ...entries];
  let storageError = readError;
  try {
    window.localStorage.setItem(VAULT_KEY, JSON.stringify(nextEntries));
    memoryVault = nextEntries;
    storageError = null;
  } catch (error) {
    memoryVault = nextEntries;
    storageError = `Browser storage is unavailable; this scan is held in memory only. ${error instanceof Error ? error.message : String(error)}`;
  }
  return {
    ...match,
    vaultSize: nextEntries.length,
    storageAvailable: !storageError,
    storageError
  };
}

export function removeDuplicateHistory(pHash) {
  if (typeof pHash !== "string" || !/^[0-9a-f]{16}$/i.test(pHash)) {
    throw new Error("A valid perceptual hash is required to remove matching history.");
  }

  const { entries, error: readError } = readVault();
  const remainingEntries = entries.filter((entry) => hammingDistance(pHash, entry.pHash) > 6);
  const removedCount = entries.length - remainingEntries.length;
  memoryVault = remainingEntries;

  try {
    window.localStorage.setItem(VAULT_KEY, JSON.stringify(remainingEntries));
    return {
      removedCount,
      vaultSize: remainingEntries.length,
      storageAvailable: true,
      error: ""
    };
  } catch (error) {
    return {
      removedCount,
      vaultSize: remainingEntries.length,
      storageAvailable: false,
      error: `Matching hashes were removed from this tab, but browser storage could not be updated. ${readError ? `${readError} ` : ""}${error instanceof Error ? error.message : String(error)}`
    };
  }
}

function scanBinarySignatures(bytes) {
  const decoder = new TextDecoder("windows-1252");
  const found = new Set();
  let carry = "";
  const chunkSize = 64 * 1024;
  const signatures = KNOWN_SIGNATURES.map((value) => [value, value.toLowerCase()]);

  for (let start = 0; start < bytes.length; start += chunkSize) {
    const end = Math.min(bytes.length, start + chunkSize);
    const part = decoder.decode(bytes.subarray(start, end), { stream: end < bytes.length });
    const searchable = (carry + part).toLowerCase();
    for (const [label, signature] of signatures) {
      if (searchable.includes(signature)) found.add(label);
    }
    carry = searchable.slice(-32);
  }
  return [...found];
}

function findDimensionHint(width, height) {
  const dimensions = `${width}x${height}`;
  if (COMMON_SCREENSHOT_SIZES.has(dimensions)) return "Common screenshot or messaging-image dimensions";
  if (COMMON_SCREENSHOT_SIZES.has(`${height}x${width}`)) return "Common screenshot or messaging-image dimensions";
  return null;
}

export async function analyzeReceipt(file, { recordDuplicate = true } = {}) {
  if (!(file instanceof Blob)) throw new Error("Choose an image file to analyze.");
  if (file.type && !file.type.startsWith("image/")) throw new Error("The selected file is not a supported image.");

  const [{ canvas, sourceWidth, sourceHeight }, buffer] = await Promise.all([
    sourceToCanvas(file),
    file.arrayBuffer()
  ]);
  const ela = await analyzeCanvasEla(canvas);
  let sha256 = null;
  let fingerprintError = "";
  try {
    if (!window.crypto?.subtle) throw new Error("Web Crypto is unavailable in this browser context.");
    const digest = await window.crypto.subtle.digest("SHA-256", buffer);
    sha256 = [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
  } catch (error) {
    fingerprintError = error instanceof Error ? error.message : String(error);
  }

  let softwareSignatures = [];
  let signatureScanError = "";
  try {
    softwareSignatures = scanBinarySignatures(new Uint8Array(buffer));
  } catch (error) {
    signatureScanError = error instanceof Error ? error.message : String(error);
  }

  let pHash = null;
  let duplicate = {
    isDuplicate: false,
    similarityPercent: 0,
    previousTimestamp: null,
    vaultSize: memoryVault.length,
    storageAvailable: false,
    storageError: "Perceptual hash could not be calculated."
  };
  try {
    pHash = calculatePHash(canvas);
    duplicate = recordDuplicate
      ? recordPerceptualHash(pHash)
      : {
          isDuplicate: false,
          similarityPercent: 0,
          previousTimestamp: null,
          vaultSize: memoryVault.length,
          storageAvailable: null,
          storageError: "",
          vaultCheckSkipped: true
        };
  } catch (error) {
    duplicate.storageError = error instanceof Error ? error.message : String(error);
  }
  const modifiedAt = file.lastModified ? new Date(file.lastModified).toISOString() : null;

  return {
    ela,
    duplicate,
    pHash,
    sha256,
    fingerprintError,
    metadata: {
      fileName: file.name || "Receipt",
      width: sourceWidth,
      height: sourceHeight,
      mimeType: file.type || "Unknown",
      sizeBytes: file.size,
      lastModified: modifiedAt,
      signatures: softwareSignatures,
      signatureScanError,
      softwareMarkers: softwareSignatures.filter((signature) => (
        ["Photoshop", "Canva", "GIMP", "Lavf", "WhatsApp"].includes(signature)
      )),
      dimensionHint: findDimensionHint(sourceWidth, sourceHeight)
    }
  };
}

export async function analyzeElaSource(source) {
  const { canvas } = await sourceToCanvas(source);
  return analyzeCanvasEla(canvas);
}

function sampleBackgroundColor(context, x, y) {
  const pixel = context.getImageData(
    clamp(Math.round(x), 0, context.canvas.width - 1),
    clamp(Math.round(y), 0, context.canvas.height - 1),
    1,
    1
  ).data;
  return `rgb(${pixel[0]}, ${pixel[1]}, ${pixel[2]})`;
}

export async function createForgeryVariant(source, variant) {
  const { canvas } = await sourceToCanvas(source);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("This browser could not prepare the simulated edit.");

  const { width, height } = canvas;
  if (variant === "digit") {
    const x = width * 0.61;
    const y = height * 0.73;
    const regionWidth = width * 0.29;
    const regionHeight = Math.max(24, height * 0.055);
    context.fillStyle = sampleBackgroundColor(context, x + 2, y + 2);
    context.fillRect(x, y, regionWidth, regionHeight);
    context.fillStyle = "#18202a";
    context.font = `700 ${Math.max(15, Math.round(width * 0.022))}px Arial, sans-serif`;
    context.textAlign = "right";
    context.textBaseline = "middle";
    context.fillText("$92.50", x + regionWidth - 4, y + regionHeight / 2);
  } else if (variant === "font") {
    const x = width * 0.15;
    const y = height * 0.43;
    const regionWidth = width * 0.7;
    const regionHeight = Math.max(26, height * 0.065);
    context.fillStyle = sampleBackgroundColor(context, x + 2, y + 2);
    context.fillRect(x, y, regionWidth, regionHeight);
    context.save();
    context.translate(x + 4, y + regionHeight * 0.72);
    context.rotate(-0.012);
    context.fillStyle = "#252a30";
    context.font = `600 ${Math.max(14, Math.round(width * 0.018))}px Georgia, serif`;
    context.textAlign = "left";
    context.fillText("REFUND ADJUSTMENT  $18.00", 0, 0);
    context.restore();
  } else {
    throw new Error("Choose a supported forgery simulation.");
  }

  return canvas;
}

export function assessRisk({ ela, metadata, duplicate, simulation, receiptAudit }) {
  const softwareMarkerCount = metadata?.softwareMarkers?.length || 0;
  const duplicateStrength = duplicate?.isDuplicate ? duplicate.similarityPercent / 100 : 0;
  const duplicateRisk = duplicateStrength * 0.6;
  const mathMismatch = receiptAudit?.math?.matches === false;
  const mathRisk = mathMismatch ? 0.55 : 0;
  const simulatedEdit = simulation !== "original" ? 0.42 : 0;
  const riskScore = clamp(
    ela.elaConfidence * 0.55
      + Math.min(ela.tamperAreaRatio * 3, 0.25)
      + Math.min(softwareMarkerCount * 0.055, 0.16)
      + duplicateRisk
      + mathRisk
      + simulatedEdit,
    0,
    0.99
  );

  const drivers = [
    { feature: "ELA pixel-difference area", impact: Math.min(0.65, ela.elaConfidence * 0.55 + ela.tamperAreaRatio) },
    { feature: "Software signature markers", impact: softwareMarkerCount ? softwareMarkerCount * 0.055 : -0.03 },
    { feature: "Perceptual-hash duplicate", impact: duplicate?.isDuplicate ? duplicateRisk : -0.02 }
  ];
  if (receiptAudit?.math?.matches !== null && receiptAudit?.math?.matches !== undefined) {
    drivers.push({
      feature: "Receipt math inconsistency",
      impact: mathMismatch ? mathRisk : -0.04
    });
  }
  if (simulation !== "original") {
    drivers.push({ feature: "Simulated receipt edit", impact: simulatedEdit });
  }

  drivers.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
  const decision = duplicate?.isDuplicate
    ? "POSSIBLE DUPLICATE CLAIM"
    : riskScore >= 0.65
    ? "HIGH RISK SIGNALS DETECTED"
    : riskScore >= 0.35
    ? "MANUAL REVIEW RECOMMENDED"
    : "NO STRONG TAMPER SIGNALS";

  return { riskScore, decision, drivers };
}

export function clearDuplicateVault() {
  memoryVault = [];
  try {
    window.localStorage.removeItem(VAULT_KEY);
    return { storageAvailable: true, error: "" };
  } catch (error) {
    return {
      storageAvailable: false,
      error: `Browser storage could not be cleared; the in-memory vault was cleared. ${error instanceof Error ? error.message : String(error)}`
    };
  }
}

function roundedRect(context, x, y, width, height, radius) {
  context.beginPath();
  context.moveTo(x + radius, y);
  context.lineTo(x + width - radius, y);
  context.quadraticCurveTo(x + width, y, x + width, y + radius);
  context.lineTo(x + width, y + height - radius);
  context.quadraticCurveTo(x + width, y + height, x + width - radius, y + height);
  context.lineTo(x + radius, y + height);
  context.quadraticCurveTo(x, y + height, x, y + height - radius);
  context.lineTo(x, y + radius);
  context.quadraticCurveTo(x, y, x + radius, y);
  context.closePath();
}

function drawVerificationMatrix(context, sha256, x, y) {
  const cells = 21;
  const cellSize = 9;
  const gap = 2;
  const quiet = 12;
  const side = cells * (cellSize + gap) - gap + quiet * 2;

  context.fillStyle = "#eef5fb";
  roundedRect(context, x, y, side, side, 12);
  context.fill();

  const isFinderCell = (column, row, originX, originY) => {
    const dx = column - originX;
    const dy = row - originY;
    if (dx < 0 || dy < 0 || dx >= 7 || dy >= 7) return null;
    return dx === 0 || dx === 6 || dy === 0 || dy === 6 || (dx >= 2 && dx <= 4 && dy >= 2 && dy <= 4);
  };
  const hashBits = [...sha256].map((character) => Number.parseInt(character, 16).toString(2).padStart(4, "0")).join("");

  for (let row = 0; row < cells; row += 1) {
    for (let column = 0; column < cells; column += 1) {
      let bit = isFinderCell(column, row, 0, 0);
      if (bit === null) bit = isFinderCell(column, row, cells - 7, 0);
      if (bit === null) bit = isFinderCell(column, row, 0, cells - 7);
      if (bit === null) bit = hashBits[(row * cells + column) % hashBits.length] === "1";
      if (!bit) continue;

      context.fillStyle = (row + column) % 5 === 0 ? "#e7ae37" : "#10283b";
      context.fillRect(
        x + quiet + column * (cellSize + gap),
        y + quiet + row * (cellSize + gap),
        cellSize,
        cellSize
      );
    }
  }
}

function canvasBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("The browser could not render the forensic certificate."));
    }, "image/png");
  });
}

export async function downloadForensicCertificate({ analysis, assessment, demoResult }) {
  let sha256 = analysis?.sha256;
  if (!sha256) {
    if (!demoResult || !window.crypto?.subtle) {
      throw new Error("A SHA-256 fingerprint is not available for this result.");
    }
    const demoBytes = new TextEncoder().encode(JSON.stringify(demoResult));
    const digest = await window.crypto.subtle.digest("SHA-256", demoBytes);
    sha256 = [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
  }

  const riskScore = assessment?.riskScore ?? demoResult?.risk_score ?? 0;
  const verdict = assessment?.decision ?? demoResult?.decision ?? "ANALYSIS COMPLETE";
  const elaTamperPercent = analysis
    ? analysis.ela.tamperAreaRatio * 100
    : (demoResult?.signals?.tamper_area_ratio || 0) * 100;
  const metadataCheck = analysis
    ? analysis.metadata.softwareMarkers.length
      ? `Review markers: ${analysis.metadata.softwareMarkers.join(", ")}`
      : analysis.metadata.dimensionHint || "No known editor markers detected"
    : "Standalone demo result — no source file metadata";
  const generatedAt = new Date();
  const canvas = document.createElement("canvas");
  canvas.width = 2400;
  canvas.height = 1600;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("This browser could not create the certificate canvas.");
  context.scale(2, 2);

  const background = context.createLinearGradient(0, 0, 1200, 800);
  background.addColorStop(0, "#071322");
  background.addColorStop(1, "#10283b");
  context.fillStyle = background;
  context.fillRect(0, 0, 1200, 800);
  context.strokeStyle = "rgba(98, 199, 222, 0.34)";
  context.lineWidth = 2;
  roundedRect(context, 28, 28, 1144, 744, 24);
  context.stroke();

  const accent = context.createLinearGradient(48, 0, 1152, 0);
  accent.addColorStop(0, "#f5b83d");
  accent.addColorStop(0.52, "#40cfe5");
  accent.addColorStop(1, "#286bd2");
  context.fillStyle = accent;
  roundedRect(context, 48, 48, 1104, 5, 3);
  context.fill();

  context.fillStyle = "#f4c04b";
  context.beginPath();
  context.moveTo(83, 87);
  context.lineTo(115, 98);
  context.lineTo(112, 132);
  context.quadraticCurveTo(108, 151, 83, 164);
  context.quadraticCurveTo(58, 151, 54, 132);
  context.lineTo(51, 98);
  context.closePath();
  context.fill();
  context.fillStyle = "#0b2940";
  context.beginPath();
  context.moveTo(83, 96);
  context.lineTo(106, 104);
  context.lineTo(104, 130);
  context.quadraticCurveTo(101, 144, 83, 155);
  context.quadraticCurveTo(65, 144, 62, 130);
  context.lineTo(60, 104);
  context.closePath();
  context.fill();
  context.strokeStyle = "#43cee5";
  context.lineWidth = 5;
  context.beginPath();
  context.moveTo(70, 125);
  context.lineTo(80, 135);
  context.lineTo(98, 113);
  context.stroke();

  context.fillStyle = "#f3f7fc";
  context.font = "700 30px Arial, sans-serif";
  context.fillText("ForgeShield", 132, 112);
  context.fillStyle = "#9cb2c8";
  context.font = "700 12px Arial, sans-serif";
  context.letterSpacing = "2px";
  context.fillText("FORENSIC VERIFICATION PASSPORT", 132, 137);
  context.textAlign = "right";
  context.letterSpacing = "0";
  context.font = "14px Arial, sans-serif";
  context.fillStyle = "#a9bdcf";
  context.fillText(`ISSUED ${generatedAt.toLocaleString()}`, 1110, 112);
  context.textAlign = "left";
  context.strokeStyle = "rgba(160, 191, 219, 0.2)";
  context.beginPath();
  context.moveTo(64, 183);
  context.lineTo(1136, 183);
  context.stroke();

  context.fillStyle = "#94a9be";
  context.font = "700 12px Arial, sans-serif";
  context.letterSpacing = "2px";
  context.fillText("FORENSIC VERDICT", 70, 224);
  context.letterSpacing = "0";
  context.fillStyle = "#f3f7fc";
  context.font = "700 28px Arial, sans-serif";
  context.fillText(verdict, 70, 263, 690);

  const verdictColor = riskScore >= 0.65 ? "#ff816b" : riskScore >= 0.35 ? "#f5c46b" : "#49d6c1";
  context.fillStyle = verdictColor;
  roundedRect(context, 70, 288, 246, 78, 13);
  context.fill();
  context.fillStyle = "#081725";
  context.font = "700 12px Arial, sans-serif";
  context.fillText("RISK SCORE", 89, 315);
  context.font = "700 31px Arial, sans-serif";
  context.fillText(`${Math.round(riskScore * 100)}%`, 89, 350);

  context.fillStyle = "#dbe6f0";
  context.font = "700 15px Arial, sans-serif";
  context.fillText("ELA TAMPER AREA", 348, 314);
  context.fillStyle = "#41cde4";
  context.font = "700 27px Arial, sans-serif";
  context.fillText(`${elaTamperPercent.toFixed(2)}%`, 348, 352);

  context.fillStyle = "#dbe6f0";
  context.font = "700 15px Arial, sans-serif";
  context.fillText("METADATA CHECK", 520, 314);
  context.fillStyle = "#9cb2c8";
  context.font = "14px Arial, sans-serif";
  context.fillText(metadataCheck, 520, 342, 286);
  context.fillText(analysis?.metadata.fileName || "Demo sample", 520, 365, 286);

  context.fillStyle = "#94a9be";
  context.font = "700 12px Arial, sans-serif";
  context.letterSpacing = "2px";
  context.fillText("SHA-256 CRYPTOGRAPHIC FINGERPRINT", 70, 424);
  context.letterSpacing = "0";
  context.fillStyle = "#69d8e6";
  context.font = "15px Consolas, monospace";
  context.fillText(sha256.slice(0, 32), 70, 455);
  context.fillText(sha256.slice(32), 70, 480);

  context.fillStyle = "#94a9be";
  context.font = "700 12px Arial, sans-serif";
  context.letterSpacing = "2px";
  context.fillText("SCAN TIMESTAMP", 70, 534);
  context.letterSpacing = "0";
  context.fillStyle = "#e3ebf3";
  context.font = "16px Arial, sans-serif";
  context.fillText(generatedAt.toISOString(), 70, 561);
  if (!analysis) {
    context.fillStyle = "#f2c56b";
    context.font = "13px Arial, sans-serif";
    context.fillText("Demo data fingerprint — not an uploaded file hash", 70, 590);
  }

  drawVerificationMatrix(context, sha256, 865, 240);
  context.textAlign = "center";
  context.fillStyle = "#c4d2df";
  context.font = "700 12px Arial, sans-serif";
  context.fillText("VISUAL VERIFICATION MATRIX", 983, 504);
  context.fillStyle = "#8198ad";
  context.font = "11px Arial, sans-serif";
  context.fillText("Derived from SHA-256 · visual reference only", 983, 523);
  context.textAlign = "left";

  context.strokeStyle = "rgba(160, 191, 219, 0.2)";
  context.beginPath();
  context.moveTo(64, 694);
  context.lineTo(1136, 694);
  context.stroke();
  context.fillStyle = "#91a6ba";
  context.font = "12px Arial, sans-serif";
  context.fillText("ForgeShield · Client-side receipt forensics", 70, 724);
  context.textAlign = "right";
  context.fillStyle = "#778da3";
  context.font = "11px Arial, sans-serif";
  context.fillText("ELA is a heuristic signal and does not prove manipulation.", 1130, 724);
  context.textAlign = "left";

  const png = await canvasBlob(canvas);
  const objectUrl = URL.createObjectURL(png);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = `ForgeShield-Audit-${sha256.slice(0, 12)}.png`;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}
