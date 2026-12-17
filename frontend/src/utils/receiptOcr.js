const RECEIPT_WIDTH = 880;
const RECEIPT_HEIGHT = 1160;
const CURRENCY_AMOUNT_PATTERN = /(?:[$£€]\s*)?\d+(?:,\d{3})*(?:\.\d{2})/;
const CURRENCY_AMOUNTS_PATTERN = /(?:[$£€]\s*)?\d+(?:,\d{3})*(?:\.\d{2})/g;
const DATE_PATTERN = /\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b/gi;

const EMPTY_MATH = {
  subtotal: null,
  tax: null,
  total: null,
  subtotalAndTaxMatches: null,
  lineItemsMatch: null,
  matches: null
};

function parseAmount(value) {
  const amount = Number(value.replace(/[$£€,\s]/g, ""));
  return Number.isFinite(amount) ? amount : null;
}

function amountOnLine(line) {
  const amount = line.match(CURRENCY_AMOUNT_PATTERN)?.[0];
  return amount ? parseAmount(amount) : null;
}

function firstLabeledAmount(lines, labelPattern) {
  for (const line of lines) {
    if (labelPattern.test(line)) {
      const amount = amountOnLine(line);
      if (amount !== null) return amount;
    }
  }
  return null;
}

export function parseReceiptText(text) {
  const normalizedText = String(text || "").replace(/\r/g, "").trim();
  if (!normalizedText) {
    return {
      status: "no-text",
      text: "",
      currencySymbol: "",
      amounts: [],
      dates: [],
      lineItems: [],
      math: { ...EMPTY_MATH }
    };
  }

  const lines = normalizedText.split("\n").map((line) => line.trim()).filter(Boolean);
  const subtotal = firstLabeledAmount(lines, /\bsub[\s-]?total\b/i);
  const tax = firstLabeledAmount(lines, /\b(?:tax|vat|gst)\b/i);
  const total = firstLabeledAmount(lines, /\b(?:grand\s+total|amount\s+due|total)\b/i);
  const currencySymbol = normalizedText.match(/[$£€]/)?.[0] || "";
  const lineItems = lines.flatMap((line) => {
    if (!CURRENCY_AMOUNT_PATTERN.test(line)) return [];
    if (/\b(?:sub[\s-]?total|tax|vat|gst|grand\s+total|amount\s+due|total)\b/i.test(line)) return [];
    const amount = amountOnLine(line);
    if (amount === null) return [];
    const description = line.replace(CURRENCY_AMOUNT_PATTERN, "").replace(/[$£€]/g, "").trim();
    return description ? [{ description, amount }] : [];
  });
  const subtotalAndTaxMatches = subtotal === null || tax === null || total === null
    ? null
    : Math.abs(subtotal + tax - total) <= 0.02;
  const lineItemsMatch = subtotal === null || !lineItems.length
    ? null
    : Math.abs(lineItems.reduce((sum, item) => sum + item.amount, 0) - subtotal) <= 0.02;

  return {
    status: "complete",
    text: normalizedText,
    currencySymbol,
    amounts: [...new Set(Array.from(normalizedText.matchAll(CURRENCY_AMOUNTS_PATTERN), ([value]) => parseAmount(value)).filter((value) => value !== null))],
    dates: [...new Set(normalizedText.match(DATE_PATTERN) || [])],
    lineItems,
    math: {
      subtotal,
      tax,
      total,
      subtotalAndTaxMatches,
      lineItemsMatch,
      matches: [subtotalAndTaxMatches, lineItemsMatch].some((result) => result === false)
        ? false
        : subtotalAndTaxMatches === true || lineItemsMatch === true
          ? true
          : null
    }
  };
}

function unavailableAudit(error) {
  return {
    status: "unavailable",
    error: error instanceof Error ? error.message : String(error),
    text: "",
    currencySymbol: "",
    amounts: [],
    dates: [],
    lineItems: [],
    math: { ...EMPTY_MATH }
  };
}

export async function recognizeReceiptText(file, onProgress = () => {}) {
  let worker;
  try {
    const { createWorker } = await import("tesseract.js");
    worker = await createWorker("eng", 1, {
      logger: (message) => {
        if (message.status === "recognizing text" && Number.isFinite(message.progress)) {
          onProgress(Math.round(message.progress * 100));
        }
      }
    });
    const result = await worker.recognize(file);
    return parseReceiptText(result.data.text);
  } catch (error) {
    return unavailableAudit(error);
  } finally {
    if (worker) await worker.terminate();
  }
}

function canvasToBlob(canvas, type, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("The sample receipt image could not be created."));
    }, type, quality);
  });
}

function drawReceipt(context, kind, receiptId, receiptDate) {
  const isTampered = kind === "tampered";
  const isDuplicate = kind === "duplicate";
  const subtotal = isTampered ? 22 : 17;
  const tax = isTampered ? 2 : 1.5;
  const printedTotal = isTampered ? 24 : 18.5;
  const rows = isTampered
    ? [["House blend beans", 14], ["Espresso tonic", 8]]
    : [["Cold brew", 10], ["Oat milk latte", 4], ["Almond croissant", 3]];
  const background = "#fffdf7";

  context.fillStyle = background;
  context.fillRect(0, 0, RECEIPT_WIDTH, RECEIPT_HEIGHT);
  context.fillStyle = "#1c211d";
  context.textAlign = "center";
  context.font = "700 39px Arial, sans-serif";
  context.fillText("BLUE BOTTLE COFFEE", RECEIPT_WIDTH / 2, 112);
  context.fillStyle = "#6b6d65";
  context.font = "20px Arial, sans-serif";
  context.fillText("SINGLE ORIGIN · ROASTED DAILY", RECEIPT_WIDTH / 2, 151);

  context.strokeStyle = "#b9b8ad";
  context.lineWidth = 2;
  context.setLineDash([5, 6]);
  context.beginPath();
  context.moveTo(92, 193);
  context.lineTo(RECEIPT_WIDTH - 92, 193);
  context.stroke();
  context.setLineDash([]);

  context.textAlign = "left";
  context.fillStyle = "#51554e";
  context.font = "20px Arial, sans-serif";
  context.fillText(`RECEIPT  ${receiptId}`, 96, 238);
  context.fillText(`DATE  ${receiptDate}`, 96, 273);
  context.fillText("DINE IN  ·  1 GUEST", 96, 308);

  context.strokeStyle = "#deddd4";
  context.beginPath();
  context.moveTo(92, 346);
  context.lineTo(RECEIPT_WIDTH - 92, 346);
  context.stroke();

  const itemStart = 404;
  const itemGap = 54;
  context.font = "24px Arial, sans-serif";
  rows.forEach(([description, amount], index) => {
    const y = itemStart + index * itemGap;
    context.textAlign = "left";
    context.fillStyle = "#30342f";
    context.fillText(description, 96, y);
    context.textAlign = "right";
    context.fillText(`$${amount.toFixed(2)}`, RECEIPT_WIDTH - 96, y);
  });

  const mathStart = 680;
  context.strokeStyle = "#b9b8ad";
  context.beginPath();
  context.moveTo(92, mathStart - 38);
  context.lineTo(RECEIPT_WIDTH - 92, mathStart - 38);
  context.stroke();
  context.font = "23px Arial, sans-serif";
  context.textAlign = "left";
  context.fillStyle = "#51554e";
  context.fillText("Subtotal", 96, mathStart);
  context.textAlign = "right";
  context.fillText(`$${subtotal.toFixed(2)}`, RECEIPT_WIDTH - 96, mathStart);
  context.textAlign = "left";
  context.fillText("Tax", 96, mathStart + 54);
  context.textAlign = "right";
  context.fillText(`$${tax.toFixed(2)}`, RECEIPT_WIDTH - 96, mathStart + 54);

  context.fillStyle = "#1c211d";
  context.font = "700 31px 'Courier New', monospace";
  context.textAlign = "left";
  context.fillText("TOTAL", 96, mathStart + 139);
  context.textAlign = "right";
  context.fillText(`$${printedTotal.toFixed(2)}`, RECEIPT_WIDTH - 96, mathStart + 139);
  context.strokeStyle = "#1c211d";
  context.lineWidth = 3;
  context.beginPath();
  context.moveTo(92, mathStart + 103);
  context.lineTo(RECEIPT_WIDTH - 92, mathStart + 103);
  context.stroke();

  context.fillStyle = "#72756e";
  context.textAlign = "center";
  context.font = "18px Arial, sans-serif";
  context.fillText(isDuplicate ? "CLAIM COPY · KEEP THIS RECEIPT" : "THANK YOU FOR VISITING", RECEIPT_WIDTH / 2, 990);
  context.font = "16px 'Courier New', monospace";
  context.fillText("|| ||| | || |||| | ||| || | ||||", RECEIPT_WIDTH / 2, 1035);
  context.fillText("BLUEBOTTLE.COM  ·  KEEP YOUR RECEIPT", RECEIPT_WIDTH / 2, 1080);

  return { subtotal, tax, printedTotal, rows };
}

async function applyCompressionSplice(canvas) {
  const patch = document.createElement("canvas");
  patch.width = 700;
  patch.height = 72;
  const context = patch.getContext("2d");
  if (!context) throw new Error("The tamper sample splice could not be drawn.");
  context.fillStyle = "#fffdf7";
  context.fillRect(0, 0, patch.width, patch.height);
  context.fillStyle = "#1c211d";
  context.font = "700 31px 'Courier New', monospace";
  context.strokeStyle = "#1c211d";
  context.lineWidth = 3;
  context.beginPath();
  context.moveTo(0, 12);
  context.lineTo(patch.width, 12);
  context.stroke();
  context.textAlign = "left";
  context.fillText("TOTAL", 6, 48);
  context.textAlign = "right";
  context.fillText("$84.00", patch.width - 6, 48);

  const baseBlob = await canvasToBlob(canvas, "image/jpeg", 0.96);
  const compressedBase = await createImageBitmap(baseBlob);
  const imageContext = canvas.getContext("2d");
  if (!imageContext) throw new Error("The tamper sample receipt could not be updated.");
  imageContext.clearRect(0, 0, canvas.width, canvas.height);
  imageContext.drawImage(compressedBase, 0, 0);
  compressedBase.close();

  const patchBlob = await canvasToBlob(patch, "image/jpeg", 0.28);
  const compressedPatch = await createImageBitmap(patchBlob);
  imageContext.drawImage(compressedPatch, 90, 771);
  compressedPatch.close();
}

export async function createSampleReceipt(kind) {
  if (!["authentic", "tampered", "duplicate"].includes(kind)) {
    throw new Error("Choose a supported sample receipt.");
  }
  const canvas = document.createElement("canvas");
  canvas.width = RECEIPT_WIDTH;
  canvas.height = RECEIPT_HEIGHT;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Receipt samples are not supported in this browser.");

  const receiptId = `FS-${Math.random().toString(36).slice(2, 8).toUpperCase()}`;
  const receiptDate = new Intl.DateTimeFormat("en-US", { month: "short", day: "2-digit", year: "numeric" }).format(new Date());
  const { subtotal, tax, printedTotal, rows } = drawReceipt(context, kind, receiptId, receiptDate);
  if (kind === "tampered") await applyCompressionSplice(canvas);
  const type = "image/png";
  const blob = await canvasToBlob(canvas, type);
  const label = kind === "authentic" ? "authentic" : kind === "tampered" ? "tampered" : "duplicate";
  const text = [
    "Blue Bottle Coffee",
    `Receipt ${receiptId}`,
    `Date ${receiptDate}`,
    ...rows.map(([description, amount]) => `${description} $${amount.toFixed(2)}`),
    `Subtotal $${subtotal.toFixed(2)}`,
    `Tax $${tax.toFixed(2)}`,
    `Total $${(kind === "tampered" ? 84 : printedTotal).toFixed(2)}`
  ].join("\n");

  return {
    file: new File([blob], `forgeshield-${label}-sample.png`, { type, lastModified: Date.now() }),
    text
  };
}
