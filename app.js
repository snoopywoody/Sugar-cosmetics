// ============================================================================
// SUGAR Shade Studio v3 — True-Light Scanner, Pinch-Zoom & Optical Try-On
// Frequency-Separated Per-Pixel Cosmetics Engine (Zero Fake Filter Look)
// ============================================================================

const MEDIAPIPE_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MEDIAPIPE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// ----------------------------------------------------------------------------
// 1. ANATOMICAL LANDMARK INDICES (MediaPipe 478-Point Face Mesh)
// ----------------------------------------------------------------------------
const LM = {
  FACE_OVAL: [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
  ],
  LIPS_OUTER: [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17,
    84, 181, 91, 146,
  ],
  LIPS_INNER: [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14,
    87, 178, 88, 95,
  ],
  LEFT_EYE_FULL: [
    33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7,
  ],
  RIGHT_EYE_FULL: [
    263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390,
    249,
  ],
  // Outer corner -> Inner corner
  LEFT_EYE_UPPER: [33, 246, 161, 160, 159, 158, 157, 173, 133],
  LEFT_EYE_LOWER: [33, 7, 163, 144, 145, 153, 154, 155, 133],
  RIGHT_EYE_UPPER: [263, 466, 388, 387, 386, 385, 384, 398, 362],
  RIGHT_EYE_LOWER: [263, 249, 390, 373, 374, 380, 381, 382, 362],

  LEFT_EYESHADOW_TOP: [226, 247, 30, 29, 27, 28, 56, 190, 243],
  RIGHT_EYESHADOW_TOP: [446, 467, 260, 259, 257, 258, 286, 414, 463],

  LEFT_UNDEREYE_BOTTOM: [114, 121, 120, 119, 118, 117, 111, 226],
  RIGHT_UNDEREYE_BOTTOM: [343, 350, 349, 348, 347, 346, 340, 446],

  LEFT_BROW: [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
  RIGHT_BROW: [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],

  LEFT_CHEEK_PATCH: [118, 119, 100, 142, 205, 50, 123, 117],
  RIGHT_CHEEK_PATCH: [347, 348, 329, 371, 425, 280, 352, 346],
  FOREHEAD_PATCH: [109, 10, 338, 299, 151, 69],
};

const CATEGORY_TABS = [
  { id: "for_you", label: "For You" },
  { id: "foundation", label: "Foundation" },
  { id: "lipstick", label: "Lipstick" },
  { id: "blush", label: "Blush" },
  { id: "kajal", label: "Kajal" },
  { id: "eyeliner", label: "Eyeliner" },
  { id: "lip_gloss", label: "Lip Gloss" },
  { id: "concealer", label: "Concealer" },
  { id: "compact_powder", label: "Compact" },
  { id: "bronzer_contour", label: "Bronzer" },
  { id: "highlighter", label: "Glow" },
  { id: "face_palette", label: "Face Palette" },
  { id: "eyeshadow", label: "Eyeshadow" },
  { id: "eyebrow", label: "Brows" },
  { id: "lip_liner", label: "Lip Liner" },
];

// Calibrated realistic default coverage per category
const DEFAULT_INTENSITY = {
  foundation: 0.56,
  concealer: 0.50,
  compact_powder: 0.42,
  bronzer_contour: 0.45,
  blush: 0.48,
  highlighter: 0.46,
  face_palette: 0.46,
  eyeshadow: 0.48,
  eyeliner: 0.82,
  kajal: 0.78,
  eyebrow: 0.44,
  lip_liner: 0.65,
  lipstick: 0.72,
  lip_gloss: 0.60,
};

const LAYER_LABELS = {
  foundation: "Foundation",
  concealer: "Concealer",
  compact_powder: "Compact",
  bronzer_contour: "Bronzer",
  blush: "Blush",
  highlighter: "Glow",
  face_palette: "Palette",
  eyeshadow: "Shadow",
  eyeliner: "Liner",
  kajal: "Kajal",
  eyebrow: "Brows",
  lip_liner: "Lip Liner",
  lipstick: "Lipstick",
  lip_gloss: "Gloss",
};

const DEPTH_DISPLAY = {
  fair: "Fair",
  light: "Light",
  light_medium: "Light-Medium",
  medium: "Medium",
  medium_beige: "Medium Beige",
  medium_tan: "Medium Tan",
  tan: "Tan",
  medium_deep: "Medium Deep",
  deep: "Deep",
};

const DEPTH_ORDER = [
  "fair",
  "light",
  "light_medium",
  "medium",
  "medium_beige",
  "medium_tan",
  "tan",
  "medium_deep",
  "deep",
];

// ----------------------------------------------------------------------------
// 2. APPLICATION STATE
// ----------------------------------------------------------------------------
const state = {
  catalog: [],
  catalogReady: false,
  modelReady: false,
  faceLandmarker: null,
  stream: null,
  facingMode: "user",
  liveLoopTimer: null,
  liveBusy: false,
  lastGatePass: false,

  // High-res offscreen buffers + Frequency Separation Cache
  baseCanvas: document.createElement("canvas"),
  renderedCanvas: document.createElement("canvas"),
  maskCanvas: document.createElement("canvas"),
  lowFreqCanvas: document.createElement("canvas"),
  baseOrigData: null,     // Uint8ClampedArray (RGBA)
  baseLowData: null,      // Uint8ClampedArray (blurred low-freq RGBA)
  highFreqDetail: null,   // Int16Array (w * h * 3 signed texture detail)
  skinMedLum: 145,        // Sampled skin median luminance for hair/shadow protection
  landmarks: null,
  skinProfile: null,

  // Individual applied products: { [category]: { product, shade, intensity } }
  activeLayers: {},
  focusedLayer: null,
  eyelinerStyle: "wing",
  kajalStyle: "waterline",

  // Compare & Zoom/Pan state
  splitEnabled: false,
  splitRatio: 0.5,
  bareMode: false,
  zoom: 1,
  panX: 0,
  panY: 0,

  // Browsing state
  activeTab: "for_you",
  selectedProductId: null,
};

// ----------------------------------------------------------------------------
// 3. DOM REFERENCES
// ----------------------------------------------------------------------------
const el = {
  protocolWarning: document.getElementById("protocolWarning"),
  scannerView: document.getElementById("scannerView"),
  studioView: document.getElementById("studioView"),
  scanLoader: document.getElementById("scanLoader"),
  loaderText: document.getElementById("loaderText"),

  ringLightFrame: document.getElementById("ringLightFrame"),
  cameraVideo: document.getElementById("cameraVideo"),
  ovalStroke: document.getElementById("ovalStroke"),
  focusRing: document.getElementById("focusRing"),
  readyPill: document.getElementById("readyPill"),
  openSettingsBtn: document.getElementById("openSettingsBtn"),
  cameraPlaceholder: document.getElementById("cameraPlaceholder"),
  startCameraBtn: document.getElementById("startCameraBtn"),
  uploadInputWelcome: document.getElementById("uploadInputWelcome"),
  cameraHud: document.getElementById("cameraHud"),
  livePrompt: document.getElementById("livePrompt"),
  dotFace: document.getElementById("dotFace"),
  dotWhite: document.getElementById("dotWhite"),
  dotEven: document.getElementById("dotEven"),
  dotExposure: document.getElementById("dotExposure"),
  captureBtn: document.getElementById("captureBtn"),
  uploadInput: document.getElementById("uploadInput"),
  flipCameraBtn: document.getElementById("flipCameraBtn"),

  settingsSheet: document.getElementById("settingsSheet"),
  closeSettingsBtn: document.getElementById("closeSettingsBtn"),
  diagFace: document.getElementById("diagFace"),
  diagWhite: document.getElementById("diagWhite"),
  diagEven: document.getElementById("diagEven"),
  diagExposure: document.getElementById("diagExposure"),
  ringLightToggle: document.getElementById("ringLightToggle"),
  whitePaperToggle: document.getElementById("whitePaperToggle"),
  demoOverrideToggle: document.getElementById("demoOverrideToggle"),

  tryonStage: document.getElementById("tryonStage"),
  tryonCanvas: document.getElementById("tryonCanvas"),
  splitHandle: document.getElementById("splitHandle"),
  labelBefore: document.getElementById("labelBefore"),
  labelAfter: document.getElementById("labelAfter"),
  retakeBtn: document.getElementById("retakeBtn"),
  skinPillBtn: document.getElementById("skinPillBtn"),
  scannedSwatch: document.getElementById("scannedSwatch"),
  skinShortLabel: document.getElementById("skinShortLabel"),
  toggleSplitBtn: document.getElementById("toggleSplitBtn"),
  toggleBareBtn: document.getElementById("toggleBareBtn"),
  downloadLookBtn: document.getElementById("downloadLookBtn"),
  zoomPillBtn: document.getElementById("zoomPillBtn"),
  zoomPillText: document.getElementById("zoomPillText"),

  activeOverlay: document.getElementById("activeOverlay"),
  activeLayersList: document.getElementById("activeLayersList"),
  clearAllBtn: document.getElementById("clearAllBtn"),
  layerControls: document.getElementById("layerControls"),
  intensityLabel: document.getElementById("intensityLabel"),
  intensitySlider: document.getElementById("intensitySlider"),
  intensityValue: document.getElementById("intensityValue"),
  eyelinerStyleRow: document.getElementById("eyelinerStyleRow"),
  kajalStyleRow: document.getElementById("kajalStyleRow"),

  categoryTabs: document.getElementById("categoryTabs"),
  toggleSearchBtn: document.getElementById("toggleSearchBtn"),
  searchDrawer: document.getElementById("searchDrawer"),
  catalogSearch: document.getElementById("catalogSearch"),
  brandFilter: document.getElementById("brandFilter"),
  inStockOnly: document.getElementById("inStockOnly"),
  productStrip: document.getElementById("productStrip"),
  selectedProductTitle: document.getElementById("selectedProductTitle"),
  selectedProductMeta: document.getElementById("selectedProductMeta"),
  selectedProductBuy: document.getElementById("selectedProductBuy"),
  swatchRail: document.getElementById("swatchRail"),

  skinSheet: document.getElementById("skinSheet"),
  closeSkinSheetBtn: document.getElementById("closeSkinSheetBtn"),
  modalSkinOrb: document.getElementById("modalSkinOrb"),
  modalDepth: document.getElementById("modalDepth"),
  modalUndertone: document.getElementById("modalUndertone"),
  modalHex: document.getElementById("modalHex"),
  modalIta: document.getElementById("modalIta"),
  modalLight: document.getElementById("modalLight"),
};

// ----------------------------------------------------------------------------
// 4. COLOR SCIENCE (CIE L*a*b*, ITA°, McCamy CCT)
// ----------------------------------------------------------------------------
function clamp255(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function hexToRgb(hex) {
  const clean = (hex || "#c89678").replace("#", "").trim();
  const full =
    clean.length === 3
      ? clean
          .split("")
          .map((c) => c + c)
          .join("")
      : clean;
  const num = parseInt(full, 16);
  if (Number.isNaN(num)) return { r: 200, g: 150, b: 120 };
  return { r: (num >> 16) & 255, g: (num >> 8) & 255, b: num & 255 };
}

function rgbToHex(r, g, b) {
  return (
    "#" +
    [Math.round(clamp255(r)), Math.round(clamp255(g)), Math.round(clamp255(b))]
      .map((v) => v.toString(16).padStart(2, "0"))
      .join("")
  );
}

function rgbToXyz(r, g, b) {
  let sr = r / 255;
  let sg = g / 255;
  let sb = b / 255;
  sr = sr <= 0.04045 ? sr / 12.92 : Math.pow((sr + 0.055) / 1.055, 2.4);
  sg = sg <= 0.04045 ? sg / 12.92 : Math.pow((sg + 0.055) / 1.055, 2.4);
  sb = sb <= 0.04045 ? sb / 12.92 : Math.pow((sb + 0.055) / 1.055, 2.4);

  return {
    x: (sr * 0.4124564 + sg * 0.3575761 + sb * 0.1804375) * 100,
    y: (sr * 0.2126729 + sg * 0.7151522 + sb * 0.072175) * 100,
    z: (sr * 0.0193339 + sg * 0.119192 + sb * 0.9503041) * 100,
  };
}

function rgbToLab(r, g, b) {
  const { x, y, z } = rgbToXyz(r, g, b);
  let xr = x / 95.047;
  let yr = y / 100.0;
  let zr = z / 108.883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  xr = f(xr);
  yr = f(yr);
  zr = f(zr);
  return {
    L: 116 * yr - 16,
    a: 500 * (xr - yr),
    b: 200 * (yr - zr),
  };
}

function deltaE(lab1, lab2) {
  return Math.hypot(lab1.L - lab2.L, lab1.a - lab2.a, lab1.b - lab2.b);
}

function estimateCCT(r, g, b) {
  const { x, y, z } = rgbToXyz(r, g, b);
  const sum = x + y + z;
  if (sum <= 0.0001) return { cct: 5500, tint: 0 };
  const cx = x / sum;
  const cy = y / sum;
  const n = (cx - 0.332) / (0.1858 - cy);
  const cct = clamp(449 * n * n * n + 3525 * n * n + 6823.3 * n + 5520.33, 1800, 12000);
  const idealY = -3.0 * cx * cx + 2.87 * cx - 0.275;
  return { cct: Math.round(cct), tint: cy - idealY };
}

function classifySkinTone(lab) {
  const ita = (Math.atan((lab.L - 50) / Math.max(1, lab.b)) * 180) / Math.PI;
  let depth = "medium";
  if (ita > 45) depth = "fair";
  else if (ita > 35) depth = "light";
  else if (ita > 25) depth = "light_medium";
  else if (ita > 14) depth = "medium";
  else if (ita > 3) depth = "medium_beige";
  else if (ita > -12) depth = "medium_tan";
  else if (ita > -28) depth = "tan";
  else depth = "deep";

  const hueDeg = (Math.atan2(lab.b, lab.a) * 180) / Math.PI;
  const chroma = Math.hypot(lab.a, lab.b);

  let undertone = "neutral";
  let undertoneShort = "Neutral";
  let undertoneLabel = "Neutral Undertone";
  if (hueDeg >= 66 && lab.a < 13 && lab.b >= 13) {
    undertone = "olive";
    undertoneShort = "Olive";
    undertoneLabel = "Olive Undertone";
  } else if (hueDeg >= 60 && lab.b >= 16) {
    undertone = "golden";
    undertoneShort = "Golden";
    undertoneLabel = "Warm Golden Undertone";
  } else if (hueDeg >= 55) {
    undertone = "warm";
    undertoneShort = "Warm";
    undertoneLabel = "Warm Undertone";
  } else if (hueDeg < 49 && chroma > 10) {
    undertone = "cool";
    undertoneShort = "Cool";
    undertoneLabel = "Cool Rosy Undertone";
  }

  return {
    depth,
    depthLabel: DEPTH_DISPLAY[depth] || "Medium",
    undertone,
    undertoneShort,
    undertoneLabel,
    ita: Number(ita.toFixed(1)),
  };
}

// ----------------------------------------------------------------------------
// 5. PIXEL SAMPLING & WHITE-LIGHT QUALITY GATE
// ----------------------------------------------------------------------------
function pointInPoly(px, py, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x,
      yi = poly[i].y;
    const xj = poly[j].x,
      yj = poly[j].y;
    const hit = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-6) + xi;
    if (hit) inside = !inside;
  }
  return inside;
}

function samplePolygonPixels(imgData, width, height, landmarks, indices, step = 2) {
  const poly = indices.map((idx) => ({
    x: landmarks[idx].x * width,
    y: landmarks[idx].y * height,
  }));
  let minX = width,
    maxX = 0,
    minY = height,
    maxY = 0;
  for (const p of poly) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  minX = Math.max(0, Math.floor(minX));
  maxX = Math.min(width - 1, Math.ceil(maxX));
  minY = Math.max(0, Math.floor(minY));
  maxY = Math.min(height - 1, Math.ceil(maxY));

  const pixels = [];
  const data = imgData.data;
  for (let y = minY; y <= maxY; y += step) {
    for (let x = minX; x <= maxX; x += step) {
      if (pointInPoly(x, y, poly)) {
        const i = (y * width + x) * 4;
        pixels.push({ r: data[i], g: data[i + 1], b: data[i + 2] });
      }
    }
  }
  return pixels;
}

function robustSkinRgb(pixels) {
  if (!pixels || !pixels.length) return null;
  const sorted = pixels
    .map((p) => ({ ...p, lum: 0.2126 * p.r + 0.7152 * p.g + 0.0722 * p.b }))
    .sort((a, b) => a.lum - b.lum);

  const start = Math.floor(sorted.length * 0.22);
  const end = Math.max(start + 1, Math.floor(sorted.length * 0.82));
  const slice = sorted.slice(start, end);

  let sr = 0,
    sg = 0,
    sb = 0;
  for (const p of slice) {
    sr += p.r;
    sg += p.g;
    sb += p.b;
  }
  const clipped = pixels.filter((p) => p.r > 246 && p.g > 246 && p.b > 246).length;
  return {
    r: sr / slice.length,
    g: sg / slice.length,
    b: sb / slice.length,
    clippedRatio: clipped / pixels.length,
  };
}

function estimateSceneIlluminant(imgData, width, height, landmarks, whitePaperMode) {
  const data = imgData.data;
  const facePoly = LM.FACE_OVAL.map((idx) => ({
    x: landmarks[idx].x * width,
    y: landmarks[idx].y * height,
  }));

  const neutralHighs = [];
  const bgAll = [];
  const step = Math.max(2, Math.floor(Math.min(width, height) / 90));

  for (let y = 0; y < height; y += step) {
    for (let x = 0; x < width; x += step) {
      if (pointInPoly(x, y, facePoly)) continue;
      const i = (y * width + x) * 4;
      const r = data[i],
        g = data[i + 1],
        b = data[i + 2];
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC === 0 ? 0 : (maxC - minC) / maxC;
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      bgAll.push({ r, g, b, lum });
      if (lum > 150 && lum < 248 && sat < 0.28) {
        neutralHighs.push({ r, g, b, lum });
      }
    }
  }

  const leftEyePx = samplePolygonPixels(imgData, width, height, landmarks, LM.LEFT_EYE_FULL, 1);
  const rightEyePx = samplePolygonPixels(imgData, width, height, landmarks, LM.RIGHT_EYE_FULL, 1);
  const scleraTop = [...leftEyePx, ...rightEyePx]
    .map((p) => ({ ...p, lum: 0.2126 * p.r + 0.7152 * p.g + 0.0722 * p.b }))
    .sort((a, b) => b.lum - a.lum)
    .slice(0, Math.max(8, Math.floor((leftEyePx.length + rightEyePx.length) * 0.25)));

  let refPixels = neutralHighs;
  if (whitePaperMode && neutralHighs.length >= 25) {
    neutralHighs.sort((a, b) => b.lum - a.lum);
    refPixels = neutralHighs.slice(0, Math.max(20, Math.floor(neutralHighs.length * 0.35)));
  } else if (neutralHighs.length >= 20) {
    neutralHighs.sort((a, b) => b.lum - a.lum);
    refPixels = [...neutralHighs.slice(0, 120), ...scleraTop];
  } else if (scleraTop.length >= 8) {
    refPixels = scleraTop;
  } else {
    refPixels = bgAll.filter((p) => p.lum > 70 && p.lum < 245);
  }

  if (!refPixels.length) {
    return { cct: 5500, tint: 0, gain: { r: 1, g: 1, b: 1 } };
  }

  let sr = 0,
    sg = 0,
    sb = 0;
  for (const p of refPixels) {
    sr += p.r;
    sg += p.g;
    sb += p.b;
  }
  const mr = sr / refPixels.length;
  const mg = sg / refPixels.length;
  const mb = sb / refPixels.length;
  const { cct, tint } = estimateCCT(mr, mg, mb);

  const gray = (mr + mg + mb) / 3;
  return {
    cct,
    tint,
    gain: {
      r: clamp(gray / Math.max(1, mr), 0.78, 1.28),
      g: clamp(gray / Math.max(1, mg), 0.78, 1.28),
      b: clamp(gray / Math.max(1, mb), 0.78, 1.28),
    },
  };
}

function evaluateFrameAndLighting(canvas, landmarks, whitePaperMode = false) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const w = canvas.width;
  const h = canvas.height;
  const imgData = ctx.getImageData(0, 0, w, h);

  let minX = 1,
    maxX = 0,
    minY = 1,
    maxY = 0;
  for (const idx of LM.FACE_OVAL) {
    const p = landmarks[idx];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const faceW = maxX - minX;
  const faceH = maxY - minY;
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;

  const leftOuter = landmarks[33];
  const rightOuter = landmarks[263];
  const noseTip = landmarks[1];
  const rollDeg =
    (Math.atan2((rightOuter.y - leftOuter.y) * h, (rightOuter.x - leftOuter.x) * w) * 180) /
    Math.PI;
  const yawOffset = Math.abs(noseTip.x - (leftOuter.x + rightOuter.x) / 2) / Math.max(0.05, faceW);

  let faceOk = true;
  let faceMsg = "Framed";
  if (faceW < 0.24) {
    faceOk = false;
    faceMsg = "Move closer to the frame";
  } else if (faceW > 0.80 || faceH > 0.88) {
    faceOk = false;
    faceMsg = "Hold phone slightly further";
  } else if (Math.abs(cx - 0.5) > 0.15 || Math.abs(cy - 0.47) > 0.16) {
    faceOk = false;
    faceMsg = "Center your face in the oval";
  } else if (Math.abs(rollDeg) > 13) {
    faceOk = false;
    faceMsg = "Keep your head straight";
  } else if (yawOffset > 0.16) {
    faceOk = false;
    faceMsg = "Look straight into the camera";
  }

  const leftPx = samplePolygonPixels(imgData, w, h, landmarks, LM.LEFT_CHEEK_PATCH, 2);
  const rightPx = samplePolygonPixels(imgData, w, h, landmarks, LM.RIGHT_CHEEK_PATCH, 2);
  const forePx = samplePolygonPixels(imgData, w, h, landmarks, LM.FOREHEAD_PATCH, 2);

  const leftRgb = robustSkinRgb(leftPx);
  const rightRgb = robustSkinRgb(rightPx);
  const allSkinRgb = robustSkinRgb([...leftPx, ...rightPx, ...forePx]);

  if (!leftRgb || !rightRgb || !allSkinRgb) {
    return {
      allPass: false,
      faceOk: false,
      faceMsg: "Center face in oval",
      whiteLightOk: false,
      whiteLightMsg: "Waiting...",
      evenOk: false,
      evenMsg: "Waiting...",
      exposureOk: false,
      exposureMsg: "Waiting...",
      skinRgb: null,
      illuminant: { cct: 5500 },
    };
  }

  const leftLab = rgbToLab(leftRgb.r, leftRgb.g, leftRgb.b);
  const rightLab = rgbToLab(rightRgb.r, rightRgb.g, rightRgb.b);
  const skinLabRaw = rgbToLab(allSkinRgb.r, allSkinRgb.g, allSkinRgb.b);

  const lrDiff = Math.abs(leftLab.L - rightLab.L);
  const evenOk = lrDiff <= 10.5;
  const evenMsg = evenOk
    ? `Even (ΔL ${lrDiff.toFixed(1)})`
    : "Side shadow — face the light directly";

  const exposureOk = skinLabRaw.L >= 28 && skinLabRaw.L <= 89 && allSkinRgb.clippedRatio < 0.14;
  let exposureMsg = `Clear (L* ${skinLabRaw.L.toFixed(0)})`;
  if (skinLabRaw.L < 28) exposureMsg = "Too dim — move to brighter white light";
  else if (skinLabRaw.L > 89 || allSkinRgb.clippedRatio >= 0.14)
    exposureMsg = "Too bright — step slightly back from light";

  const illuminant = estimateSceneIlluminant(imgData, w, h, landmarks, whitePaperMode);
  const cct = illuminant.cct;
  const tintOk = Math.abs(illuminant.tint) < 0.038;
  const whiteLightOk = cct >= 4200 && cct <= 6900 && tintOk;

  let whiteLightMsg = `${cct}K White Light`;
  if (cct < 4200) whiteLightMsg = `Warm light (${cct}K) — move to white light`;
  else if (cct > 6900) whiteLightMsg = `Blue light (${cct}K) — move to white light`;
  else if (!tintOk) whiteLightMsg = `Tinted light (${cct}K) — use plain white light`;

  const finalSkinRgb = whitePaperMode
    ? {
        r: Math.min(255, allSkinRgb.r * illuminant.gain.r),
        g: Math.min(255, allSkinRgb.g * illuminant.gain.g),
        b: Math.min(255, allSkinRgb.b * illuminant.gain.b),
      }
    : { r: allSkinRgb.r, g: allSkinRgb.g, b: allSkinRgb.b };

  return {
    allPass: faceOk && whiteLightOk && evenOk && exposureOk,
    faceOk,
    faceMsg,
    whiteLightOk,
    whiteLightMsg,
    evenOk,
    evenMsg,
    exposureOk,
    exposureMsg,
    skinRgb: finalSkinRgb,
    skinLab: rgbToLab(finalSkinRgb.r, finalSkinRgb.g, finalSkinRgb.b),
    illuminant,
  };
}

// ----------------------------------------------------------------------------
// 6. INDIVIDUAL SHADE MATCH SCORING
// ----------------------------------------------------------------------------
function scoreShadeForSkin(product, shade, profile) {
  if (!profile) return { score: 0, sortScore: 0, badge: "", isTop: false };

  const cat = product.category;
  const shadeRgb = hexToRgb(shade.hex);
  const shadeLab = rgbToLab(shadeRgb.r, shadeRgb.g, shadeRgb.b);

  if (cat === "foundation" || cat === "concealer" || cat === "compact_powder") {
    const targetLab =
      cat === "concealer"
        ? { L: Math.min(92, profile.lab.L + 3.0), a: profile.lab.a, b: profile.lab.b }
        : profile.lab;

    const dE = deltaE(targetLab, shadeLab);
    const userDepthIdx = Math.max(0, DEPTH_ORDER.indexOf(profile.depth));
    const shadeDepthIdx = DEPTH_ORDER.indexOf(shade.skin_depth || "medium");
    const depthDiff = shadeDepthIdx >= 0 ? Math.abs(userDepthIdx - shadeDepthIdx) : 1.5;

    let utPenalty = 0;
    const sUt = shade.undertone_hint || "neutral";
    const uUt = profile.undertone;
    if (sUt === uUt) utPenalty = 0;
    else if ((uUt === "golden" && sUt === "warm") || (uUt === "warm" && sUt === "golden"))
      utPenalty = 2;
    else if (sUt === "neutral" || uUt === "neutral") utPenalty = 4;
    else if (uUt === "olive" && (sUt === "golden" || sUt === "warm")) utPenalty = 4;
    else utPenalty = 11;

    const rawPenalty = dE * 1.45 + depthDiff * 7.5 + utPenalty;
    const sortScore = 100 - rawPenalty * 0.85;
    const pct = Math.max(52, Math.min(99, Math.round(sortScore)));
    const badge = pct >= 88 ? `${pct}% Match` : pct >= 80 ? `${pct}% Close` : "";
    return { score: pct, sortScore, badge, isTop: pct >= 88 };
  }

  if (cat === "lipstick" || cat === "lip_gloss" || cat === "lip_liner") {
    const shadeHue = (Math.atan2(shadeLab.b, shadeLab.a) * 180) / Math.PI;
    const isWarm = shadeHue >= 26 || shade.undertone_hint === "warm";
    const isCool = shadeHue < 18 || shade.undertone_hint === "cool";
    const isDeep = ["medium_tan", "tan", "medium_deep", "deep"].includes(profile.depth);
    const isLight = ["fair", "light"].includes(profile.depth);

    let score = 75;
    if (isDeep && shadeLab.L > 58) score -= 24;
    if (isDeep && shadeLab.L <= 46) score += 12;
    if (isLight && shadeLab.L >= 36 && shadeLab.L <= 62) score += 8;

    if (["warm", "golden", "olive"].includes(profile.undertone)) {
      score += isWarm ? 14 : isCool ? -4 : 6;
    } else if (profile.undertone === "cool") {
      score += isCool ? 14 : isWarm ? -4 : 6;
    } else {
      score += 10;
    }
    if (shade.available) score += 3;
    score = Math.max(50, Math.min(98, Math.round(score)));
    const badge = score >= 88 ? "Best for you" : score >= 82 ? "Flattering" : "";
    return { score, sortScore: score, badge, isTop: score >= 88 };
  }

  if (cat === "blush" || cat === "face_palette") {
    const shadeHue = (Math.atan2(shadeLab.b, shadeLab.a) * 180) / Math.PI;
    const isDeep = ["medium_tan", "tan", "medium_deep", "deep"].includes(profile.depth);
    let score = 76;
    if (isDeep && shadeLab.L > 64) score -= 20;
    if (isDeep && shadeLab.L < 54) score += 12;
    if (["warm", "golden", "olive"].includes(profile.undertone) && shadeHue >= 22) score += 14;
    if (profile.undertone === "cool" && shadeHue < 22) score += 14;
    if (profile.undertone === "neutral") score += 10;
    if (shade.available) score += 3;
    score = Math.max(50, Math.min(98, Math.round(score)));
    const badge = score >= 88 ? "Best for you" : score >= 82 ? "Flattering" : "";
    return { score, sortScore: score, badge, isTop: score >= 88 };
  }

  let score = 80;
  if (shade.undertone_hint === profile.undertone) score += 12;
  if (
    ["warm", "golden", "olive"].includes(profile.undertone) &&
    (shade.undertone_hint === "warm" ||
      shade.shade_name.toLowerCase().includes("gold") ||
      shade.shade_name.toLowerCase().includes("peach"))
  ) {
    score += 10;
  }
  if ((cat === "kajal" || cat === "eyeliner") && shade.shade_name.toLowerCase().includes("black")) {
    score += 12;
  }
  if (shade.available) score += 3;
  score = Math.max(55, Math.min(96, Math.round(score)));
  return { score, sortScore: score, badge: score >= 88 ? "Top pick" : "", isTop: score >= 88 };
}

// ----------------------------------------------------------------------------
// 7. FREQUENCY-SEPARATED OPTICAL MAKEUP ENGINE (NON-FILTER REALISM!)
// ----------------------------------------------------------------------------
function pt(landmarks, idx, w, h) {
  return { x: landmarks[idx].x * w, y: landmarks[idx].y * h };
}

function tracePoly(ctx, points, close = true) {
  if (!points.length) return;
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
  if (close) ctx.closePath();
}

function traceSmoothCurve(ctx, points) {
  if (points.length < 2) return;
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length - 1; i++) {
    const mx = (points[i].x + points[i + 1].x) / 2;
    const my = (points[i].y + points[i + 1].y) / 2;
    ctx.quadraticCurveTo(points[i].x, points[i].y, mx, my);
  }
  const last = points[points.length - 1];
  ctx.lineTo(last.x, last.y);
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function centroid(points) {
  let sx = 0,
    sy = 0;
  for (const p of points) {
    sx += p.x;
    sy += p.y;
  }
  return { x: sx / points.length, y: sy / points.length };
}

function scalePoly(points, scale) {
  const c = centroid(points);
  return points.map((p) => ({
    x: c.x + (p.x - c.x) * scale,
    y: c.y + (p.y - c.y) * scale,
  }));
}

function getFaceMetrics(landmarks, w, h) {
  const faceWidth = dist(pt(landmarks, 234, w, h), pt(landmarks, 454, w, h));
  const faceHeight = dist(pt(landmarks, 10, w, h), pt(landmarks, 152, w, h));
  const leftEyeW = dist(pt(landmarks, 33, w, h), pt(landmarks, 133, w, h));
  const rightEyeW = dist(pt(landmarks, 263, w, h), pt(landmarks, 362, w, h));
  return { faceWidth, faceHeight, eyeWidth: (leftEyeW + rightEyeW) / 2 };
}

function getPointsBBox(points, w, h, pad = 12) {
  let minX = w,
    maxX = 0,
    minY = h,
    maxY = 0;
  for (const p of points) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const x0 = Math.max(0, Math.floor(minX - pad));
  const y0 = Math.max(0, Math.floor(minY - pad));
  const x1 = Math.min(w - 1, Math.ceil(maxX + pad));
  const y1 = Math.min(h - 1, Math.ceil(maxY + pad));
  return { x0, y0, x1, y1, bw: Math.max(1, x1 - x0 + 1), bh: Math.max(1, y1 - y0 + 1) };
}

// Precompute Frequency Separation once per selfie:
// Separates low-frequency 3D illumination/color from high-frequency pores, lip lines, & skin grain
function buildFrequencyCache(landmarks) {
  const w = state.baseCanvas.width;
  const h = state.baseCanvas.height;
  const metrics = getFaceMetrics(landmarks, w, h);

  const bctx = state.baseCanvas.getContext("2d", { willReadFrequently: true });
  const origImg = bctx.getImageData(0, 0, w, h);
  state.baseOrigData = origImg.data;

  // Blur radius sized to face scale so pores & lip creases sit purely in highFreqDetail
  const blurR = clamp(metrics.faceWidth * 0.015, 2.5, 9.0);
  state.lowFreqCanvas.width = w;
  state.lowFreqCanvas.height = h;
  const lctx = state.lowFreqCanvas.getContext("2d", { willReadFrequently: true });
  lctx.clearRect(0, 0, w, h);
  lctx.filter = `blur(${blurR.toFixed(1)}px)`;
  lctx.drawImage(state.baseCanvas, 0, 0);
  lctx.filter = "none";

  const lowImg = lctx.getImageData(0, 0, w, h);
  state.baseLowData = lowImg.data;

  // Store signed high-frequency skin/lip texture detail: orig - low
  const orig = state.baseOrigData;
  const low = state.baseLowData;
  const detail = new Int16Array(w * h * 3);
  for (let p = 0, i = 0, d = 0; p < w * h; p++, i += 4, d += 3) {
    detail[d] = orig[i] - low[i];
    detail[d + 1] = orig[i + 1] - low[i + 1];
    detail[d + 2] = orig[i + 2] - low[i + 2];
  }
  state.highFreqDetail = detail;

  if (state.skinProfile && state.skinProfile.rgb) {
    const { r, g, b } = state.skinProfile.rgb;
    state.skinMedLum = Math.max(45, 0.2126 * r + 0.7152 * g + 0.0722 * b);
  }
}

function clipMaskToFaceOval(maskCtx, landmarks, w, h) {
  maskCtx.save();
  maskCtx.globalCompositeOperation = "destination-in";
  const oval = scalePoly(
    LM.FACE_OVAL.map((i) => pt(landmarks, i, w, h)),
    0.96
  );
  maskCtx.fillStyle = "#ffffff";
  maskCtx.beginPath();
  tracePoly(maskCtx, oval, true);
  maskCtx.fill();
  maskCtx.restore();
}

function drawTiltedRadialMask(ctx, cx, cy, rx, ry, angleRad) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angleRad);
  ctx.scale(1, ry / rx);
  const grad = ctx.createRadialGradient(0, 0, rx * 0.04, 0, 0, rx);
  grad.addColorStop(0, "rgba(255,255,255,0.88)");
  grad.addColorStop(0.45, "rgba(255,255,255,0.42)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(0, 0, rx, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

// A. FOUNDATION / COMPACT — Frequency-Separated Adaptive Skin Transfer (Zero Blur / Zero Beard Haze)
function applyFoundationPixels(outData, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });
  const ovalPts = scalePoly(LM.FACE_OVAL.map((i) => pt(landmarks, i, w, h)), 0.975);
  const blurPx = clamp(metrics.faceWidth * 0.048, 6, 26);
  const bbox = getPointsBBox(ovalPts, w, h, Math.ceil(blurPx * 2));

  maskCtx.clearRect(bbox.x0, bbox.y0, bbox.bw, bbox.bh);
  maskCtx.save();
  maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";
  maskCtx.beginPath();
  tracePoly(maskCtx, ovalPts, true);
  maskCtx.fill();

  maskCtx.globalCompositeOperation = "destination-out";
  const punch = (indices, scale) => {
    maskCtx.beginPath();
    tracePoly(maskCtx, scalePoly(indices.map((i) => pt(landmarks, i, w, h)), scale), true);
    maskCtx.fill();
  };
  punch(LM.LEFT_EYE_FULL, 1.32);
  punch(LM.RIGHT_EYE_FULL, 1.32);
  punch(LM.LEFT_BROW, 1.22);
  punch(LM.RIGHT_BROW, 1.22);
  punch(LM.LIPS_OUTER, 1.12);

  // Nostril cutouts
  const noseTip = pt(landmarks, 2, w, h);
  const leftN = pt(landmarks, 98, w, h);
  const rightN = pt(landmarks, 327, w, h);
  const nr = dist(leftN, rightN) * 0.18;
  maskCtx.beginPath();
  maskCtx.arc((leftN.x + noseTip.x) / 2, (leftN.y + noseTip.y) / 2, nr, 0, Math.PI * 2);
  maskCtx.arc((rightN.x + noseTip.x) / 2, (rightN.y + noseTip.y) / 2, nr, 0, Math.PI * 2);
  maskCtx.fill();
  maskCtx.restore();

  const maskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  const low = state.baseLowData;
  const detail = state.highFreqDetail;
  const skinMed = state.skinMedLum;

  // Compute target foundation luminance to balance tone & undertone accurately
  const pigLum = Math.max(40, 0.2126 * pig.r + 0.7152 * pig.g + 0.0722 * pig.b);
  const isCompact = product.category === "compact_powder";
  const coverage = intensity * (isCompact ? 0.36 : 0.56);
  const texKeep = isCompact ? 0.90 : 0.88; // Preserves ~90% of real pores & skin grain!

  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const mIdx = (ly * bbox.bw + lx) * 4 + 3;
      const mAlpha = maskData[mIdx] / 255;
      if (mAlpha < 0.008) continue;

      const gx = bbox.x0 + lx;
      const p = gy * w + gx;
      const i = p * 4;
      const d = p * 3;

      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const lr = low[i],
        lg = low[i + 1],
        lb = low[i + 2];

      const origLum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
      const lowLum = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;

      // Protect facial hair, beard stubble, glasses rims & deep shadows from turning grey/muddy
      const darkGuard = clamp((origLum - skinMed * 0.44) / (skinMed * 0.28), 0, 1);
      // Protect hair/glasses edges with extreme dark high-frequency spikes
      const detMag = Math.abs(detail[d]) + Math.abs(detail[d + 1]) + Math.abs(detail[d + 2]);
      const hairGuard = detMag > 85 ? clamp(1 - (detMag - 85) / 70, 0.15, 1) : 1;

      const a = mAlpha * coverage * darkGuard * hairGuard;
      if (a < 0.004) continue;

      // Local 3D shading ratio (preserves nose bridge highlight, jawline shadow, cheekbone shape)
      const localShading = clamp(lowLum / skinMed, 0.38, 1.32);

      // Lit foundation pixel under the user's real lighting:
      // Gently pulls shade depth toward foundation while honoring real 3D lighting
      const depthScale = (pigLum / skinMed) * 0.42 + 0.58;
      const shadeScale = (localShading * depthScale * skinMed) / pigLum;

      const tr = pig.r * shadeScale;
      const tg = pig.g * shadeScale;
      const tb = pig.b * shadeScale;

      // Blend low-frequency base + re-inject real high-frequency skin pores!
      const nrVal = lr * (1 - a) + tr * a + detail[d] * (1 - a * (1 - texKeep));
      const ngVal = lg * (1 - a) + tg * a + detail[d + 1] * (1 - a * (1 - texKeep));
      const nbVal = lb * (1 - a) + tb * a + detail[d + 2] * (1 - a * (1 - texKeep));

      outData[i] = clamp255(nrVal);
      outData[i + 1] = clamp255(ngVal);
      outData[i + 2] = clamp255(nbVal);
    }
  }

  if (product.finish === "dewy") {
    applyHighlighterPixels(outData, landmarks, w, h, metrics, "#fff6eb", 0.14 * intensity);
  }
}

// B. CONCEALER — Texture-Preserving Under-Eye Brightening
function applyConcealerPixels(outData, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });
  const blurPx = clamp(metrics.eyeWidth * 0.25, 5, 18);

  const leftPts = [
    ...LM.LEFT_EYE_LOWER.map((i) => pt(landmarks, i, w, h)),
    ...LM.LEFT_UNDEREYE_BOTTOM.map((i) => pt(landmarks, i, w, h)),
  ];
  const rightPts = [
    ...LM.RIGHT_EYE_LOWER.map((i) => pt(landmarks, i, w, h)),
    ...LM.RIGHT_UNDEREYE_BOTTOM.map((i) => pt(landmarks, i, w, h)),
  ];
  const bbox = getPointsBBox([...leftPts, ...rightPts], w, h, Math.ceil(blurPx * 2));

  maskCtx.clearRect(bbox.x0, bbox.y0, bbox.bw, bbox.bh);
  maskCtx.save();
  maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";
  maskCtx.beginPath();
  tracePoly(maskCtx, leftPts, true);
  maskCtx.fill();
  maskCtx.beginPath();
  tracePoly(maskCtx, rightPts, true);
  maskCtx.fill();

  maskCtx.globalCompositeOperation = "destination-out";
  for (const ring of [LM.LEFT_EYE_FULL, LM.RIGHT_EYE_FULL]) {
    maskCtx.beginPath();
    tracePoly(maskCtx, scalePoly(ring.map((i) => pt(landmarks, i, w, h)), 1.18), true);
    maskCtx.fill();
  }
  maskCtx.restore();

  const maskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  const detail = state.highFreqDetail;
  const skinMed = state.skinMedLum;
  const pigLum = Math.max(50, 0.2126 * pig.r + 0.7152 * pig.g + 0.0722 * pig.b);

  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const mAlpha = maskData[(ly * bbox.bw + lx) * 4 + 3] / 255;
      if (mAlpha < 0.008) continue;

      const gx = bbox.x0 + lx;
      const p = gy * w + gx;
      const i = p * 4;
      const d = p * 3;

      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const curLum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
      const darkGuard = clamp((curLum - skinMed * 0.38) / (skinMed * 0.25), 0, 1);

      const a = mAlpha * intensity * 0.44 * darkGuard;
      if (a < 0.004) continue;

      // Gently lift dark under-eye shadows toward concealer shade while retaining skin creases
      const targetLum = curLum * 0.72 + Math.min(235, skinMed * 1.06) * 0.28;
      const scale = targetLum / pigLum;

      outData[i] = clamp255(cr * (1 - a) + (pig.r * scale + detail[d] * 0.85) * a);
      outData[i + 1] = clamp255(cg * (1 - a) + (pig.g * scale + detail[d + 1] * 0.85) * a);
      outData[i + 2] = clamp255(cb * (1 - a) + (pig.b * scale + detail[d + 2] * 0.85) * a);
    }
  }
}

// C. BLUSH & BRONZER — Kubelka-Munk Translucent Powder Absorption + 98% Pore Retention
function applyCheekPowderPixels(outData, landmarks, w, h, metrics, layer, mode) {
  const { shade, product, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });
  const facePts = LM.FACE_OVAL.map((i) => pt(landmarks, i, w, h));
  const bbox = getPointsBBox(facePts, w, h, 8);

  maskCtx.clearRect(bbox.x0, bbox.y0, bbox.bw, bbox.bh);

  if (mode === "bronzer") {
    const rx = metrics.faceWidth * 0.16;
    const ry = metrics.faceWidth * 0.07;

    const lHollow = centroid([147, 213, 187].map((i) => pt(landmarks, i, w, h)));
    const lEar = pt(landmarks, 234, w, h);
    drawTiltedRadialMask(
      maskCtx,
      lHollow.x,
      lHollow.y,
      rx,
      ry,
      Math.atan2(lEar.y - lHollow.y, lEar.x - lHollow.x)
    );

    const rHollow = centroid([376, 433, 411].map((i) => pt(landmarks, i, w, h)));
    const rEar = pt(landmarks, 454, w, h);
    drawTiltedRadialMask(
      maskCtx,
      rHollow.x,
      rHollow.y,
      rx,
      ry,
      Math.atan2(rEar.y - rHollow.y, rEar.x - rHollow.x)
    );

    const lTemple = pt(landmarks, 54, w, h);
    const rTemple = pt(landmarks, 284, w, h);
    drawTiltedRadialMask(maskCtx, lTemple.x, lTemple.y, rx * 0.75, ry * 0.85, -0.4);
    drawTiltedRadialMask(maskCtx, rTemple.x, rTemple.y, rx * 0.75, ry * 0.85, 0.4);
  } else {
    // Sculpted upper-cheekbone blush sweep toward outer temple (never a round clown dot)
    const lApple = pt(landmarks, 50, w, h);
    const lBone = pt(landmarks, 123, w, h);
    const lOuter = pt(landmarks, 116, w, h);
    const rApple = pt(landmarks, 280, w, h);
    const rBone = pt(landmarks, 352, w, h);
    const rOuter = pt(landmarks, 345, w, h);

    const rx = metrics.faceWidth * 0.175;
    const ry = metrics.faceWidth * 0.105;

    const lCenter = {
      x: lApple.x * 0.35 + lBone.x * 0.45 + lOuter.x * 0.2,
      y: lApple.y * 0.35 + lBone.y * 0.45 + lOuter.y * 0.2,
    };
    drawTiltedRadialMask(
      maskCtx,
      lCenter.x,
      lCenter.y,
      rx,
      ry,
      Math.atan2(lOuter.y - lApple.y, lOuter.x - lApple.x)
    );

    const rCenter = {
      x: rApple.x * 0.35 + rBone.x * 0.45 + rOuter.x * 0.2,
      y: rApple.y * 0.35 + rBone.y * 0.45 + rOuter.y * 0.2,
    };
    drawTiltedRadialMask(
      maskCtx,
      rCenter.x,
      rCenter.y,
      rx,
      ry,
      Math.atan2(rOuter.y - rApple.y, rOuter.x - rApple.x)
    );
  }

  clipMaskToFaceOval(maskCtx, landmarks, w, h);

  const maskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  const low = state.baseLowData;
  const detail = state.highFreqDetail;
  const skinMed = state.skinMedLum;
  const strength = intensity * (mode === "bronzer" ? 0.44 : 0.48);
  const multMix = mode === "bronzer" ? 0.72 : 0.56;

  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const mAlpha = maskData[(ly * bbox.bw + lx) * 4 + 3] / 255;
      if (mAlpha < 0.008) continue;

      const gx = bbox.x0 + lx;
      const p = gy * w + gx;
      const i = p * 4;
      const d = p * 3;

      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const curLum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;

      // Protect beard stubble / hair / dark edges
      const darkGuard = clamp((curLum - skinMed * 0.45) / (skinMed * 0.26), 0, 1);
      const a = mAlpha * strength * darkGuard;
      if (a < 0.004) continue;

      const baseR = cr - detail[d];
      const baseG = cg - detail[d + 1];
      const baseB = cb - detail[d + 2];
      const illum = clamp((0.2126 * low[i] + 0.7152 * low[i + 1] + 0.0722 * low[i + 2]) / skinMed, 0.4, 1.3);

      // Subtractive pigment absorption + lit translucent powder scatter
      const pr = ((baseR * pig.r) / 255) * multMix + pig.r * illum * (1 - multMix);
      const pg = ((baseG * pig.g) / 255) * multMix + pig.g * illum * (1 - multMix);
      const pb = ((baseB * pig.b) / 255) * multMix + pig.b * illum * (1 - multMix);

      // Re-inject 98% of original skin pore texture so blush sits INSIDE pores
      outData[i] = clamp255(baseR * (1 - a) + pr * a + detail[d] * 0.98);
      outData[i + 1] = clamp255(baseG * (1 - a) + pg * a + detail[d + 1] * 0.98);
      outData[i + 2] = clamp255(baseB * (1 - a) + pb * a + detail[d + 2] * 0.98);
    }
  }

  if (mode === "blush" && (product.finish === "dewy" || product.finish === "shimmer")) {
    applyHighlighterPixels(outData, landmarks, w, h, metrics, "#ffe7ec", 0.14 * intensity);
  }
}

// D. HIGHLIGHTER — Specular-Gated Skin Glow (Boosts natural light-facing cheekbones only)
function applyHighlighterPixels(outData, landmarks, w, h, metrics, hex, strength) {
  const pig = hexToRgb(hex);
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });
  const facePts = LM.FACE_OVAL.map((i) => pt(landmarks, i, w, h));
  const bbox = getPointsBBox(facePts, w, h, 8);

  maskCtx.clearRect(bbox.x0, bbox.y0, bbox.bw, bbox.bh);

  const lHigh = centroid([116, 117, 123].map((i) => pt(landmarks, i, w, h)));
  const rHigh = centroid([345, 346, 352].map((i) => pt(landmarks, i, w, h)));
  const rx = metrics.faceWidth * 0.105;
  const ry = metrics.faceWidth * 0.04;
  drawTiltedRadialMask(maskCtx, lHigh.x, lHigh.y, rx, ry, -0.35);
  drawTiltedRadialMask(maskCtx, rHigh.x, rHigh.y, rx, ry, 0.35);

  const noseMid = pt(landmarks, 197, w, h);
  const noseTip = pt(landmarks, 4, w, h);
  drawTiltedRadialMask(maskCtx, noseMid.x, noseMid.y, metrics.faceWidth * 0.02, metrics.faceWidth * 0.068, 0);
  drawTiltedRadialMask(maskCtx, noseTip.x, noseTip.y, metrics.faceWidth * 0.026, metrics.faceWidth * 0.026, 0);

  clipMaskToFaceOval(maskCtx, landmarks, w, h);

  const maskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  const skinMed = state.skinMedLum;

  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const mAlpha = maskData[(ly * bbox.bw + lx) * 4 + 3] / 255;
      if (mAlpha < 0.008) continue;

      const gx = bbox.x0 + lx;
      const i = (gy * w + gx) * 4;
      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const curLum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;

      // Light catches higher-luminance points naturally rather than painting shadows white
      const lightCatch = clamp((curLum - skinMed * 0.65) / (skinMed * 0.45), 0.18, 1.2);
      const a = clamp(mAlpha * strength * lightCatch, 0, 0.55);

      // Soft optical screen reflection
      outData[i] = clamp255(cr + (255 - cr) * (pig.r / 255) * a);
      outData[i + 1] = clamp255(cg + (255 - cg) * (pig.g / 255) * a);
      outData[i + 2] = clamp255(cb + (255 - cb) * (pig.b / 255) * a);
    }
  }
}

// E. EYEBROWS — Luminance-Gated Hair Tinting (Tints brow hairs, not skin underneath)
function applyEyebrowPixels(outData, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });
  const blurPx = clamp(metrics.eyeWidth * 0.06, 1.5, 5);
  const lPts = LM.LEFT_BROW.map((i) => pt(landmarks, i, w, h));
  const rPts = LM.RIGHT_BROW.map((i) => pt(landmarks, i, w, h));
  const bbox = getPointsBBox([...lPts, ...rPts], w, h, Math.ceil(blurPx * 2 + 4));

  maskCtx.clearRect(bbox.x0, bbox.y0, bbox.bw, bbox.bh);
  maskCtx.save();
  maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";
  maskCtx.beginPath();
  tracePoly(maskCtx, lPts, true);
  maskCtx.fill();
  maskCtx.beginPath();
  tracePoly(maskCtx, rPts, true);
  maskCtx.fill();
  maskCtx.restore();

  const maskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  const skinMed = state.skinMedLum;

  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const mAlpha = maskData[(ly * bbox.bw + lx) * 4 + 3] / 255;
      if (mAlpha < 0.01) continue;

      const gx = bbox.x0 + lx;
      const i = (gy * w + gx) * 4;
      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const lum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;

      // Stronger on actual darker brow hairs, whisper-sheer on gaps between hairs
      const hairWeight = clamp(1.12 - (lum / Math.max(40, skinMed)) * 0.72, 0.22, 1.0);
      const a = mAlpha * intensity * 0.62 * hairWeight;

      const mr = (cr * pig.r) / 255;
      const mg = (cg * pig.g) / 255;
      const mb = (cb * pig.b) / 255;

      outData[i] = clamp255(cr * (1 - a) + (mr * 0.78 + pig.r * 0.22) * a);
      outData[i + 1] = clamp255(cg * (1 - a) + (mg * 0.78 + pig.g * 0.22) * a);
      outData[i + 2] = clamp255(cb * (1 - a) + (mb * 0.78 + pig.b * 0.22) * a);
    }
  }
}

// F. EYESHADOW — Vertical Lid Gradient (Richer at lash line, diffused into crease) + Crease Texture
function applyEyeshadowPixels(outData, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });
  const blurPx = clamp(metrics.eyeWidth * 0.19, 3.5, 14);

  const lLid = [
    ...LM.LEFT_EYE_UPPER.map((i) => pt(landmarks, i, w, h)),
    ...LM.LEFT_EYESHADOW_TOP.slice().reverse().map((i) => pt(landmarks, i, w, h)),
  ];
  const rLid = [
    ...LM.RIGHT_EYE_UPPER.map((i) => pt(landmarks, i, w, h)),
    ...LM.RIGHT_EYESHADOW_TOP.slice().reverse().map((i) => pt(landmarks, i, w, h)),
  ];
  const bbox = getPointsBBox([...lLid, ...rLid], w, h, Math.ceil(blurPx * 2 + 4));

  maskCtx.clearRect(bbox.x0, bbox.y0, bbox.bw, bbox.bh);
  maskCtx.save();
  maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;

  // Vertical gradient from lash line (dense) up to brow bone (fades out)
  const paintLidGrad = (lidPts, lashPt, browPt) => {
    const grad = maskCtx.createLinearGradient(lashPt.x, lashPt.y, browPt.x, browPt.y);
    grad.addColorStop(0, "rgba(255,255,255,0.95)");
    grad.addColorStop(0.55, "rgba(255,255,255,0.52)");
    grad.addColorStop(1, "rgba(255,255,255,0)");
    maskCtx.fillStyle = grad;
    maskCtx.beginPath();
    tracePoly(maskCtx, lidPts, true);
    maskCtx.fill();
  };

  paintLidGrad(lLid, pt(landmarks, 159, w, h), pt(landmarks, 27, w, h));
  paintLidGrad(rLid, pt(landmarks, 386, w, h), pt(landmarks, 257, w, h));

  maskCtx.globalCompositeOperation = "destination-out";
  maskCtx.fillStyle = "#ffffff";
  for (const ring of [LM.LEFT_EYE_FULL, LM.RIGHT_EYE_FULL]) {
    maskCtx.beginPath();
    tracePoly(maskCtx, ring.map((i) => pt(landmarks, i, w, h)), true);
    maskCtx.fill();
  }
  maskCtx.restore();

  const maskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  const low = state.baseLowData;
  const detail = state.highFreqDetail;
  const skinMed = state.skinMedLum;
  const isShimmer = product.finish === "shimmer" || product.finish === "gloss";

  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const mAlpha = maskData[(ly * bbox.bw + lx) * 4 + 3] / 255;
      if (mAlpha < 0.008) continue;

      const gx = bbox.x0 + lx;
      const p = gy * w + gx;
      const i = p * 4;
      const d = p * 3;

      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const baseR = cr - detail[d];
      const baseG = cg - detail[d + 1];
      const baseB = cb - detail[d + 2];

      const illum = clamp((0.2126 * low[i] + 0.7152 * low[i + 1] + 0.0722 * low[i + 2]) / skinMed, 0.35, 1.3);
      const a = mAlpha * intensity * 0.62;

      const pr = ((baseR * pig.r) / 255) * 0.58 + pig.r * illum * 0.42;
      const pg = ((baseG * pig.g) / 255) * 0.58 + pig.g * illum * 0.42;
      const pb = ((baseB * pig.b) / 255) * 0.58 + pig.b * illum * 0.42;

      let outR = baseR * (1 - a) + pr * a + detail[d] * 0.94;
      let outG = baseG * (1 - a) + pg * a + detail[d + 1] * 0.94;
      let outB = baseB * (1 - a) + pb * a + detail[d + 2] * 0.94;

      if (isShimmer && illum > 0.85) {
        const spec = (illum - 0.85) * mAlpha * intensity * 45;
        outR += spec;
        outG += spec;
        outB += spec;
      }

      outData[i] = clamp255(outR);
      outData[i + 1] = clamp255(outG);
      outData[i + 2] = clamp255(outB);
    }
  }
}

// G. KAJAL — Tapered Lower Waterline & Lash-Root Optical Absorption
function applyKajalPixels(outData, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const isSmoked = state.kajalStyle === "smoked";
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });

  const eyePts = [
    ...LM.LEFT_EYE_FULL.map((i) => pt(landmarks, i, w, h)),
    ...LM.RIGHT_EYE_FULL.map((i) => pt(landmarks, i, w, h)),
  ];
  const bbox = getPointsBBox(eyePts, w, h, Math.ceil(metrics.eyeWidth * 0.35));
  maskCtx.clearRect(bbox.x0, bbox.y0, bbox.bw, bbox.bh);

  const drawWaterline = (lowerIdx, eyeFullIdx) => {
    const center = centroid(eyeFullIdx.map((i) => pt(landmarks, i, w, h)));
    const pts = lowerIdx.map((i) => {
      const p = pt(landmarks, i, w, h);
      const dx = p.x - center.x;
      const dy = p.y - center.y;
      const d = Math.hypot(dx, dy) || 1;
      const push = metrics.eyeWidth * (isSmoked ? 0.032 : 0.018);
      return { x: p.x + (dx / d) * push, y: p.y + (dy / d) * push };
    });

    maskCtx.save();
    maskCtx.lineCap = "round";
    maskCtx.lineJoin = "round";
    maskCtx.strokeStyle = "#ffffff";
    maskCtx.filter = `blur(${Math.max(0.85, metrics.eyeWidth * (isSmoked ? 0.068 : 0.024)).toFixed(1)}px)`;

    for (let i = 0; i < pts.length - 1; i++) {
      const t = i / (pts.length - 1);
      const thickness =
        metrics.eyeWidth * (isSmoked ? 0.088 * (1 - 0.56 * t) : 0.046 * (1 - 0.60 * t));
      maskCtx.lineWidth = Math.max(1.0, thickness);
      maskCtx.beginPath();
      maskCtx.moveTo(pts[i].x, pts[i].y);
      maskCtx.lineTo(pts[i + 1].x, pts[i + 1].y);
      maskCtx.stroke();
    }
    maskCtx.restore();
  };

  drawWaterline(LM.LEFT_EYE_LOWER, LM.LEFT_EYE_FULL);
  drawWaterline(LM.RIGHT_EYE_LOWER, LM.RIGHT_EYE_FULL);

  // Never tint the sclera/iris inside the eye opening
  maskCtx.save();
  maskCtx.globalCompositeOperation = "destination-out";
  maskCtx.fillStyle = "#ffffff";
  for (const ring of [LM.LEFT_EYE_FULL, LM.RIGHT_EYE_FULL]) {
    maskCtx.beginPath();
    tracePoly(maskCtx, scalePoly(ring.map((i) => pt(landmarks, i, w, h)), 0.94), true);
    maskCtx.fill();
  }
  maskCtx.restore();

  const maskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  const detail = state.highFreqDetail;

  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const mAlpha = maskData[(ly * bbox.bw + lx) * 4 + 3] / 255;
      if (mAlpha < 0.01) continue;

      const gx = bbox.x0 + lx;
      const p = gy * w + gx;
      const i = p * 4;
      const d = p * 3;

      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const a = mAlpha * intensity * 0.86;

      // Optical dark kohl absorption preserving micro lash texture
      const absR = (cr * pig.r) / 255;
      const absG = (cg * pig.g) / 255;
      const absB = (cb * pig.b) / 255;

      outData[i] = clamp255(cr * (1 - a) + (absR * 0.42 + pig.r * 0.58) * a + detail[d] * 0.25 * a);
      outData[i + 1] = clamp255(cg * (1 - a) + (absG * 0.42 + pig.g * 0.58) * a + detail[d + 1] * 0.25 * a);
      outData[i + 2] = clamp255(cb * (1 - a) + (absB * 0.42 + pig.b * 0.58) * a + detail[d + 2] * 0.25 * a);
    }
  }
}

// H. EYELINER — Lash-Line Tapered Optical Ink + Anatomically Aligned Wing
function applyEyelinerPixels(outData, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const style = state.eyelinerStyle;
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });

  const eyePts = [
    ...LM.LEFT_EYE_FULL.map((i) => pt(landmarks, i, w, h)),
    ...LM.RIGHT_EYE_FULL.map((i) => pt(landmarks, i, w, h)),
  ];
  const bbox = getPointsBBox(eyePts, w, h, Math.ceil(metrics.eyeWidth * 0.45));
  maskCtx.clearRect(bbox.x0, bbox.y0, bbox.bw, bbox.bh);

  const drawUpperLiner = (upperIdx, lowerOuterIdx, browTailIdx, eyeFullIdx) => {
    const center = centroid(eyeFullIdx.map((i) => pt(landmarks, i, w, h)));
    const rawPts = upperIdx.map((i) => pt(landmarks, i, w, h));
    const eyeW = dist(rawPts[0], rawPts[rawPts.length - 1]);

    const pts = rawPts.map((p) => {
      const dx = p.x - center.x;
      const dy = p.y - center.y;
      const d = Math.hypot(dx, dy) || 1;
      return { x: p.x + (dx / d) * eyeW * 0.018, y: p.y + (dy / d) * eyeW * 0.022 };
    });

    const maxThick =
      style === "cat" ? eyeW * 0.088 : style === "wing" ? eyeW * 0.062 : eyeW * 0.048;

    maskCtx.save();
    maskCtx.fillStyle = "#ffffff";
    maskCtx.filter = `blur(${Math.max(0.6, eyeW * 0.015).toFixed(1)}px)`;

    const outerTop = [];
    for (let i = 0; i < pts.length; i++) {
      const t = i / (pts.length - 1);
      const thick = maxThick * Math.pow(1 - t * 0.85, 0.92);
      outerTop.push({ x: pts[i].x, y: pts[i].y - thick });
    }

    if (style === "wing" || style === "cat") {
      const outerCorner = pts[0];
      const lowerNext = pt(landmarks, lowerOuterIdx, w, h);
      const browTail = pt(landmarks, browTailIdx, w, h);

      const v1x = outerCorner.x - lowerNext.x;
      const v1y = outerCorner.y - lowerNext.y;
      const l1 = Math.hypot(v1x, v1y) || 1;

      const v2x = browTail.x - outerCorner.x;
      const v2y = browTail.y - outerCorner.y;
      const l2 = Math.hypot(v2x, v2y) || 1;

      let wx = (v1x / l1) * 0.55 + (v2x / l2) * 0.45;
      let wy = (v1y / l1) * 0.55 + (v2y / l2) * 0.45;
      const wl = Math.hypot(wx, wy) || 1;
      wx /= wl;
      wy /= wl;

      const wingLen = eyeW * (style === "cat" ? 0.28 : 0.17);
      const wingTip = {
        x: outerCorner.x + wx * wingLen,
        y: outerCorner.y + wy * wingLen,
      };

      maskCtx.beginPath();
      maskCtx.moveTo(wingTip.x, wingTip.y);
      traceSmoothCurve(maskCtx, outerTop);
      for (let i = pts.length - 1; i >= 0; i--) maskCtx.lineTo(pts[i].x, pts[i].y);
      maskCtx.closePath();
      maskCtx.fill();
    } else {
      maskCtx.beginPath();
      traceSmoothCurve(maskCtx, outerTop);
      for (let i = pts.length - 1; i >= 0; i--) maskCtx.lineTo(pts[i].x, pts[i].y);
      maskCtx.closePath();
      maskCtx.fill();
    }
    maskCtx.restore();
  };

  drawUpperLiner(LM.LEFT_EYE_UPPER, 7, 70, LM.LEFT_EYE_FULL);
  drawUpperLiner(LM.RIGHT_EYE_UPPER, 249, 300, LM.RIGHT_EYE_FULL);

  maskCtx.save();
  maskCtx.globalCompositeOperation = "destination-out";
  maskCtx.fillStyle = "#ffffff";
  for (const ring of [LM.LEFT_EYE_FULL, LM.RIGHT_EYE_FULL]) {
    maskCtx.beginPath();
    tracePoly(maskCtx, scalePoly(ring.map((i) => pt(landmarks, i, w, h)), 0.94), true);
    maskCtx.fill();
  }
  maskCtx.restore();

  const maskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  const isGloss = product.finish === "gloss";

  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const mAlpha = maskData[(ly * bbox.bw + lx) * 4 + 3] / 255;
      if (mAlpha < 0.01) continue;

      const gx = bbox.x0 + lx;
      const i = (gy * w + gx) * 4;
      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];

      const a = mAlpha * intensity * 0.9;
      const glossLift = isGloss ? 14 * mAlpha : 0;

      outData[i] = clamp255(cr * (1 - a) + (pig.r + glossLift) * a);
      outData[i + 1] = clamp255(cg * (1 - a) + (pig.g + glossLift) * a);
      outData[i + 2] = clamp255(cb * (1 - a) + (pig.b + glossLift) * a);
    }
  }
}

// I. LIPSTICK, LIP GLOSS & LIP LINER — 3D Luminance-Mapped Pigment + Real Lip Crease Texture!
function applyLipPixels(outData, landmarks, w, h, metrics, layer, mode) {
  const { shade, product, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });

  const outerPts = LM.LIPS_OUTER.map((i) => pt(landmarks, i, w, h));
  const innerPts = LM.LIPS_INNER.map((i) => pt(landmarks, i, w, h));
  const lipH = dist(pt(landmarks, 0, w, h), pt(landmarks, 17, w, h));
  const lipW = dist(pt(landmarks, 61, w, h), pt(landmarks, 291, w, h));
  const blurPx = clamp(lipH * (mode === "liner" ? 0.045 : 0.068), 1.3, 6.0);
  const bbox = getPointsBBox(outerPts, w, h, Math.ceil(blurPx * 2 + 6));

  maskCtx.clearRect(bbox.x0, bbox.y0, bbox.bw, bbox.bh);
  maskCtx.save();
  maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;

  if (mode === "liner") {
    maskCtx.strokeStyle = "#ffffff";
    maskCtx.lineWidth = Math.max(1.4, lipW * 0.032);
    maskCtx.lineJoin = "round";
    maskCtx.beginPath();
    tracePoly(maskCtx, outerPts, true);
    maskCtx.stroke();
  } else {
    maskCtx.fillStyle = "#ffffff";
    maskCtx.beginPath();
    tracePoly(maskCtx, outerPts, true);
    tracePoly(maskCtx, innerPts, true);
    maskCtx.fill("evenodd");
  }
  maskCtx.restore();

  const maskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  const orig = state.baseOrigData;
  const low = state.baseLowData;
  const detail = state.highFreqDetail;

  // Step 1: Compute true median luminance of the user's lips for 3D shading normalization
  const lipLums = [];
  for (let ly = 0; ly < bbox.bh; ly += 2) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx += 2) {
      if (maskData[(ly * bbox.bw + lx) * 4 + 3] > 140) {
        const i = (gy * w + (bbox.x0 + lx)) * 4;
        lipLums.push(0.2126 * low[i] + 0.7152 * low[i + 1] + 0.0722 * low[i + 2]);
      }
    }
  }
  lipLums.sort((a, b) => a - b);
  const lipMedLum = lipLums.length ? Math.max(38, lipLums[Math.floor(lipLums.length * 0.52)]) : 110;

  const finish = mode === "gloss" ? "gloss" : mode === "liner" ? "matte" : product.finish;
  const coverage =
    finish === "gloss" ? 0.54 : finish === "satin" ? 0.74 : mode === "liner" ? 0.64 : 0.82;
  const texKeep = finish === "gloss" ? 0.72 : finish === "satin" ? 0.84 : 0.92;
  const specMul = finish === "gloss" ? 62 : finish === "satin" ? 28 : 8;
  const shadeGamma = finish === "gloss" ? 0.96 : 0.90;

  // Center of lower lip for natural subtle wet highlight catch (gloss & satin only)
  const lowerCushion = {
    x: (pt(landmarks, 17, w, h).x + pt(landmarks, 14, w, h).x) / 2,
    y: (pt(landmarks, 17, w, h).y + pt(landmarks, 14, w, h).y) / 2,
  };
  const cushionRx = Math.max(8, lipW * 0.24);
  const cushionRy = Math.max(4, lipH * 0.16);

  // Step 2: Per-pixel 3D physically shaded pigment + real lip crease texture re-injection
  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const mAlpha = maskData[(ly * bbox.bw + lx) * 4 + 3] / 255;
      if (mAlpha < 0.008) continue;

      const gx = bbox.x0 + lx;
      const p = gy * w + gx;
      const i = p * 4;
      const d = p * 3;

      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];

      const origLum = 0.2126 * orig[i] + 0.7152 * orig[i + 1] + 0.0722 * orig[i + 2];
      const lowLum = 0.2126 * low[i] + 0.7152 * low[i + 1] + 0.0722 * low[i + 2];

      // Real 3D lip curvature lighting (darker corners, fuller lower lip)
      const shading = Math.pow(clamp(lowLum / lipMedLum, 0.28, 1.38), shadeGamma);

      // Preserve genuine existing specular highlights on the user's real lip surface
      const origSpec = clamp((origLum - lipMedLum * 1.14) / 85, 0, 1);
      let specular = origSpec * specMul;

      // For gloss, add soft organic wet reflection strictly on the lower-lip cushion curve
      if (finish === "gloss" && shading > 0.85) {
        const nx = (gx - lowerCushion.x) / cushionRx;
        const ny = (gy - lowerCushion.y) / cushionRy;
        const d2 = nx * nx + ny * ny;
        if (d2 < 1) {
          specular += Math.pow(1 - d2, 2.2) * 38 * intensity * mAlpha;
        }
      }

      // Physically lit lipstick pigment + original fine vertical lip creases
      const tr = pig.r * shading + detail[d] * texKeep + specular;
      const tg = pig.g * shading + detail[d + 1] * texKeep + specular;
      const tb = pig.b * shading + detail[d + 2] * texKeep + specular;

      // Organic soft coverage blend
      const a = clamp(mAlpha * intensity * coverage, 0, 0.92);

      outData[i] = clamp255(cr * (1 - a) + tr * a);
      outData[i + 1] = clamp255(cg * (1 - a) + tg * a);
      outData[i + 2] = clamp255(cb * (1 - a) + tb * a);
    }
  }
}

// Master Pixel-Accurate Compositor
function renderMakeupLook() {
  if (!state.landmarks || !state.baseCanvas.width || !state.baseOrigData) return;

  const w = state.baseCanvas.width;
  const h = state.baseCanvas.height;
  state.renderedCanvas.width = w;
  state.renderedCanvas.height = h;
  state.maskCanvas.width = w;
  state.maskCanvas.height = h;

  const ctx = state.renderedCanvas.getContext("2d", { willReadFrequently: true });
  const outImg = ctx.createImageData(w, h);
  outImg.data.set(state.baseOrigData);
  const outData = outImg.data;

  const lm = state.landmarks;
  const metrics = getFaceMetrics(lm, w, h);
  const layers = state.activeLayers;

  if (layers.foundation) applyFoundationPixels(outData, lm, w, h, metrics, layers.foundation);
  if (layers.concealer) applyConcealerPixels(outData, lm, w, h, metrics, layers.concealer);
  if (layers.compact_powder) applyFoundationPixels(outData, lm, w, h, metrics, layers.compact_powder);
  if (layers.bronzer_contour) applyCheekPowderPixels(outData, lm, w, h, metrics, layers.bronzer_contour, "bronzer");
  if (layers.face_palette) applyCheekPowderPixels(outData, lm, w, h, metrics, layers.face_palette, "blush");
  if (layers.blush) applyCheekPowderPixels(outData, lm, w, h, metrics, layers.blush, "blush");
  if (layers.highlighter) {
    applyHighlighterPixels(
      outData,
      lm,
      w,
      h,
      metrics,
      layers.highlighter.shade.hex,
      0.32 * layers.highlighter.intensity
    );
  }
  if (layers.eyebrow) applyEyebrowPixels(outData, lm, w, h, metrics, layers.eyebrow);
  if (layers.eyeshadow) applyEyeshadowPixels(outData, lm, w, h, metrics, layers.eyeshadow);
  if (layers.kajal) applyKajalPixels(outData, lm, w, h, metrics, layers.kajal);
  if (layers.eyeliner) applyEyelinerPixels(outData, lm, w, h, metrics, layers.eyeliner);
  if (layers.lip_liner) applyLipPixels(outData, lm, w, h, metrics, layers.lip_liner, "liner");
  if (layers.lipstick) applyLipPixels(outData, lm, w, h, metrics, layers.lipstick, "lipstick");
  if (layers.lip_gloss) applyLipPixels(outData, lm, w, h, metrics, layers.lip_gloss, "gloss");

  ctx.putImageData(outImg, 0, 0);
  drawVisibleTryonCanvas();
}

// ----------------------------------------------------------------------------
// 8. RETINA ZOOM, PAN & HAIRLINE SPLIT RENDERING
// ----------------------------------------------------------------------------
function clampPan() {
  const stageW = el.tryonStage.clientWidth || 1;
  const stageH = el.tryonStage.clientHeight || 1;
  const imgW = state.baseCanvas.width || 1;
  const imgH = state.baseCanvas.height || 1;

  if (state.zoom <= 1.02) {
    state.panX = 0;
    state.panY = 0;
    return;
  }

  const fitScale = Math.min(stageW / imgW, stageH / imgH);
  const drawW = imgW * fitScale * state.zoom;
  const drawH = imgH * fitScale * state.zoom;

  // Always allow moving around freely when zoomed so lips, eyes & cheeks can be centered
  const zoomTravel = (state.zoom - 1) / state.zoom;
  const maxPanX = Math.max((drawW - stageW) / 2, drawW * 0.42 * zoomTravel);
  const maxPanY = Math.max((drawH - stageH) / 2, drawH * 0.42 * zoomTravel);

  state.panX = clamp(state.panX, -maxPanX, maxPanX);
  state.panY = clamp(state.panY, -maxPanY, maxPanY);
}

function updateZoomUI() {
  const zoomed = state.zoom > 1.04;
  el.tryonStage.classList.toggle("is-zoomed", zoomed);
  el.zoomPillBtn.classList.toggle("zoomed", zoomed);
  el.zoomPillText.textContent = zoomed ? `${state.zoom.toFixed(1)}× · Reset` : "Zoom";
}

function setZoomAroundPoint(newZoom, clientX, clientY) {
  const rect = el.tryonStage.getBoundingClientRect();
  const prevZoom = state.zoom;
  const nextZoom = clamp(newZoom, 1, 3.5);
  if (Math.abs(nextZoom - prevZoom) < 0.001) return;

  if (nextZoom <= 1.02) {
    state.zoom = 1;
    state.panX = 0;
    state.panY = 0;
  } else {
    const cx = clientX - rect.left - rect.width / 2;
    const cy = clientY - rect.top - rect.height / 2;
    const factor = nextZoom / prevZoom;
    state.panX = cx - (cx - state.panX) * factor;
    state.panY = cy - (cy - state.panY) * factor;
    state.zoom = nextZoom;
    clampPan();
  }

  updateZoomUI();
  drawVisibleTryonCanvas();
}

function drawVisibleTryonCanvas() {
  const imgW = state.baseCanvas.width;
  const imgH = state.baseCanvas.height;
  if (!imgW || !imgH) return;

  const stageW = el.tryonStage.clientWidth;
  const stageH = el.tryonStage.clientHeight;
  if (!stageW || !stageH) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(stageW * dpr);
  const targetH = Math.round(stageH * dpr);

  if (el.tryonCanvas.width !== targetW || el.tryonCanvas.height !== targetH) {
    el.tryonCanvas.width = targetW;
    el.tryonCanvas.height = targetH;
  }

  clampPan();
  const fitScale = Math.min(stageW / imgW, stageH / imgH);
  const drawW = imgW * fitScale * state.zoom;
  const drawH = imgH * fitScale * state.zoom;
  const dx = (stageW - drawW) / 2 + state.panX;
  const dy = (stageH - drawH) / 2 + state.panY;

  const ctx = el.tryonCanvas.getContext("2d");
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.clearRect(0, 0, stageW, stageH);

  if (state.bareMode) {
    ctx.drawImage(state.baseCanvas, dx, dy, drawW, drawH);
    el.splitHandle.classList.remove("active");
    el.labelBefore.classList.remove("hidden");
    el.labelAfter.classList.add("hidden");
    ctx.restore();
    return;
  }

  if (state.splitEnabled) {
    const splitX = stageW * state.splitRatio;

    // Left: Bare original face
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, stageH);
    ctx.clip();
    ctx.drawImage(state.baseCanvas, dx, dy, drawW, drawH);
    ctx.restore();

    // Right: Makeup look
    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, stageW - splitX, stageH);
    ctx.clip();
    ctx.drawImage(state.renderedCanvas, dx, dy, drawW, drawH);
    ctx.restore();

    el.splitHandle.classList.add("active");
    el.splitHandle.style.left = `${(state.splitRatio * 100).toFixed(2)}%`;
    el.labelBefore.classList.remove("hidden");
    el.labelAfter.classList.remove("hidden");
  } else {
    ctx.drawImage(state.renderedCanvas, dx, dy, drawW, drawH);
    el.splitHandle.classList.remove("active");
    el.labelBefore.classList.add("hidden");
    el.labelAfter.classList.add("hidden");
  }

  ctx.restore();
}

// ----------------------------------------------------------------------------
// 9. MEDIAPIPE & CATALOG LOADING
// ----------------------------------------------------------------------------
function refreshReadyPill() {
  if (state.modelReady && state.catalogReady) {
    el.readyPill.textContent = "Ready";
    el.readyPill.classList.add("ok");
  } else if (state.modelReady) {
    el.readyPill.textContent = "Loading shades...";
  } else {
    el.readyPill.textContent = "Loading AI...";
  }
}

async function initFaceLandmarker() {
  try {
    let visionMod;
    try {
      visionMod = await import(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs"
      );
    } catch {
      visionMod = await import("https://esm.sh/@mediapipe/tasks-vision@0.10.14");
    }

    const { FaceLandmarker, FilesetResolver } = visionMod;
    const filesetResolver = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);

    try {
      state.faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
        baseOptions: { modelAssetPath: MEDIAPIPE_MODEL_URL, delegate: "GPU" },
        runningMode: "IMAGE",
        numFaces: 1,
        minFaceDetectionConfidence: 0.55,
        minFacePresenceConfidence: 0.55,
      });
    } catch {
      state.faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
        baseOptions: { modelAssetPath: MEDIAPIPE_MODEL_URL, delegate: "CPU" },
        runningMode: "IMAGE",
        numFaces: 1,
      });
    }

    state.modelReady = true;
    refreshReadyPill();
  } catch (err) {
    console.error("Face AI load error:", err);
    el.readyPill.textContent = "AI Offline";
  }
}

async function loadCatalog() {
  try {
    const resp = await fetch("products.json", { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.catalog = await resp.json();
    state.catalogReady = true;
    refreshReadyPill();
  } catch (err) {
    console.error("Catalog load error:", err);
    el.protocolWarning.classList.remove("hidden");
  }
}

// ----------------------------------------------------------------------------
// 10. CAMERA STREAM & LIVE WHITE-LIGHT GATE
// ----------------------------------------------------------------------------
function setMicroDot(dotEl, diagEl, ok, msg) {
  dotEl.classList.remove("pass", "fail");
  dotEl.classList.add(ok ? "pass" : "fail");
  diagEl.textContent = msg;
}

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert("Camera requires HTTPS or localhost. Use Upload Selfie or run via localhost.");
    return;
  }

  stopCamera();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: state.facingMode,
        width: { ideal: 1920 },
        height: { ideal: 1080 },
      },
      audio: false,
    });
    state.stream = stream;

    // Enable continuous autofocus, exposure & white-balance where supported (Android Chrome / Pixel)
    const videoTrack = stream.getVideoTracks()[0];
    if (videoTrack && typeof videoTrack.getCapabilities === "function") {
      try {
        const caps = videoTrack.getCapabilities();
        const adv = {};
        if (caps.focusMode && caps.focusMode.includes("continuous")) adv.focusMode = "continuous";
        if (caps.exposureMode && caps.exposureMode.includes("continuous")) adv.exposureMode = "continuous";
        if (caps.whiteBalanceMode && caps.whiteBalanceMode.includes("continuous")) adv.whiteBalanceMode = "continuous";
        if (Object.keys(adv).length) {
          await videoTrack.applyConstraints({ advanced: [adv] });
        }
      } catch (focusErr) {
        console.debug("Optional camera autofocus constraints skipped:", focusErr);
      }
    }

    el.cameraVideo.srcObject = stream;
    el.cameraVideo.classList.toggle("mirrored", state.facingMode === "user");
    await el.cameraVideo.play();

    el.cameraPlaceholder.classList.add("hidden");
    el.cameraHud.classList.remove("hidden");
    el.livePrompt.textContent = "Center your face under white light";
    startLiveAnalysisLoop();
  } catch (err) {
    console.error("Camera error:", err);
    alert("Camera permission was blocked. Please allow camera access or tap Upload Selfie.");
  }
}

function stopCamera() {
  if (state.liveLoopTimer) {
    clearInterval(state.liveLoopTimer);
    state.liveLoopTimer = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
}

const liveProbeCanvas = document.createElement("canvas");

function startLiveAnalysisLoop() {
  if (state.liveLoopTimer) clearInterval(state.liveLoopTimer);

  state.liveLoopTimer = setInterval(() => {
    if (state.liveBusy || !state.faceLandmarker || !state.stream) return;
    if (el.cameraVideo.readyState < 2) return;

    state.liveBusy = true;
    try {
      const vw = el.cameraVideo.videoWidth;
      const vh = el.cameraVideo.videoHeight;
      if (!vw || !vh) return;

      const scale = 320 / vw;
      liveProbeCanvas.width = 320;
      liveProbeCanvas.height = Math.round(vh * scale);
      const pctx = liveProbeCanvas.getContext("2d", { willReadFrequently: true });
      pctx.save();
      if (state.facingMode === "user") {
        pctx.translate(liveProbeCanvas.width, 0);
        pctx.scale(-1, 1);
      }
      pctx.drawImage(el.cameraVideo, 0, 0, liveProbeCanvas.width, liveProbeCanvas.height);
      pctx.restore();

      const res = state.faceLandmarker.detect(liveProbeCanvas);
      if (!res.faceLandmarks || !res.faceLandmarks.length) {
        state.lastGatePass = false;
        setMicroDot(el.dotFace, el.diagFace, false, "No face detected");
        el.ovalStroke.setAttribute("stroke", "rgba(255,255,255,0.55)");
        el.livePrompt.className = "live-prompt-pill";
        el.livePrompt.textContent = "Center your face inside the oval";
        updateCaptureButton(false);
        return;
      }

      const ev = evaluateFrameAndLighting(
        liveProbeCanvas,
        res.faceLandmarks[0],
        el.whitePaperToggle.checked
      );
      state.lastGatePass = ev.allPass;

      setMicroDot(el.dotFace, el.diagFace, ev.faceOk, ev.faceMsg);
      setMicroDot(el.dotWhite, el.diagWhite, ev.whiteLightOk, ev.whiteLightMsg);
      setMicroDot(el.dotEven, el.diagEven, ev.evenOk, ev.evenMsg);
      setMicroDot(el.dotExposure, el.diagExposure, ev.exposureOk, ev.exposureMsg);

      if (ev.allPass) {
        el.ovalStroke.setAttribute("stroke", "#10b981");
        el.livePrompt.className = "live-prompt-pill ready";
        el.livePrompt.textContent = `White light verified (${ev.illuminant.cct}K) · Tap to capture`;
      } else {
        el.ovalStroke.setAttribute("stroke", "#f59e0b");
        el.livePrompt.className = "live-prompt-pill warn";
        el.livePrompt.textContent = !ev.faceOk
          ? ev.faceMsg
          : !ev.whiteLightOk
          ? ev.whiteLightMsg
          : !ev.evenOk
          ? ev.evenMsg
          : ev.exposureMsg;
      }

      updateCaptureButton(ev.allPass);
    } finally {
      state.liveBusy = false;
    }
  }, 220);
}

function updateCaptureButton(allPass) {
  const override = el.demoOverrideToggle.checked;
  el.captureBtn.classList.remove("ready", "override");
  if (allPass) {
    el.captureBtn.disabled = false;
    el.captureBtn.classList.add("ready");
  } else if (override && state.stream) {
    el.captureBtn.disabled = false;
    el.captureBtn.classList.add("override");
  } else {
    el.captureBtn.disabled = true;
  }
}

// ----------------------------------------------------------------------------
// 11. CAPTURE / UPLOAD & HIGH-RES SCAN
// ----------------------------------------------------------------------------
function showLoader(msg) {
  el.loaderText.textContent = msg;
  el.scanLoader.classList.remove("hidden");
}

function hideLoader() {
  el.scanLoader.classList.add("hidden");
}

// Auto-crop full-resolution photo tightly around the face (removes excess room/torso & black bars)
function autoCropToFacePortrait(sourceCanvas, sourceLandmarks) {
  const sw = sourceCanvas.width;
  const sh = sourceCanvas.height;

  let minX = sw,
    maxX = 0,
    minY = sh,
    maxY = 0;
  for (const idx of LM.FACE_OVAL) {
    const px = sourceLandmarks[idx].x * sw;
    const py = sourceLandmarks[idx].y * sh;
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
  }

  const faceW = Math.max(40, maxX - minX);
  const faceH = Math.max(40, maxY - minY);
  const fcx = (minX + maxX) / 2;
  const fcy = (minY + maxY) / 2;

  // Match mobile/desktop portrait stage ratio so photo fills the viewport cleanly without side bars
  const isDesktop = window.innerWidth >= 900;
  const estStageW = isDesktop ? Math.max(420, window.innerWidth - 440) : window.innerWidth;
  const estStageH = isDesktop ? window.innerHeight : window.innerHeight * 0.56;
  const targetAspect = clamp(estStageW / Math.max(1, estStageH), 0.72, 0.96);

  // Balanced portrait framing (~38-40% face height): full hair headroom + neck/shoulders without excess room
  let cropH = Math.max(faceH * 2.55, (faceW * 2.35) / targetAspect);
  let cropW = cropH * targetAspect;

  // Keep crop strictly inside source image dimensions
  if (cropW > sw) {
    cropW = sw;
    cropH = cropW / targetAspect;
  }
  if (cropH > sh) {
    cropH = sh;
    cropW = Math.min(sw, cropH * targetAspect);
  }

  // Place face center at ~46% from top so hair clears the top bar and chin/neck stay clear of bottom controls
  let cropX = fcx - cropW / 2;
  let cropY = fcy - cropH * 0.46;
  cropX = clamp(cropX, 0, Math.max(0, sw - cropW));
  cropY = clamp(cropY, 0, Math.max(0, sh - cropH));

  // Render crisp cropped portrait onto state.baseCanvas (up to 1080px on longest side)
  const outScale = Math.min(1, 1080 / Math.max(cropW, cropH));
  const outW = Math.max(240, Math.round(cropW * outScale));
  const outH = Math.max(240, Math.round(cropH * outScale));

  state.baseCanvas.width = outW;
  state.baseCanvas.height = outH;
  const bctx = state.baseCanvas.getContext("2d", { willReadFrequently: true });
  bctx.imageSmoothingEnabled = true;
  bctx.imageSmoothingQuality = "high";
  bctx.clearRect(0, 0, outW, outH);
  bctx.drawImage(sourceCanvas, cropX, cropY, cropW, cropH, 0, 0, outW, outH);

  // Re-run FaceLandmarker on the tight portrait for razor-sharp lip/eye alignment
  const refined = state.faceLandmarker.detect(state.baseCanvas);
  if (refined.faceLandmarks && refined.faceLandmarks.length) {
    return refined.faceLandmarks[0];
  }

  // Mathematical fallback remapping if re-detect misses
  return sourceLandmarks.map((pt) => ({
    x: (pt.x * sw - cropX) / cropW,
    y: (pt.y * sh - cropY) / cropH,
    z: pt.z,
  }));
}

async function captureFromCamera() {
  if (!state.stream || !state.faceLandmarker) return;
  showLoader("Focusing & framing your face...");

  // Brief autofocus nudge right before grabbing high-res frame
  const videoTrack = state.stream.getVideoTracks()[0];
  if (videoTrack && typeof videoTrack.getCapabilities === "function") {
    try {
      const caps = videoTrack.getCapabilities();
      if (caps.focusMode && caps.focusMode.includes("continuous")) {
        await videoTrack.applyConstraints({ advanced: [{ focusMode: "continuous" }] });
      }
    } catch {}
  }
  await new Promise((r) => setTimeout(r, 80));

  // Grab FULL native resolution frame before cropping so cropped face stays crisp!
  const rawCanvas = document.createElement("canvas");
  const vw = el.cameraVideo.videoWidth;
  const vh = el.cameraVideo.videoHeight;
  const rawScale = Math.min(1, 1920 / Math.max(vw, vh));
  rawCanvas.width = Math.round(vw * rawScale);
  rawCanvas.height = Math.round(vh * rawScale);

  const rctx = rawCanvas.getContext("2d", { willReadFrequently: true });
  rctx.save();
  if (state.facingMode === "user") {
    rctx.translate(rawCanvas.width, 0);
    rctx.scale(-1, 1);
  }
  rctx.drawImage(el.cameraVideo, 0, 0, rawCanvas.width, rawCanvas.height);
  rctx.restore();

  await finalizeSelfieScan(rawCanvas, false);
}

async function handlePhotoUpload(file) {
  if (!file) return;
  if (!state.faceLandmarker) {
    alert("Face AI is still loading — please wait 2 seconds and try again.");
    return;
  }

  showLoader("Scanning & framing uploaded selfie...");
  const img = new Image();
  const url = URL.createObjectURL(file);

  img.onload = async () => {
    URL.revokeObjectURL(url);
    const rawCanvas = document.createElement("canvas");
    const rawScale = Math.min(1, 1920 / Math.max(img.naturalWidth, img.naturalHeight));
    rawCanvas.width = Math.round(img.naturalWidth * rawScale);
    rawCanvas.height = Math.round(img.naturalHeight * rawScale);
    const rctx = rawCanvas.getContext("2d", { willReadFrequently: true });
    rctx.drawImage(img, 0, 0, rawCanvas.width, rawCanvas.height);
    await finalizeSelfieScan(rawCanvas, true);
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    hideLoader();
    alert("Could not load that image.");
  };
  img.src = url;
}

async function finalizeSelfieScan(rawCanvas, fromUpload) {
  try {
    const res = state.faceLandmarker.detect(rawCanvas);
    if (!res.faceLandmarks || !res.faceLandmarks.length) {
      hideLoader();
      alert("No clear face detected. Please face the camera directly in good white light.");
      return;
    }

    const rawLandmarks = res.faceLandmarks[0];
    // Evaluate lighting on the full scene first (preserves white-paper & background neutral references)
    const ev = evaluateFrameAndLighting(
      rawCanvas,
      rawLandmarks,
      el.whitePaperToggle.checked
    );

    if (fromUpload && !ev.whiteLightOk && !el.demoOverrideToggle.checked) {
      const ok = confirm(
        `Lighting note: ${ev.whiteLightMsg}.\n\nFor the truest SUGAR shade match, use a photo clicked under neutral white light.\n\nPress OK to continue anyway, or Cancel to choose another photo.`
      );
      if (!ok) {
        hideLoader();
        return;
      }
    }

    stopCamera();

    // Auto-crop tightly around the face & re-detect landmarks at maximum resolution
    const croppedLandmarks = autoCropToFacePortrait(rawCanvas, rawLandmarks);

    const tone = classifySkinTone(ev.skinLab);
    const hex = rgbToHex(ev.skinRgb.r, ev.skinRgb.g, ev.skinRgb.b);

    state.landmarks = croppedLandmarks;
    state.skinProfile = {
      ...tone,
      hex,
      rgb: ev.skinRgb,
      lab: ev.skinLab,
      cct: ev.illuminant.cct,
      whiteLightVerified: ev.whiteLightOk,
    };

    // Build Frequency Separation cache on the tightly cropped portrait
    buildFrequencyCache(croppedLandmarks);

    // Reset studio cleanly
    state.activeLayers = {};
    state.focusedLayer = null;
    state.splitEnabled = false;
    state.bareMode = false;
    state.zoom = 1;
    state.panX = 0;
    state.panY = 0;
    state.activeTab = "for_you";
    state.selectedProductId = null;
    el.toggleSplitBtn.classList.remove("active");
    el.toggleBareBtn.classList.remove("active");
    updateZoomUI();

    el.scannedSwatch.style.background = hex;
    el.skinShortLabel.textContent = `${tone.depthLabel} · ${tone.undertoneShort}`;
    el.modalSkinOrb.style.background = hex;
    el.modalDepth.textContent = tone.depthLabel;
    el.modalUndertone.textContent = tone.undertoneLabel;
    el.modalHex.textContent = hex.toUpperCase();
    el.modalIta.textContent = `${tone.ita}°`;
    el.modalLight.textContent = ev.whiteLightOk
      ? `${ev.illuminant.cct}K Neutral White ✓`
      : `${ev.illuminant.cct}K (Non-white light)`;

    el.scannerView.classList.add("hidden");
    el.studioView.classList.remove("hidden");

    // Yield one frame so stage layout dimensions settle before drawing canvas
    await new Promise((r) => requestAnimationFrame(r));

    renderMakeupLook();
    renderActiveLayersUI();
    renderCategoryTabs();
    renderProductStripAndSwatches();
  } finally {
    hideLoader();
  }
}

// ----------------------------------------------------------------------------
// 12. STUDIO TRAY (CATEGORY -> INDIVIDUAL PRODUCT -> SWATCHES)
// ----------------------------------------------------------------------------
function thumbUrl(url, width = 120) {
  if (!url) return "";
  return url + (url.includes("?") ? "&" : "?") + "width=" + width;
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function shortShadeLabel(name) {
  return String(name || "").replace(/\s*\([^)]*\)\s*/g, " ").trim();
}

function renderCategoryTabs() {
  el.categoryTabs.innerHTML = "";
  for (const tab of CATEGORY_TABS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `cat-tab ${state.activeTab === tab.id ? "active" : ""}`;
    btn.textContent = tab.label;
    btn.addEventListener("click", () => {
      state.activeTab = tab.id;
      state.selectedProductId = null;
      renderCategoryTabs();
      renderProductStripAndSwatches();
    });
    el.categoryTabs.appendChild(btn);
  }
}

function getFilteredProducts() {
  const q = el.catalogSearch.value.trim().toLowerCase();
  const brand = el.brandFilter.value;
  const stockOnly = el.inStockOnly.checked;

  const list = [];
  for (const product of state.catalog) {
    if (state.activeTab !== "for_you" && product.category !== state.activeTab) continue;
    if (brand !== "all" && product.brand_line !== brand) continue;

    const matchingShades = [];
    for (const shade of product.shades) {
      if (stockOnly && !shade.available) continue;
      if (
        q &&
        !product.title.toLowerCase().includes(q) &&
        !shade.shade_name.toLowerCase().includes(q) &&
        !product.category.toLowerCase().includes(q)
      ) {
        continue;
      }
      const match = scoreShadeForSkin(product, shade, state.skinProfile);
      matchingShades.push({ shade, match });
    }
    if (!matchingShades.length) continue;

    matchingShades.sort((a, b) => (b.match.sortScore ?? b.match.score) - (a.match.sortScore ?? a.match.score));
    list.push({
      product,
      shades: matchingShades,
      topScore: matchingShades[0].match.sortScore ?? matchingShades[0].match.score,
    });
  }

  const priority = {
    foundation: 1,
    lipstick: 2,
    blush: 3,
    kajal: 4,
    eyeliner: 5,
    concealer: 6,
    lip_gloss: 7,
    compact_powder: 8,
    bronzer_contour: 9,
    highlighter: 10,
    face_palette: 11,
    eyeshadow: 12,
    eyebrow: 13,
    lip_liner: 14,
  };

  list.sort((a, b) => {
    if (state.activeTab === "for_you" && !q) {
      const pa = priority[a.product.category] || 99;
      const pb = priority[b.product.category] || 99;
      if (pa !== pb) return pa - pb;
    }
    return b.topScore - a.topScore;
  });

  if (state.activeTab === "for_you" && !q) {
    const perCat = {};
    return list.filter((item) => {
      const c = item.product.category;
      perCat[c] = (perCat[c] || 0) + 1;
      return perCat[c] <= 2;
    });
  }

  return list;
}

function renderProductStripAndSwatches() {
  const entries = getFilteredProducts();
  el.productStrip.innerHTML = "";
  el.swatchRail.innerHTML = "";

  if (!entries.length) {
    el.selectedProductTitle.textContent = "No matching products";
    el.selectedProductMeta.textContent = "Try clearing search or switching category";
    el.selectedProductBuy.classList.add("hidden");
    el.swatchRail.innerHTML = '<div class="empty-state-msg">No shades found for this filter.</div>';
    return;
  }

  let selectedEntry = entries.find((e) => e.product.product_id === state.selectedProductId);
  if (!selectedEntry) {
    selectedEntry = entries[0];
    state.selectedProductId = selectedEntry.product.product_id;
  }

  for (const entry of entries) {
    const { product, shades } = entry;
    const isSel = product.product_id === state.selectedProductId;
    const minPrice = Math.min(...shades.map((s) => s.shade.price_inr));

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `prod-pill ${isSel ? "active" : ""}`;
    btn.innerHTML = `
      <img class="prod-thumb" src="${escapeHtml(thumbUrl(product.image_url, 100))}" alt="" loading="lazy" />
      <span class="prod-copy">
        <span class="prod-name">${escapeHtml(product.title)}</span>
        <span class="prod-sub">${escapeHtml(LAYER_LABELS[product.category] || product.category)} · ₹${Math.round(minPrice)} · ${shades.length} ${shades.length === 1 ? "shade" : "shades"}</span>
      </span>
    `;
    btn.addEventListener("click", () => {
      state.selectedProductId = product.product_id;
      renderProductStripAndSwatches();
    });
    el.productStrip.appendChild(btn);
  }

  const { product, shades } = selectedEntry;
  const activeForCat = state.activeLayers[product.category];

  el.selectedProductTitle.textContent = product.title;
  el.selectedProductMeta.textContent = `${product.brand_line} · ${product.finish} finish · ${shades.length} shades ranked for your skin`;
  el.selectedProductBuy.href = product.product_url;
  el.selectedProductBuy.classList.remove("hidden");

  // Swatch 0: Bare / Remove category
  const bareBtn = document.createElement("button");
  bareBtn.type = "button";
  bareBtn.className = `swatch-item ${!activeForCat ? "selected" : ""}`;
  bareBtn.innerHTML = `
    <span class="swatch-circle-wrap">
      <span class="swatch-circle bare-circle">⊘</span>
    </span>
    <span class="swatch-label">None</span>
    <span class="swatch-sub">Bare</span>
  `;
  bareBtn.addEventListener("click", () => {
    if (state.activeLayers[product.category]) {
      delete state.activeLayers[product.category];
      const rem = Object.keys(state.activeLayers);
      state.focusedLayer = rem.length ? rem[rem.length - 1] : null;
      renderMakeupLook();
      renderActiveLayersUI();
      renderProductStripAndSwatches();
    }
  });
  el.swatchRail.appendChild(bareBtn);

  for (const { shade, match } of shades) {
    const isSelected = activeForCat && activeForCat.shade.variant_id === shade.variant_id;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `swatch-item ${isSelected ? "selected" : ""}`;
    btn.title = shade.shade_name;

    const tagHtml = match.badge
      ? `<span class="swatch-tag ${match.isTop ? "" : "warm-tag"}">${escapeHtml(match.badge)}</span>`
      : "";

    btn.innerHTML = `
      <span class="swatch-circle-wrap">
        <span class="swatch-circle" style="background:${escapeHtml(shade.hex)}">
          <span class="swatch-check">✓</span>
        </span>
      </span>
      <span class="swatch-label">${escapeHtml(shortShadeLabel(shade.shade_name))}</span>
      <span class="swatch-sub">₹${Math.round(shade.price_inr)}</span>
      ${tagHtml}
    `;

    btn.addEventListener("click", () => toggleShade(product, shade));
    el.swatchRail.appendChild(btn);
  }
}

function toggleShade(product, shade) {
  const cat = product.category;
  const current = state.activeLayers[cat];

  // Auto-exit Bare view when user picks a shade
  if (state.bareMode) {
    state.bareMode = false;
    el.toggleBareBtn.classList.remove("active");
  }

  if (current && current.shade.variant_id === shade.variant_id) {
    delete state.activeLayers[cat];
    if (state.focusedLayer === cat) {
      const rem = Object.keys(state.activeLayers);
      state.focusedLayer = rem.length ? rem[rem.length - 1] : null;
    }
  } else {
    state.activeLayers[cat] = {
      product,
      shade,
      intensity: current ? current.intensity : DEFAULT_INTENSITY[cat] ?? 0.56,
    };
    state.focusedLayer = cat;
  }

  renderMakeupLook();
  renderActiveLayersUI();
  renderProductStripAndSwatches();
}

function renderActiveLayersUI() {
  const keys = Object.keys(state.activeLayers);
  el.activeLayersList.innerHTML = "";

  if (!keys.length) {
    el.activeOverlay.classList.add("hidden");
    el.layerControls.classList.add("hidden");
    return;
  }

  el.activeOverlay.classList.remove("hidden");
  el.clearAllBtn.classList.toggle("hidden", keys.length < 2);

  for (const cat of keys) {
    const item = state.activeLayers[cat];
    const chip = document.createElement("div");
    chip.className = `active-chip ${state.focusedLayer === cat ? "focused" : ""}`;
    chip.innerHTML = `
      <span class="chip-dot" style="background:${item.shade.hex}"></span>
      <span>${escapeHtml(LAYER_LABELS[cat] || cat)}</span>
      <button class="chip-x" aria-label="Remove">&times;</button>
    `;
    chip.addEventListener("click", (e) => {
      if (e.target.classList.contains("chip-x")) {
        delete state.activeLayers[cat];
        const rem = Object.keys(state.activeLayers);
        state.focusedLayer = rem.length ? rem[rem.length - 1] : null;
        renderMakeupLook();
        renderActiveLayersUI();
        renderProductStripAndSwatches();
      } else {
        state.focusedLayer = state.focusedLayer === cat ? null : cat;
        renderActiveLayersUI();
      }
    });
    el.activeLayersList.appendChild(chip);
  }

  const focused = state.focusedLayer && state.activeLayers[state.focusedLayer];
  if (focused) {
    el.layerControls.classList.remove("hidden");
    const pct = Math.round(focused.intensity * 100);
    el.intensityLabel.textContent = `${LAYER_LABELS[state.focusedLayer]} Intensity`;
    el.intensitySlider.value = pct;
    el.intensityValue.textContent = `${pct}%`;

    el.eyelinerStyleRow.classList.toggle("hidden", state.focusedLayer !== "eyeliner");
    el.kajalStyleRow.classList.toggle("hidden", state.focusedLayer !== "kajal");
  } else {
    el.layerControls.classList.add("hidden");
  }
}

// ----------------------------------------------------------------------------
// 13. GESTURE ENGINE (PINCH-ZOOM, DOUBLE-TAP, PAN, HAIRLINE SPLIT DRAG)
// ----------------------------------------------------------------------------
function setupStageGestures() {
  let mode = null; // "split" | "pan" | "pinch"
  let startX = 0;
  let startY = 0;
  let startPanX = 0;
  let startPanY = 0;
  let pinchPrevDist = 0;
  let pinchPrevMidX = 0;
  let pinchPrevMidY = 0;
  let lastTapTime = 0;
  let lastTapX = 0;
  let lastTapY = 0;

  const isOverlayTarget = (target) =>
    target.closest(".stage-topbar, .stage-bottom-hud, .zoom-pill") !== null;

  const updateSplit = (clientX) => {
    const rect = el.tryonStage.getBoundingClientRect();
    state.splitRatio = clamp((clientX - rect.left) / Math.max(1, rect.width), 0.04, 0.96);
    drawVisibleTryonCanvas();
  };

  const nearSplitLine = (clientX) => {
    if (!state.splitEnabled || state.bareMode) return false;
    const rect = el.tryonStage.getBoundingClientRect();
    const splitScreenX = rect.left + rect.width * state.splitRatio;
    // Tighter grab zone when zoomed so panning takes priority over split drag
    const tol = state.zoom > 1.04 ? 20 : 30;
    return Math.abs(clientX - splitScreenX) <= tol;
  };

  const beginPan = (clientX, clientY) => {
    mode = "pan";
    startX = clientX;
    startY = clientY;
    startPanX = state.panX;
    startPanY = state.panY;
  };

  // --- TOUCH (Simultaneous 2-Finger Pinch+Pan, Seamless 1-Finger Pan, Double-Tap Zoom, Split) ---
  el.tryonStage.addEventListener(
    "touchstart",
    (e) => {
      if (isOverlayTarget(e.target)) return;

      if (e.touches.length === 2) {
        mode = "pinch";
        const t1 = e.touches[0],
          t2 = e.touches[1];
        pinchPrevDist = Math.hypot(t2.clientX - t1.clientX, t2.clientY - t1.clientY);
        pinchPrevMidX = (t1.clientX + t2.clientX) / 2;
        pinchPrevMidY = (t1.clientY + t2.clientY) / 2;
        e.preventDefault();
        return;
      }

      if (e.touches.length === 1) {
        const t = e.touches[0];
        const now = Date.now();

        // Double-tap zooms straight into tapped feature (lips/eyes/cheek) or resets
        if (
          now - lastTapTime < 280 &&
          Math.hypot(t.clientX - lastTapX, t.clientY - lastTapY) < 36
        ) {
          lastTapTime = 0;
          mode = null;
          setZoomAroundPoint(state.zoom > 1.25 ? 1 : 2.3, t.clientX, t.clientY);
          e.preventDefault();
          return;
        }
        lastTapTime = now;
        lastTapX = t.clientX;
        lastTapY = t.clientY;

        if (nearSplitLine(t.clientX)) {
          mode = "split";
          e.preventDefault();
        } else if (state.zoom > 1.02) {
          beginPan(t.clientX, t.clientY);
          e.preventDefault();
        } else if (state.splitEnabled && !state.bareMode) {
          mode = "split";
          updateSplit(t.clientX);
          e.preventDefault();
        }
      }
    },
    { passive: false }
  );

  el.tryonStage.addEventListener(
    "touchmove",
    (e) => {
      if (e.touches.length === 2) {
        const t1 = e.touches[0],
          t2 = e.touches[1];
        const curDist = Math.hypot(t2.clientX - t1.clientX, t2.clientY - t1.clientY);
        const curMidX = (t1.clientX + t2.clientX) / 2;
        const curMidY = (t1.clientY + t2.clientY) / 2;

        if (mode !== "pinch") {
          mode = "pinch";
          pinchPrevDist = curDist;
          pinchPrevMidX = curMidX;
          pinchPrevMidY = curMidY;
          e.preventDefault();
          return;
        }

        // 1. Pan simultaneously as both fingers move across the screen
        state.panX += curMidX - pinchPrevMidX;
        state.panY += curMidY - pinchPrevMidY;

        // 2. Zoom smoothly around the live midpoint between both fingers
        const ratio = curDist / Math.max(10, pinchPrevDist);
        setZoomAroundPoint(state.zoom * ratio, curMidX, curMidY);

        pinchPrevDist = curDist;
        pinchPrevMidX = curMidX;
        pinchPrevMidY = curMidY;
        e.preventDefault();
      } else if (mode === "split" && e.touches.length === 1) {
        updateSplit(e.touches[0].clientX);
        e.preventDefault();
      } else if (mode === "pan" && e.touches.length === 1) {
        const t = e.touches[0];
        state.panX = startPanX + (t.clientX - startX);
        state.panY = startPanY + (t.clientY - startY);
        clampPan();
        drawVisibleTryonCanvas();
        e.preventDefault();
      }
    },
    { passive: false }
  );

  el.tryonStage.addEventListener("touchend", (e) => {
    if (e.touches.length === 0) {
      mode = null;
    } else if (e.touches.length === 1 && state.zoom > 1.02) {
      // Seamless handoff from 2-finger pinch to 1-finger pan with zero jump
      beginPan(e.touches[0].clientX, e.touches[0].clientY);
    }
  });

  el.tryonStage.addEventListener("touchcancel", () => {
    mode = null;
  });

  // --- MOUSE (Wheel zoom, Double-click zoom, Pan, Hairline Split Drag) ---
  el.tryonStage.addEventListener("mousedown", (e) => {
    if (isOverlayTarget(e.target)) return;
    if (nearSplitLine(e.clientX)) {
      mode = "split";
      e.preventDefault();
    } else if (state.zoom > 1.03) {
      mode = "pan";
      startX = e.clientX;
      startY = e.clientY;
      startPanX = state.panX;
      startPanY = state.panY;
      el.tryonStage.classList.add("is-panning");
      e.preventDefault();
    } else if (state.splitEnabled && !state.bareMode) {
      mode = "split";
      updateSplit(e.clientX);
      e.preventDefault();
    }
  });

  window.addEventListener("mousemove", (e) => {
    if (mode === "split") {
      updateSplit(e.clientX);
    } else if (mode === "pan") {
      state.panX = startPanX + (e.clientX - startX);
      state.panY = startPanY + (e.clientY - startY);
      clampPan();
      drawVisibleTryonCanvas();
    }
  });

  window.addEventListener("mouseup", () => {
    if (mode === "pan") el.tryonStage.classList.remove("is-panning");
    mode = null;
  });

  el.tryonStage.addEventListener("dblclick", (e) => {
    if (isOverlayTarget(e.target)) return;
    setZoomAroundPoint(state.zoom > 1.25 ? 1 : 2.3, e.clientX, e.clientY);
  });

  el.tryonStage.addEventListener(
    "wheel",
    (e) => {
      if (isOverlayTarget(e.target)) return;
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 0.87;
      setZoomAroundPoint(state.zoom * factor, e.clientX, e.clientY);
    },
    { passive: false }
  );

  // Subtle Zoom Pill (Tap to toggle 2.2x zoom / reset to 1x)
  el.zoomPillBtn.addEventListener("click", () => {
    const rect = el.tryonStage.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    setZoomAroundPoint(state.zoom > 1.1 ? 1 : 2.2, cx, cy);
  });
}

// ----------------------------------------------------------------------------
// 14. EVENT LISTENERS
// ----------------------------------------------------------------------------
function setupEvents() {
  el.startCameraBtn.addEventListener("click", startCamera);
  // Tap-to-focus on live camera preview
  el.cameraVideo.addEventListener("click", async (e) => {
    if (!state.stream) return;
    const rect = el.cameraVideo.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    // Show crisp focus pulse ring
    el.focusRing.style.left = `${x}px`;
    el.focusRing.style.top = `${y}px`;
    el.focusRing.classList.add("hidden");
    void el.focusRing.offsetWidth;
    el.focusRing.classList.remove("hidden");

    const track = state.stream.getVideoTracks()[0];
    if (track && typeof track.getCapabilities === "function") {
      try {
        const caps = track.getCapabilities();
        const adv = {};
        if (caps.focusMode && caps.focusMode.includes("single-shot")) {
          adv.focusMode = "single-shot";
        } else if (caps.focusMode && caps.focusMode.includes("continuous")) {
          adv.focusMode = "continuous";
        }
        if (caps.pointsOfInterest) {
          adv.pointsOfInterest = [{ x: x / rect.width, y: y / rect.height }];
        }
        if (Object.keys(adv).length) {
          await track.applyConstraints({ advanced: [adv] });
        }
      } catch {}
    }
  });

  el.captureBtn.addEventListener("click", captureFromCamera);
  el.flipCameraBtn.addEventListener("click", () => {
    state.facingMode = state.facingMode === "user" ? "environment" : "user";
    startCamera();
  });

  const onFileSelect = (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) handlePhotoUpload(file);
    e.target.value = "";
  };
  el.uploadInputWelcome.addEventListener("change", onFileSelect);
  el.uploadInput.addEventListener("change", onFileSelect);

  el.openSettingsBtn.addEventListener("click", () => el.settingsSheet.classList.remove("hidden"));
  el.closeSettingsBtn.addEventListener("click", () => el.settingsSheet.classList.add("hidden"));
  el.settingsSheet.addEventListener("click", (e) => {
    if (e.target === el.settingsSheet) el.settingsSheet.classList.add("hidden");
  });

  el.ringLightToggle.addEventListener("change", () => {
    el.ringLightFrame.classList.toggle("ring-light-on", el.ringLightToggle.checked);
  });
  el.demoOverrideToggle.addEventListener("change", () => updateCaptureButton(state.lastGatePass));

  el.skinPillBtn.addEventListener("click", () => el.skinSheet.classList.remove("hidden"));
  el.closeSkinSheetBtn.addEventListener("click", () => el.skinSheet.classList.add("hidden"));
  el.skinSheet.addEventListener("click", (e) => {
    if (e.target === el.skinSheet) el.skinSheet.classList.add("hidden");
  });

  el.retakeBtn.addEventListener("click", () => {
    el.studioView.classList.add("hidden");
    el.scannerView.classList.remove("hidden");
    el.cameraPlaceholder.classList.remove("hidden");
    el.cameraHud.classList.add("hidden");
    updateCaptureButton(false);
  });

  el.downloadLookBtn.addEventListener("click", () => {
    const link = document.createElement("a");
    link.download = "sugar-shade-studio.png";
    link.href = state.renderedCanvas.toDataURL("image/png");
    link.click();
  });

  el.clearAllBtn.addEventListener("click", () => {
    state.activeLayers = {};
    state.focusedLayer = null;
    renderMakeupLook();
    renderActiveLayersUI();
    renderProductStripAndSwatches();
  });

  // Clear Split toggle
  el.toggleSplitBtn.addEventListener("click", () => {
    state.splitEnabled = !state.splitEnabled;
    if (state.splitEnabled && state.bareMode) {
      state.bareMode = false;
      el.toggleBareBtn.classList.remove("active");
    }
    el.toggleSplitBtn.classList.toggle("active", state.splitEnabled);
    drawVisibleTryonCanvas();
  });

  // Clear Bare face toggle (replaces confusing eye icon)
  el.toggleBareBtn.addEventListener("click", () => {
    state.bareMode = !state.bareMode;
    el.toggleBareBtn.classList.toggle("active", state.bareMode);
    drawVisibleTryonCanvas();
  });

  // Intensity slider
  el.intensitySlider.addEventListener("input", () => {
    if (!state.focusedLayer || !state.activeLayers[state.focusedLayer]) return;
    const val = Number(el.intensitySlider.value) / 100;
    state.activeLayers[state.focusedLayer].intensity = val;
    el.intensityValue.textContent = `${Math.round(val * 100)}%`;
    renderMakeupLook();
  });

  el.eyelinerStyleRow.querySelectorAll("[data-liner-style]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.eyelinerStyle = btn.dataset.linerStyle;
      el.eyelinerStyleRow
        .querySelectorAll("[data-liner-style]")
        .forEach((b) => b.classList.toggle("active", b === btn));
      renderMakeupLook();
    });
  });

  el.kajalStyleRow.querySelectorAll("[data-kajal-style]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.kajalStyle = btn.dataset.kajalStyle;
      el.kajalStyleRow
        .querySelectorAll("[data-kajal-style]")
        .forEach((b) => b.classList.toggle("active", b === btn));
      renderMakeupLook();
    });
  });

  el.toggleSearchBtn.addEventListener("click", () => {
    const nowHidden = el.searchDrawer.classList.toggle("hidden");
    el.toggleSearchBtn.classList.toggle("active", !nowHidden);
    if (!nowHidden) el.catalogSearch.focus();
  });

  el.catalogSearch.addEventListener("input", () => {
    state.selectedProductId = null;
    renderProductStripAndSwatches();
  });
  el.brandFilter.addEventListener("change", () => {
    state.selectedProductId = null;
    renderProductStripAndSwatches();
  });
  el.inStockOnly.addEventListener("change", () => {
    state.selectedProductId = null;
    renderProductStripAndSwatches();
  });

  window.addEventListener("resize", () => {
    if (state.landmarks) drawVisibleTryonCanvas();
  });

  setupStageGestures();
}

// ----------------------------------------------------------------------------
// 15. BOOTSTRAP
// ----------------------------------------------------------------------------
async function init() {
  if (window.location.protocol === "file:") {
    el.protocolWarning.classList.remove("hidden");
  }
  setupEvents();
  await Promise.all([loadCatalog(), initFaceLandmarker()]);
}

init();
