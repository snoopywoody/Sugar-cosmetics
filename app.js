// ============================================================================
// SUGAR Shade Studio v2 — Mobile-First White-Light Scanner & Realistic Try-On
// 100% Client-Side: MediaPipe 478-Point FaceLandmarker + Optical Canvas Engine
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

// Individual-product focused category tabs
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

// Realistic sheer-to-buildable default intensities (never pasted-on or superficial)
const DEFAULT_INTENSITY = {
  foundation: 0.52,
  concealer: 0.46,
  compact_powder: 0.38,
  bronzer_contour: 0.42,
  blush: 0.46,
  highlighter: 0.44,
  face_palette: 0.45,
  eyeshadow: 0.45,
  eyeliner: 0.80,
  kajal: 0.76,
  eyebrow: 0.36,
  lip_liner: 0.64,
  lipstick: 0.68,
  lip_gloss: 0.56,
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

  // High-res offscreen buffers
  baseCanvas: document.createElement("canvas"),
  renderedCanvas: document.createElement("canvas"),
  workCanvas: document.createElement("canvas"),
  maskCanvas: document.createElement("canvas"),
  landmarks: null,
  skinProfile: null,

  // Individual applied products: { [category]: { product, shade, intensity } }
  activeLayers: {},
  focusedLayer: null,
  eyelinerStyle: "wing",
  kajalStyle: "waterline",

  // Compare state
  splitEnabled: false,
  splitRatio: 0.5,
  holdingOriginal: false,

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
  holdOriginalBtn: document.getElementById("holdOriginalBtn"),
  downloadLookBtn: document.getElementById("downloadLookBtn"),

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
  const clamp = (v) => Math.max(0, Math.min(255, Math.round(v)));
  return (
    "#" +
    [clamp(r), clamp(g), clamp(b)]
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
  const cct = Math.max(
    1800,
    Math.min(12000, 449 * n * n * n + 3525 * n * n + 6823.3 * n + 5520.33)
  );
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
  const clampGain = (v) => Math.max(0.78, Math.min(1.28, v));
  return {
    cct,
    tint,
    gain: {
      r: clampGain(gray / Math.max(1, mr)),
      g: clampGain(gray / Math.max(1, mg)),
      b: clampGain(gray / Math.max(1, mb)),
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
// 6. INDIVIDUAL SHADE MATCH SCORING (FOR YOUR SKIN)
// ----------------------------------------------------------------------------
function scoreShadeForSkin(product, shade, profile) {
  if (!profile) return { score: 0, badge: "", isTop: false };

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
    const pct = Math.max(52, Math.min(99, Math.round(100 - rawPenalty * 0.85)));
    const badge = pct >= 88 ? `${pct}% Match` : pct >= 80 ? `${pct}% Close` : "";
    return { score: pct, badge, isTop: pct >= 88 };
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
    return { score, badge, isTop: score >= 88 };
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
    return { score, badge, isTop: score >= 88 };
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
  return { score, badge: score >= 88 ? "Top pick" : "", isTop: score >= 88 };
}

// ----------------------------------------------------------------------------
// 7. NATURAL OPTICAL MAKEUP RENDERING ENGINE (ZERO FAKE/AI LOOK)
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

function compositeMaskedColor(outCtx, w, h, hex, mode, alpha) {
  const workCtx = state.workCanvas.getContext("2d");
  workCtx.clearRect(0, 0, w, h);
  workCtx.save();
  workCtx.fillStyle = hex;
  workCtx.fillRect(0, 0, w, h);
  workCtx.globalCompositeOperation = "destination-in";
  workCtx.drawImage(state.maskCanvas, 0, 0);
  workCtx.restore();

  outCtx.save();
  outCtx.globalCompositeOperation = mode;
  outCtx.globalAlpha = Math.max(0, Math.min(1, alpha));
  outCtx.drawImage(state.workCanvas, 0, 0);
  outCtx.restore();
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
  const grad = ctx.createRadialGradient(0, 0, rx * 0.05, 0, 0, rx);
  grad.addColorStop(0, "rgba(255,255,255,0.88)");
  grad.addColorStop(0.5, "rgba(255,255,255,0.38)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(0, 0, rx, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

// Skin-true foundation / compact (wide feathering + natural pore preservation)
function renderFoundationLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  const blurPx = Math.max(6, metrics.faceWidth * 0.044);

  maskCtx.clearRect(0, 0, w, h);
  maskCtx.save();
  maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;
  const oval = scalePoly(
    LM.FACE_OVAL.map((i) => pt(landmarks, i, w, h)),
    0.975
  );
  maskCtx.fillStyle = "#ffffff";
  maskCtx.beginPath();
  tracePoly(maskCtx, oval, true);
  maskCtx.fill();

  maskCtx.globalCompositeOperation = "destination-out";
  const punch = (indices, scale) => {
    maskCtx.beginPath();
    tracePoly(maskCtx, scalePoly(indices.map((i) => pt(landmarks, i, w, h)), scale), true);
    maskCtx.fill();
  };
  punch(LM.LEFT_EYE_FULL, 1.28);
  punch(LM.RIGHT_EYE_FULL, 1.28);
  punch(LM.LEFT_BROW, 1.18);
  punch(LM.RIGHT_BROW, 1.18);
  punch(LM.LIPS_OUTER, 1.08);

  const noseTip = pt(landmarks, 2, w, h);
  const leftN = pt(landmarks, 98, w, h);
  const rightN = pt(landmarks, 327, w, h);
  const nr = dist(leftN, rightN) * 0.17;
  maskCtx.beginPath();
  maskCtx.arc((leftN.x + noseTip.x) / 2, (leftN.y + noseTip.y) / 2, nr, 0, Math.PI * 2);
  maskCtx.arc((rightN.x + noseTip.x) / 2, (rightN.y + noseTip.y) / 2, nr, 0, Math.PI * 2);
  maskCtx.fill();
  maskCtx.restore();

  const mult = product.category === "compact_powder" ? 0.65 : 1.0;
  // Keeps real pores, shadows, and texture intact while accurately reflecting undertone & depth
  compositeMaskedColor(outCtx, w, h, shade.hex, "color", 0.28 * intensity * mult);
  compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.24 * intensity * mult);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.08 * intensity * mult);

  if (product.finish === "dewy") {
    renderHighlighterPoints(outCtx, landmarks, w, h, metrics, "#fff6eb", 0.14 * intensity);
  }
}

function renderConcealerLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);
  maskCtx.save();
  maskCtx.filter = `blur(${Math.max(5, metrics.eyeWidth * 0.24).toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";

  const drawUnderEye = (upperIdx, lowerIdx) => {
    const pts = [
      ...upperIdx.map((i) => pt(landmarks, i, w, h)),
      ...lowerIdx.map((i) => pt(landmarks, i, w, h)),
    ];
    maskCtx.beginPath();
    tracePoly(maskCtx, pts, true);
    maskCtx.fill();
  };
  drawUnderEye(LM.LEFT_EYE_LOWER, LM.LEFT_UNDEREYE_BOTTOM);
  drawUnderEye(LM.RIGHT_EYE_LOWER, LM.RIGHT_UNDEREYE_BOTTOM);

  maskCtx.globalCompositeOperation = "destination-out";
  for (const ring of [LM.LEFT_EYE_FULL, LM.RIGHT_EYE_FULL]) {
    maskCtx.beginPath();
    tracePoly(maskCtx, scalePoly(ring.map((i) => pt(landmarks, i, w, h)), 1.15), true);
    maskCtx.fill();
  }
  maskCtx.restore();

  compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.26 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.14 * intensity);
}

// Soft diffused cheekbone blush (no harsh circles)
function renderBlushLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);

  const lApple = pt(landmarks, 50, w, h);
  const lBone = pt(landmarks, 123, w, h);
  const rApple = pt(landmarks, 280, w, h);
  const rBone = pt(landmarks, 352, w, h);

  const rx = metrics.faceWidth * 0.175;
  const ry = metrics.faceWidth * 0.115;

  const lCenter = { x: lApple.x * 0.45 + lBone.x * 0.55, y: lApple.y * 0.45 + lBone.y * 0.55 };
  drawTiltedRadialMask(
    maskCtx,
    lCenter.x,
    lCenter.y,
    rx,
    ry,
    Math.atan2(lBone.y - lApple.y, lBone.x - lApple.x)
  );

  const rCenter = { x: rApple.x * 0.45 + rBone.x * 0.55, y: rApple.y * 0.45 + rBone.y * 0.55 };
  drawTiltedRadialMask(
    maskCtx,
    rCenter.x,
    rCenter.y,
    rx,
    ry,
    Math.atan2(rBone.y - rApple.y, rBone.x - rApple.x)
  );

  clipMaskToFaceOval(maskCtx, landmarks, w, h);

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.32 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.20 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.03 * intensity);

  if (product.finish === "dewy" || product.finish === "shimmer") {
    renderHighlighterPoints(outCtx, landmarks, w, h, metrics, "#ffe7ec", 0.14 * intensity);
  }
}

function renderBronzerLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);

  const rx = metrics.faceWidth * 0.155;
  const ry = metrics.faceWidth * 0.072;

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
  drawTiltedRadialMask(maskCtx, lTemple.x, lTemple.y, rx * 0.78, ry * 0.85, -0.4);
  drawTiltedRadialMask(maskCtx, rTemple.x, rTemple.y, rx * 0.78, ry * 0.85, 0.4);

  clipMaskToFaceOval(maskCtx, landmarks, w, h);

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.30 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.14 * intensity);
}

function renderHighlighterPoints(outCtx, landmarks, w, h, metrics, hex, alpha) {
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);

  const lHigh = centroid([116, 117, 123].map((i) => pt(landmarks, i, w, h)));
  const rHigh = centroid([345, 346, 352].map((i) => pt(landmarks, i, w, h)));
  const rx = metrics.faceWidth * 0.105;
  const ry = metrics.faceWidth * 0.042;

  drawTiltedRadialMask(maskCtx, lHigh.x, lHigh.y, rx, ry, -0.35);
  drawTiltedRadialMask(maskCtx, rHigh.x, rHigh.y, rx, ry, 0.35);

  const noseMid = pt(landmarks, 197, w, h);
  const noseTip = pt(landmarks, 4, w, h);
  drawTiltedRadialMask(maskCtx, noseMid.x, noseMid.y, metrics.faceWidth * 0.022, metrics.faceWidth * 0.07, 0);
  drawTiltedRadialMask(maskCtx, noseTip.x, noseTip.y, metrics.faceWidth * 0.028, metrics.faceWidth * 0.028, 0);

  clipMaskToFaceOval(maskCtx, landmarks, w, h);
  compositeMaskedColor(outCtx, w, h, hex, "screen", alpha);
  compositeMaskedColor(outCtx, w, h, hex, "soft-light", alpha * 0.6);
}

function renderEyeshadowLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);
  maskCtx.save();
  maskCtx.filter = `blur(${Math.max(3.5, metrics.eyeWidth * 0.18).toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";

  const drawLid = (upperIdx, creaseIdx) => {
    const pts = [
      ...upperIdx.map((i) => pt(landmarks, i, w, h)),
      ...creaseIdx.slice().reverse().map((i) => pt(landmarks, i, w, h)),
    ];
    maskCtx.beginPath();
    tracePoly(maskCtx, pts, true);
    maskCtx.fill();
  };
  drawLid(LM.LEFT_EYE_UPPER, LM.LEFT_EYESHADOW_TOP);
  drawLid(LM.RIGHT_EYE_UPPER, LM.RIGHT_EYESHADOW_TOP);

  maskCtx.globalCompositeOperation = "destination-out";
  for (const ring of [LM.LEFT_EYE_FULL, LM.RIGHT_EYE_FULL]) {
    maskCtx.beginPath();
    tracePoly(maskCtx, ring.map((i) => pt(landmarks, i, w, h)), true);
    maskCtx.fill();
  }
  maskCtx.restore();

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.50 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.12 * intensity);
  if (product.finish === "shimmer" || product.finish === "gloss") {
    compositeMaskedColor(outCtx, w, h, shade.hex, "screen", 0.18 * intensity);
  }
}

function renderEyebrowLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);
  maskCtx.save();
  maskCtx.filter = `blur(${Math.max(1.8, metrics.eyeWidth * 0.065).toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";
  for (const ring of [LM.LEFT_BROW, LM.RIGHT_BROW]) {
    maskCtx.beginPath();
    tracePoly(maskCtx, ring.map((i) => pt(landmarks, i, w, h)), true);
    maskCtx.fill();
  }
  maskCtx.restore();

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.56 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.08 * intensity);
}

function renderKajalLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const isSmoked = state.kajalStyle === "smoked";
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);

  const drawWaterline = (lowerIdx, eyeFullIdx) => {
    const center = centroid(eyeFullIdx.map((i) => pt(landmarks, i, w, h)));
    const pts = lowerIdx.map((i) => {
      const p = pt(landmarks, i, w, h);
      const dx = p.x - center.x;
      const dy = p.y - center.y;
      const d = Math.hypot(dx, dy) || 1;
      const push = metrics.eyeWidth * (isSmoked ? 0.036 : 0.02);
      return { x: p.x + (dx / d) * push, y: p.y + (dy / d) * push };
    });

    maskCtx.save();
    maskCtx.lineCap = "round";
    maskCtx.lineJoin = "round";
    maskCtx.strokeStyle = "#ffffff";
    maskCtx.filter = `blur(${Math.max(0.9, metrics.eyeWidth * (isSmoked ? 0.075 : 0.028)).toFixed(1)}px)`;

    for (let i = 0; i < pts.length - 1; i++) {
      const t = i / (pts.length - 1);
      const thickness =
        metrics.eyeWidth *
        (isSmoked ? 0.098 * (1 - 0.55 * t) : 0.052 * (1 - 0.58 * t));
      maskCtx.lineWidth = Math.max(1.1, thickness);
      maskCtx.beginPath();
      maskCtx.moveTo(pts[i].x, pts[i].y);
      maskCtx.lineTo(pts[i + 1].x, pts[i + 1].y);
      maskCtx.stroke();
    }
    maskCtx.restore();
  };

  drawWaterline(LM.LEFT_EYE_LOWER, LM.LEFT_EYE_FULL);
  drawWaterline(LM.RIGHT_EYE_LOWER, LM.RIGHT_EYE_FULL);

  maskCtx.save();
  maskCtx.globalCompositeOperation = "destination-out";
  maskCtx.fillStyle = "#ffffff";
  for (const ring of [LM.LEFT_EYE_FULL, LM.RIGHT_EYE_FULL]) {
    maskCtx.beginPath();
    tracePoly(maskCtx, scalePoly(ring.map((i) => pt(landmarks, i, w, h)), 0.93), true);
    maskCtx.fill();
  }
  maskCtx.restore();

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.84 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.44 * intensity);
}

function renderEyelinerLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const style = state.eyelinerStyle;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);

  const drawUpperLiner = (upperIdx, lowerOuterIdx, browTailIdx, eyeFullIdx) => {
    const center = centroid(eyeFullIdx.map((i) => pt(landmarks, i, w, h)));
    const rawPts = upperIdx.map((i) => pt(landmarks, i, w, h));
    const eyeW = dist(rawPts[0], rawPts[rawPts.length - 1]);

    const pts = rawPts.map((p) => {
      const dx = p.x - center.x;
      const dy = p.y - center.y;
      const d = Math.hypot(dx, dy) || 1;
      return { x: p.x + (dx / d) * eyeW * 0.02, y: p.y + (dy / d) * eyeW * 0.025 };
    });

    const maxThick =
      style === "cat" ? eyeW * 0.095 : style === "wing" ? eyeW * 0.068 : eyeW * 0.052;

    maskCtx.save();
    maskCtx.fillStyle = "#ffffff";
    maskCtx.filter = `blur(${Math.max(0.65, eyeW * 0.016).toFixed(1)}px)`;

    const outerTop = [];
    for (let i = 0; i < pts.length; i++) {
      const t = i / (pts.length - 1);
      const thick = maxThick * Math.pow(1 - t * 0.84, 0.9);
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

      const wingLen = eyeW * (style === "cat" ? 0.30 : 0.18);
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

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.88 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.68 * intensity);
  if (product.finish === "gloss") {
    compositeMaskedColor(outCtx, w, h, "#ffffff", "screen", 0.10 * intensity);
  }
}

function buildLipMask(maskCtx, landmarks, w, h, blurPx) {
  maskCtx.clearRect(0, 0, w, h);
  maskCtx.save();
  maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";
  maskCtx.beginPath();
  tracePoly(maskCtx, LM.LIPS_OUTER.map((i) => pt(landmarks, i, w, h)), true);
  tracePoly(maskCtx, LM.LIPS_INNER.map((i) => pt(landmarks, i, w, h)), true);
  maskCtx.fill("evenodd");
  maskCtx.restore();
}

function renderLipLinerLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);
  const outer = LM.LIPS_OUTER.map((i) => pt(landmarks, i, w, h));
  const lipW = dist(pt(landmarks, 61, w, h), pt(landmarks, 291, w, h));

  maskCtx.save();
  maskCtx.strokeStyle = "#ffffff";
  maskCtx.lineWidth = Math.max(1.5, lipW * 0.036);
  maskCtx.lineJoin = "round";
  maskCtx.filter = `blur(${Math.max(1.0, lipW * 0.018).toFixed(1)}px)`;
  maskCtx.beginPath();
  tracePoly(maskCtx, outer, true);
  maskCtx.stroke();
  maskCtx.restore();

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.68 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.16 * intensity);
}

// Crease-preserving optical lip tint (no pasted-on opaque sticker effect)
function renderLipLayer(outCtx, landmarks, w, h, metrics, layer, isGloss = false) {
  const { shade, product, intensity } = layer;
  const lipH = dist(pt(landmarks, 0, w, h), pt(landmarks, 17, w, h));
  const blurPx = Math.max(1.4, lipH * 0.068);

  const maskCtx = state.maskCanvas.getContext("2d");
  buildLipMask(maskCtx, landmarks, w, h, blurPx);

  const finish = isGloss ? "gloss" : product.finish;

  if (finish === "gloss") {
    compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.36 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "color", 0.22 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.10 * intensity);
  } else if (finish === "satin") {
    compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.52 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "color", 0.28 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.14 * intensity);
  } else {
    compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.58 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "color", 0.30 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.17 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.10 * intensity);
  }

  if (finish === "gloss" || finish === "satin") {
    const shineStrength = finish === "gloss" ? 0.34 * intensity : 0.13 * intensity;
    const workCtx = state.workCanvas.getContext("2d");
    workCtx.clearRect(0, 0, w, h);
    workCtx.save();
    workCtx.filter = `blur(${Math.max(2.4, lipH * 0.12).toFixed(1)}px)`;
    workCtx.strokeStyle = "#ffffff";
    workCtx.lineCap = "round";

    const pL = pt(landmarks, 84, w, h);
    const pC = pt(landmarks, 17, w, h);
    const pR = pt(landmarks, 314, w, h);
    const innerC = pt(landmarks, 14, w, h);
    const midY = (pC.y + innerC.y) / 2;

    workCtx.lineWidth = Math.max(1.8, lipH * (finish === "gloss" ? 0.16 : 0.09));
    workCtx.beginPath();
    workCtx.moveTo(pL.x, midY);
    workCtx.quadraticCurveTo(pC.x, midY + lipH * 0.04, pR.x, midY);
    workCtx.stroke();

    const cL = pt(landmarks, 37, w, h);
    const cR = pt(landmarks, 267, w, h);
    workCtx.lineWidth = Math.max(1.3, lipH * 0.07);
    workCtx.beginPath();
    workCtx.moveTo(cL.x, cL.y + lipH * 0.06);
    workCtx.lineTo(cR.x, cR.y + lipH * 0.06);
    workCtx.stroke();

    workCtx.filter = "none";
    workCtx.globalCompositeOperation = "destination-in";
    workCtx.drawImage(state.maskCanvas, 0, 0);
    workCtx.restore();

    outCtx.save();
    outCtx.globalCompositeOperation = "screen";
    outCtx.globalAlpha = shineStrength;
    outCtx.drawImage(state.workCanvas, 0, 0);
    outCtx.restore();
  }
}

function renderMakeupLook() {
  if (!state.landmarks || !state.baseCanvas.width) return;

  const w = state.baseCanvas.width;
  const h = state.baseCanvas.height;
  state.renderedCanvas.width = w;
  state.renderedCanvas.height = h;
  state.workCanvas.width = w;
  state.workCanvas.height = h;
  state.maskCanvas.width = w;
  state.maskCanvas.height = h;

  const ctx = state.renderedCanvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(state.baseCanvas, 0, 0);

  const lm = state.landmarks;
  const metrics = getFaceMetrics(lm, w, h);
  const layers = state.activeLayers;

  if (layers.foundation) renderFoundationLayer(ctx, lm, w, h, metrics, layers.foundation);
  if (layers.concealer) renderConcealerLayer(ctx, lm, w, h, metrics, layers.concealer);
  if (layers.compact_powder) renderFoundationLayer(ctx, lm, w, h, metrics, layers.compact_powder);
  if (layers.bronzer_contour) renderBronzerLayer(ctx, lm, w, h, metrics, layers.bronzer_contour);
  if (layers.face_palette) renderBlushLayer(ctx, lm, w, h, metrics, layers.face_palette);
  if (layers.blush) renderBlushLayer(ctx, lm, w, h, metrics, layers.blush);
  if (layers.highlighter) {
    renderHighlighterPoints(
      ctx,
      lm,
      w,
      h,
      metrics,
      layers.highlighter.shade.hex,
      0.28 * layers.highlighter.intensity
    );
  }
  if (layers.eyebrow) renderEyebrowLayer(ctx, lm, w, h, metrics, layers.eyebrow);
  if (layers.eyeshadow) renderEyeshadowLayer(ctx, lm, w, h, metrics, layers.eyeshadow);
  if (layers.kajal) renderKajalLayer(ctx, lm, w, h, metrics, layers.kajal);
  if (layers.eyeliner) renderEyelinerLayer(ctx, lm, w, h, metrics, layers.eyeliner);
  if (layers.lip_liner) renderLipLinerLayer(ctx, lm, w, h, metrics, layers.lip_liner);
  if (layers.lipstick) renderLipLayer(ctx, lm, w, h, metrics, layers.lipstick, false);
  if (layers.lip_gloss) renderLipLayer(ctx, lm, w, h, metrics, layers.lip_gloss, true);

  drawVisibleTryonCanvas();
}

// Compute actual displayed image rect inside object-fit:contain canvas for pixel-accurate split line
function getCanvasDrawRect() {
  const stageRect = el.tryonStage.getBoundingClientRect();
  const cw = state.baseCanvas.width || 1;
  const ch = state.baseCanvas.height || 1;
  const scale = Math.min(stageRect.width / cw, stageRect.height / ch);
  const dispW = cw * scale;
  const dispH = ch * scale;
  const offsetX = (stageRect.width - dispW) / 2;
  return { stageRect, dispW, dispH, offsetX };
}

function drawVisibleTryonCanvas() {
  const w = state.baseCanvas.width;
  const h = state.baseCanvas.height;
  if (!w || !h) return;

  if (el.tryonCanvas.width !== w || el.tryonCanvas.height !== h) {
    el.tryonCanvas.width = w;
    el.tryonCanvas.height = h;
  }

  const ctx = el.tryonCanvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);

  if (state.holdingOriginal) {
    ctx.drawImage(state.baseCanvas, 0, 0);
    el.labelBefore.classList.remove("hidden");
    el.labelAfter.classList.add("hidden");
    return;
  }

  if (state.splitEnabled) {
    const splitX = Math.round(w * state.splitRatio);
    ctx.drawImage(state.baseCanvas, 0, 0, splitX, h, 0, 0, splitX, h);
    ctx.drawImage(state.renderedCanvas, splitX, 0, w - splitX, h, splitX, 0, w - splitX, h);

    const { stageRect, dispW, offsetX } = getCanvasDrawRect();
    const handleLeftPx = offsetX + dispW * state.splitRatio;
    const pct = stageRect.width > 0 ? (handleLeftPx / stageRect.width) * 100 : 50;

    el.splitHandle.classList.add("active");
    el.splitHandle.style.left = `${pct.toFixed(2)}%`;
    el.labelBefore.classList.remove("hidden");
    el.labelAfter.classList.remove("hidden");
  } else {
    ctx.drawImage(state.renderedCanvas, 0, 0);
    el.splitHandle.classList.remove("active");
    el.labelBefore.classList.add("hidden");
    el.labelAfter.classList.add("hidden");
  }
}

// ----------------------------------------------------------------------------
// 8. MEDIAPIPE & CATALOG LOADING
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
// 9. CAMERA STREAM & LIVE WHITE-LIGHT GATE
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
        width: { ideal: 1280 },
        height: { ideal: 960 },
      },
      audio: false,
    });
    state.stream = stream;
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
// 10. CAPTURE / UPLOAD & HIGH-RES SCAN
// ----------------------------------------------------------------------------
function showLoader(msg) {
  el.loaderText.textContent = msg;
  el.scanLoader.classList.remove("hidden");
}

function hideLoader() {
  el.scanLoader.classList.add("hidden");
}

async function captureFromCamera() {
  if (!state.stream || !state.faceLandmarker) return;
  showLoader("Scanning your skin tone...");
  await new Promise((r) => setTimeout(r, 30));

  const vw = el.cameraVideo.videoWidth;
  const vh = el.cameraVideo.videoHeight;
  const maxDim = 1200;
  const scale = Math.min(1, maxDim / Math.max(vw, vh));

  state.baseCanvas.width = Math.round(vw * scale);
  state.baseCanvas.height = Math.round(vh * scale);
  const bctx = state.baseCanvas.getContext("2d", { willReadFrequently: true });
  bctx.save();
  if (state.facingMode === "user") {
    bctx.translate(state.baseCanvas.width, 0);
    bctx.scale(-1, 1);
  }
  bctx.drawImage(el.cameraVideo, 0, 0, state.baseCanvas.width, state.baseCanvas.height);
  bctx.restore();

  await finalizeSelfieScan(false);
}

async function handlePhotoUpload(file) {
  if (!file) return;
  if (!state.faceLandmarker) {
    alert("Face AI is still loading — please wait 2 seconds and try again.");
    return;
  }

  showLoader("Scanning uploaded selfie...");
  const img = new Image();
  const url = URL.createObjectURL(file);

  img.onload = async () => {
    URL.revokeObjectURL(url);
    const maxDim = 1200;
    const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
    state.baseCanvas.width = Math.round(img.naturalWidth * scale);
    state.baseCanvas.height = Math.round(img.naturalHeight * scale);
    const bctx = state.baseCanvas.getContext("2d", { willReadFrequently: true });
    bctx.drawImage(img, 0, 0, state.baseCanvas.width, state.baseCanvas.height);
    await finalizeSelfieScan(true);
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    hideLoader();
    alert("Could not load that image.");
  };
  img.src = url;
}

async function finalizeSelfieScan(fromUpload) {
  try {
    const res = state.faceLandmarker.detect(state.baseCanvas);
    if (!res.faceLandmarks || !res.faceLandmarks.length) {
      hideLoader();
      alert("No clear face detected. Please face the camera directly in good white light.");
      return;
    }

    const landmarks = res.faceLandmarks[0];
    const ev = evaluateFrameAndLighting(
      state.baseCanvas,
      landmarks,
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

    const tone = classifySkinTone(ev.skinLab);
    const hex = rgbToHex(ev.skinRgb.r, ev.skinRgb.g, ev.skinRgb.b);

    state.landmarks = landmarks;
    state.skinProfile = {
      ...tone,
      hex,
      rgb: ev.skinRgb,
      lab: ev.skinLab,
      cct: ev.illuminant.cct,
      whiteLightVerified: ev.whiteLightOk,
    };

    // Start completely bare so user tries individual products one by one
    state.activeLayers = {};
    state.focusedLayer = null;
    state.splitEnabled = false;
    state.activeTab = "for_you";
    state.selectedProductId = null;
    el.toggleSplitBtn.classList.remove("active");

    // Populate floating skin pill + skin detail sheet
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

    renderMakeupLook();
    renderActiveLayersUI();
    renderCategoryTabs();
    renderProductStripAndSwatches();
  } finally {
    hideLoader();
  }
}

// ----------------------------------------------------------------------------
// 11. MOBILE-FIRST STUDIO TRAY (CATEGORY -> INDIVIDUAL PRODUCT -> SWATCHES)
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
  // Trim verbose parenthetical text cleanly on small swatch tiles while keeping full title on hover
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

    matchingShades.sort((a, b) => b.match.score - a.match.score);
    list.push({
      product,
      shades: matchingShades,
      topScore: matchingShades[0].match.score,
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

  // In "For You", show top 2 best-matching individual products per category for clean browsing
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

  // Ensure a valid product is selected
  let selectedEntry = entries.find((e) => e.product.product_id === state.selectedProductId);
  if (!selectedEntry) {
    selectedEntry = entries[0];
    state.selectedProductId = selectedEntry.product.product_id;
  }

  // Render Row 2: Horizontal Product Pills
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

  // Render Row 3: Selected Product Swatches
  const { product, shades } = selectedEntry;
  const activeForCat = state.activeLayers[product.category];

  el.selectedProductTitle.textContent = product.title;
  el.selectedProductMeta.textContent = `${product.brand_line} · ${product.finish} finish · ${shades.length} shades ranked for your skin`;
  el.selectedProductBuy.href = product.product_url;
  el.selectedProductBuy.classList.remove("hidden");

  // Swatch 0: Bare / Remove this category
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

  // Individual shade swatches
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
      intensity: current ? current.intensity : DEFAULT_INTENSITY[cat] ?? 0.55,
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
// 12. EVENT LISTENERS
// ----------------------------------------------------------------------------
function setupEvents() {
  // Camera & Welcome actions
  el.startCameraBtn.addEventListener("click", startCamera);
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

  // Settings bottom sheet
  el.openSettingsBtn.addEventListener("click", () => el.settingsSheet.classList.remove("hidden"));
  el.closeSettingsBtn.addEventListener("click", () => el.settingsSheet.classList.add("hidden"));
  el.settingsSheet.addEventListener("click", (e) => {
    if (e.target === el.settingsSheet) el.settingsSheet.classList.add("hidden");
  });

  el.ringLightToggle.addEventListener("change", () => {
    el.ringLightFrame.classList.toggle("ring-light-on", el.ringLightToggle.checked);
  });
  el.demoOverrideToggle.addEventListener("change", () => updateCaptureButton(state.lastGatePass));

  // Skin profile detail sheet
  el.skinPillBtn.addEventListener("click", () => el.skinSheet.classList.remove("hidden"));
  el.closeSkinSheetBtn.addEventListener("click", () => el.skinSheet.classList.add("hidden"));
  el.skinSheet.addEventListener("click", (e) => {
    if (e.target === el.skinSheet) el.skinSheet.classList.add("hidden");
  });

  // Back / Retake
  el.retakeBtn.addEventListener("click", () => {
    el.studioView.classList.add("hidden");
    el.scannerView.classList.remove("hidden");
    el.cameraPlaceholder.classList.remove("hidden");
    el.cameraHud.classList.add("hidden");
    updateCaptureButton(false);
  });

  // Save PNG
  el.downloadLookBtn.addEventListener("click", () => {
    const link = document.createElement("a");
    link.download = "sugar-shade-studio.png";
    link.href = state.renderedCanvas.toDataURL("image/png");
    link.click();
  });

  // Clear all active products
  el.clearAllBtn.addEventListener("click", () => {
    state.activeLayers = {};
    state.focusedLayer = null;
    renderMakeupLook();
    renderActiveLayersUI();
    renderProductStripAndSwatches();
  });

  // Toggle Split Compare
  el.toggleSplitBtn.addEventListener("click", () => {
    state.splitEnabled = !state.splitEnabled;
    el.toggleSplitBtn.classList.toggle("active", state.splitEnabled);
    drawVisibleTryonCanvas();
  });

  // Hold to view bare face
  const startHold = () => {
    state.holdingOriginal = true;
    el.holdOriginalBtn.classList.add("active");
    drawVisibleTryonCanvas();
  };
  const endHold = () => {
    if (!state.holdingOriginal) return;
    state.holdingOriginal = false;
    el.holdOriginalBtn.classList.remove("active");
    drawVisibleTryonCanvas();
  };
  el.holdOriginalBtn.addEventListener("mousedown", startHold);
  el.holdOriginalBtn.addEventListener("touchstart", startHold, { passive: true });
  window.addEventListener("mouseup", endHold);
  window.addEventListener("touchend", endHold);

  // Accurate split drag (accounting for object-fit:contain image bounds)
  let draggingSplit = false;
  const updateSplitFromClientX = (clientX) => {
    const { stageRect, dispW, offsetX } = getCanvasDrawRect();
    const xInImg = clientX - stageRect.left - offsetX;
    state.splitRatio = Math.max(0.05, Math.min(0.95, xInImg / Math.max(1, dispW)));
    drawVisibleTryonCanvas();
  };

  el.splitHandle.addEventListener("mousedown", (e) => {
    draggingSplit = true;
    e.preventDefault();
  });
  el.splitHandle.addEventListener(
    "touchstart",
    () => {
      draggingSplit = true;
    },
    { passive: true }
  );
  window.addEventListener("mousemove", (e) => {
    if (draggingSplit) updateSplitFromClientX(e.clientX);
  });
  window.addEventListener(
    "touchmove",
    (e) => {
      if (draggingSplit && e.touches[0]) updateSplitFromClientX(e.touches[0].clientX);
    },
    { passive: true }
  );
  window.addEventListener("mouseup", () => {
    draggingSplit = false;
  });
  window.addEventListener("touchend", () => {
    draggingSplit = false;
  });
  window.addEventListener("resize", () => {
    if (state.splitEnabled) drawVisibleTryonCanvas();
  });

  // Intensity slider
  el.intensitySlider.addEventListener("input", () => {
    if (!state.focusedLayer || !state.activeLayers[state.focusedLayer]) return;
    const val = Number(el.intensitySlider.value) / 100;
    state.activeLayers[state.focusedLayer].intensity = val;
    el.intensityValue.textContent = `${Math.round(val * 100)}%`;
    renderMakeupLook();
  });

  // Eyeliner & Kajal style pills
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

  // Search toggle & live filters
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
}

// ----------------------------------------------------------------------------
// 13. BOOTSTRAP
// ----------------------------------------------------------------------------
async function init() {
  if (window.location.protocol === "file:") {
    el.protocolWarning.classList.remove("hidden");
  }
  setupEvents();
  await Promise.all([loadCatalog(), initFaceLandmarker()]);
}

init();
