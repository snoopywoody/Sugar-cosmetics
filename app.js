// ============================================================================
// SUGAR Shade Studio — White-Light Skin Scanner & Realistic Optical Try-On
// Runs 100% client-side using MediaPipe FaceLandmarker + HTML5 Canvas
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

  // Clean skin patches for dermatology-grade CIE L*a*b* sampling
  LEFT_CHEEK_PATCH: [118, 119, 100, 142, 205, 50, 123, 117],
  RIGHT_CHEEK_PATCH: [347, 348, 329, 371, 425, 280, 352, 346],
  FOREHEAD_PATCH: [109, 10, 338, 299, 151, 69],
};

// Category tabs for clean navigation across all 73 SUGAR products
const CATEGORY_TABS = [
  { id: "for_you", label: "✨ For Your Skin" },
  { id: "foundation", label: "Foundation" },
  { id: "concealer_compact", label: "Concealer & Compact" },
  { id: "lipstick", label: "Lipstick" },
  { id: "lip_gloss_liner", label: "Gloss & Lip Liner" },
  { id: "blush", label: "Blush" },
  { id: "bronzer_glow", label: "Bronzer & Glow" },
  { id: "kajal", label: "Kajal" },
  { id: "eyeliner", label: "Eyeliner" },
  { id: "eyeshadow", label: "Eyeshadow" },
  { id: "eyebrow", label: "Brows" },
];

// Default realism intensities per layer (tuned so nothing looks AI/fake)
const DEFAULT_INTENSITY = {
  foundation: 0.62,
  concealer: 0.55,
  compact_powder: 0.45,
  bronzer_contour: 0.50,
  blush: 0.55,
  highlighter: 0.52,
  face_palette: 0.52,
  eyeshadow: 0.52,
  eyeliner: 0.85,
  kajal: 0.82,
  eyebrow: 0.42,
  lip_liner: 0.72,
  lipstick: 0.78,
  lip_gloss: 0.65,
};

const LAYER_LABELS = {
  foundation: "Foundation",
  concealer: "Concealer",
  compact_powder: "Compact",
  bronzer_contour: "Bronzer",
  blush: "Blush",
  highlighter: "Highlighter",
  face_palette: "Face Palette",
  eyeshadow: "Eyeshadow",
  eyeliner: "Eyeliner",
  kajal: "Kajal",
  eyebrow: "Brows",
  lip_liner: "Lip Liner",
  lipstick: "Lipstick",
  lip_gloss: "Lip Gloss",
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
  faceLandmarker: null,
  stream: null,
  facingMode: "user",
  liveLoopTimer: null,
  liveBusy: false,
  lastGatePass: false,
  lastLighting: null,

  // Captured selfie + landmarks
  baseCanvas: document.createElement("canvas"),
  renderedCanvas: document.createElement("canvas"),
  workCanvas: document.createElement("canvas"),
  maskCanvas: document.createElement("canvas"),
  landmarks: null,
  skinProfile: null,

  // Active try-on layers: { [category]: { product, shade, intensity } }
  activeLayers: {},
  focusedLayer: null,
  eyelinerStyle: "wing",
  kajalStyle: "waterline",

  // Compare UI state
  splitEnabled: false,
  splitRatio: 0.5,
  holdingOriginal: false,

  // Catalog filter state
  activeTab: "for_you",
};

// ----------------------------------------------------------------------------
// 3. DOM REFERENCES
// ----------------------------------------------------------------------------
const el = {
  catalogBadge: document.getElementById("catalogBadge"),
  modelBadge: document.getElementById("modelBadge"),
  protocolWarning: document.getElementById("protocolWarning"),

  scannerView: document.getElementById("scannerView"),
  studioView: document.getElementById("studioView"),
  scanLoader: document.getElementById("scanLoader"),
  loaderText: document.getElementById("loaderText"),

  ringLightFrame: document.getElementById("ringLightFrame"),
  cameraVideo: document.getElementById("cameraVideo"),
  guideCanvas: document.getElementById("guideCanvas"),
  ovalStroke: document.getElementById("ovalStroke"),
  livePrompt: document.getElementById("livePrompt"),
  cameraPlaceholder: document.getElementById("cameraPlaceholder"),
  startCameraBtn: document.getElementById("startCameraBtn"),
  captureBtn: document.getElementById("captureBtn"),
  captureBtnText: document.getElementById("captureBtnText"),
  uploadInput: document.getElementById("uploadInput"),
  flipCameraBtn: document.getElementById("flipCameraBtn"),

  chkFace: document.getElementById("chkFace"),
  chkFaceDetail: document.getElementById("chkFaceDetail"),
  chkWhiteLight: document.getElementById("chkWhiteLight"),
  chkWhiteLightDetail: document.getElementById("chkWhiteLightDetail"),
  chkEven: document.getElementById("chkEven"),
  chkEvenDetail: document.getElementById("chkEvenDetail"),
  chkExposure: document.getElementById("chkExposure"),
  chkExposureDetail: document.getElementById("chkExposureDetail"),

  ringLightToggle: document.getElementById("ringLightToggle"),
  whitePaperToggle: document.getElementById("whitePaperToggle"),
  demoOverrideToggle: document.getElementById("demoOverrideToggle"),

  scannedSwatch: document.getElementById("scannedSwatch"),
  skinDepthLabel: document.getElementById("skinDepthLabel"),
  skinUndertoneLabel: document.getElementById("skinUndertoneLabel"),
  skinMetricsText: document.getElementById("skinMetricsText"),
  applyRecommendedLookBtn: document.getElementById("applyRecommendedLookBtn"),
  downloadLookBtn: document.getElementById("downloadLookBtn"),
  retakeBtn: document.getElementById("retakeBtn"),

  tryonStage: document.getElementById("tryonStage"),
  tryonCanvas: document.getElementById("tryonCanvas"),
  splitHandle: document.getElementById("splitHandle"),
  labelBefore: document.getElementById("labelBefore"),
  labelAfter: document.getElementById("labelAfter"),
  toggleSplitBtn: document.getElementById("toggleSplitBtn"),
  holdOriginalBtn: document.getElementById("holdOriginalBtn"),
  clearAllBtn: document.getElementById("clearAllBtn"),

  activeCountLabel: document.getElementById("activeCountLabel"),
  activeLayersList: document.getElementById("activeLayersList"),
  layerControls: document.getElementById("layerControls"),
  intensityLabel: document.getElementById("intensityLabel"),
  intensityValue: document.getElementById("intensityValue"),
  intensitySlider: document.getElementById("intensitySlider"),
  eyelinerStyleRow: document.getElementById("eyelinerStyleRow"),
  kajalStyleRow: document.getElementById("kajalStyleRow"),

  categoryTabs: document.getElementById("categoryTabs"),
  catalogSearch: document.getElementById("catalogSearch"),
  brandFilter: document.getElementById("brandFilter"),
  inStockOnly: document.getElementById("inStockOnly"),
  catalogList: document.getElementById("catalogList"),
};

// ----------------------------------------------------------------------------
// 4. COLOR SCIENCE UTILITIES (sRGB <-> CIE XYZ <-> CIE L*a*b*, ITA°, CCT)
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
  // D65 Reference White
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
  const dL = lab1.L - lab2.L;
  const da = lab1.a - lab2.a;
  const db = lab1.b - lab2.b;
  return Math.sqrt(dL * dL + da * da + db * db);
}

// Estimate Correlated Color Temperature (Kelvin) using McCamy's formula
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
  // Green/magenta deviation proxy relative to Planckian curve near D65
  const idealY = -3.0 * cx * cx + 2.87 * cx - 0.275;
  const tint = cy - idealY;
  return { cct: Math.round(cct), tint };
}

function classifySkinTone(lab) {
  // Dermatology ITA° (Individual Typology Angle)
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

  // Undertone via CIE L*a*b* hue angle (h = atan2(b*, a*)) & chroma
  const hueDeg = (Math.atan2(lab.b, lab.a) * 180) / Math.PI;
  const chroma = Math.sqrt(lab.a * lab.a + lab.b * lab.b);

  let undertone = "neutral";
  let undertoneLabel = "Neutral Undertone";
  if (hueDeg >= 66 && lab.a < 13 && lab.b >= 13) {
    undertone = "olive";
    undertoneLabel = "Olive Undertone";
  } else if (hueDeg >= 60 && lab.b >= 16) {
    undertone = "golden";
    undertoneLabel = "Warm Golden Undertone";
  } else if (hueDeg >= 55) {
    undertone = "warm";
    undertoneLabel = "Warm Undertone";
  } else if (hueDeg < 49 && chroma > 10) {
    undertone = "cool";
    undertoneLabel = "Cool Rosy Undertone";
  }

  return {
    depth,
    depthLabel: DEPTH_DISPLAY[depth] || "Medium",
    undertone,
    undertoneLabel,
    ita: Number(ita.toFixed(1)),
    hueDeg: Number(hueDeg.toFixed(1)),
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
    const intersect =
      yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-6) + xi;
    if (intersect) inside = !inside;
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

// Trimmed robust skin average: strips bright specular glare & dark shadows/hair/glasses
function robustSkinRgb(pixels) {
  if (!pixels || pixels.length === 0) return null;
  const enriched = pixels.map((p) => {
    const lum = 0.2126 * p.r + 0.7152 * p.g + 0.0722 * p.b;
    return { ...p, lum };
  });
  enriched.sort((a, b) => a.lum - b.lum);

  // Discard darkest 22% (hair/beard/shadows) and brightest 18% (oily specular glare)
  const start = Math.floor(enriched.length * 0.22);
  const end = Math.max(start + 1, Math.floor(enriched.length * 0.82));
  const slice = enriched.slice(start, end);

  let sr = 0,
    sg = 0,
    sb = 0;
  for (const p of slice) {
    sr += p.r;
    sg += p.g;
    sb += p.b;
  }
  const n = slice.length;
  const clipped = pixels.filter((p) => p.r > 246 && p.g > 246 && p.b > 246).length;
  return {
    r: sr / n,
    g: sg / n,
    b: sb / n,
    clippedRatio: clipped / pixels.length,
  };
}

// Estimate scene illuminant independently of skin color (bright neutral highlights + eye sclera + outer background)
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
      bgAll.push({ r, g, b, lum, sat });

      // Neutral white/light-grey surfaces & specular highlights carry true illuminant color
      if (lum > 150 && lum < 248 && sat < 0.28) {
        neutralHighs.push({ r, g, b, lum });
      }
    }
  }

  // Also sample brightest non-iris pixels inside eye openings (sclera)
  const leftEyePx = samplePolygonPixels(imgData, width, height, landmarks, LM.LEFT_EYE_FULL, 1);
  const rightEyePx = samplePolygonPixels(imgData, width, height, landmarks, LM.RIGHT_EYE_FULL, 1);
  const scleraCandidates = [...leftEyePx, ...rightEyePx]
    .map((p) => ({ ...p, lum: 0.2126 * p.r + 0.7152 * p.g + 0.0722 * p.b }))
    .sort((a, b) => b.lum - a.lum);
  const scleraTop = scleraCandidates.slice(0, Math.max(8, Math.floor(scleraCandidates.length * 0.25)));

  let refPixels = neutralHighs;
  let sourceUsed = "neutral_scene";

  if (whitePaperMode && neutralHighs.length >= 25) {
    // Take top 35% brightest neutral pixels (the white sheet held next to face)
    neutralHighs.sort((a, b) => b.lum - a.lum);
    refPixels = neutralHighs.slice(0, Math.max(20, Math.floor(neutralHighs.length * 0.35)));
    sourceUsed = "white_paper";
  } else if (neutralHighs.length >= 20) {
    neutralHighs.sort((a, b) => b.lum - a.lum);
    refPixels = [...neutralHighs.slice(0, 120), ...scleraTop];
    sourceUsed = "highlights_and_sclera";
  } else if (scleraTop.length >= 8) {
    refPixels = scleraTop;
    sourceUsed = "eye_sclera";
  } else {
    refPixels = bgAll.filter((p) => p.lum > 70 && p.lum < 245);
    sourceUsed = "ambient_scene";
  }

  if (!refPixels.length) {
    return { r: 220, g: 220, b: 220, cct: 5500, tint: 0, gain: { r: 1, g: 1, b: 1 }, sourceUsed };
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

  // Per-channel white-balance correction gains (used when White Paper Calibration is ON)
  const gray = (mr + mg + mb) / 3;
  const clampGain = (v) => Math.max(0.78, Math.min(1.28, v));
  const gain = {
    r: clampGain(gray / Math.max(1, mr)),
    g: clampGain(gray / Math.max(1, mg)),
    b: clampGain(gray / Math.max(1, mb)),
  };

  return { r: mr, g: mg, b: mb, cct, tint, gain, sourceUsed };
}

function evaluateFrameAndLighting(canvas, landmarks, whitePaperMode = false) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const w = canvas.width;
  const h = canvas.height;
  const imgData = ctx.getImageData(0, 0, w, h);

  // 1. Face framing, size, roll, and yaw check
  let minX = 1,
    maxX = 0,
    minY = 1,
    maxY = 0;
  for (const idx of LM.FACE_OVAL) {
    const pt = landmarks[idx];
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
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
  const eyeMidX = (leftOuter.x + rightOuter.x) / 2;
  const yawOffset = Math.abs(noseTip.x - eyeMidX) / Math.max(0.05, faceW);

  let faceOk = true;
  let faceMsg = "Centered & looking straight";
  if (faceW < 0.25) {
    faceOk = false;
    faceMsg = "Move closer to the camera";
  } else if (faceW > 0.78 || faceH > 0.86) {
    faceOk = false;
    faceMsg = "Step slightly back into the oval";
  } else if (Math.abs(cx - 0.5) > 0.14 || Math.abs(cy - 0.49) > 0.14) {
    faceOk = false;
    faceMsg = "Center your face inside the oval";
  } else if (Math.abs(rollDeg) > 12) {
    faceOk = false;
    faceMsg = "Keep your head level";
  } else if (yawOffset > 0.16) {
    faceOk = false;
    faceMsg = "Look straight ahead (don't turn sideways)";
  }

  // 2. Sample skin patches (left cheek, right cheek, forehead)
  const leftPx = samplePolygonPixels(imgData, w, h, landmarks, LM.LEFT_CHEEK_PATCH, 2);
  const rightPx = samplePolygonPixels(imgData, w, h, landmarks, LM.RIGHT_CHEEK_PATCH, 2);
  const forePx = samplePolygonPixels(imgData, w, h, landmarks, LM.FOREHEAD_PATCH, 2);

  const leftRgb = robustSkinRgb(leftPx);
  const rightRgb = robustSkinRgb(rightPx);
  const foreRgb = robustSkinRgb(forePx);
  const allSkinRgb = robustSkinRgb([...leftPx, ...rightPx, ...forePx]);

  if (!leftRgb || !rightRgb || !allSkinRgb) {
    return {
      allPass: false,
      faceOk: false,
      faceMsg: "Face not clearly visible",
      whiteLightOk: false,
      whiteLightMsg: "Waiting for face...",
      evenOk: false,
      evenMsg: "Waiting for face...",
      exposureOk: false,
      exposureMsg: "Waiting for face...",
      skinRgb: null,
      illuminant: null,
    };
  }

  const leftLab = rgbToLab(leftRgb.r, leftRgb.g, leftRgb.b);
  const rightLab = rgbToLab(rightRgb.r, rightRgb.g, rightRgb.b);
  const skinLabRaw = rgbToLab(allSkinRgb.r, allSkinRgb.g, allSkinRgb.b);

  // 3. Evenness check (left vs right cheek luminance difference)
  const lrDiff = Math.abs(leftLab.L - rightLab.L);
  const evenOk = lrDiff <= 10.5;
  const evenMsg = evenOk
    ? `Balanced lighting (ΔL ${lrDiff.toFixed(1)})`
    : leftLab.L > rightLab.L
    ? "Shadow on right cheek — turn slightly toward light"
    : "Shadow on left cheek — turn slightly toward light";

  // 4. Exposure check
  const exposureOk =
    skinLabRaw.L >= 28 && skinLabRaw.L <= 89 && allSkinRgb.clippedRatio < 0.14;
  let exposureMsg = `Good exposure (L* ${skinLabRaw.L.toFixed(0)})`;
  if (skinLabRaw.L < 28) exposureMsg = "Too dim — move to brighter white light";
  else if (skinLabRaw.L > 89 || allSkinRgb.clippedRatio >= 0.14)
    exposureMsg = "Too bright / glare — step slightly away from direct bulb";

  // 5. White-Light Color Temperature Gate (4200K–6900K neutral white light)
  const illuminant = estimateSceneIlluminant(imgData, w, h, landmarks, whitePaperMode);
  const cct = illuminant.cct;
  const tintOk = Math.abs(illuminant.tint) < 0.038;
  const whiteLightOk = cct >= 4200 && cct <= 6900 && tintOk;

  let whiteLightMsg = `Neutral white light (${cct}K)`;
  if (cct < 4200) {
    whiteLightMsg = `Warm yellow light (${cct}K) — switch to white light or window`;
  } else if (cct > 6900) {
    whiteLightMsg = `Cool blue light (${cct}K) — move to neutral white light`;
  } else if (!tintOk) {
    whiteLightMsg = `Color tint detected (${cct}K) — use plain white light`;
  }

  // Apply gentle white-paper WB correction to final sampled skin RGB when enabled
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
// 6. SUGAR COSMETICS SKIN-TONE MATCHING ENGINE
// ----------------------------------------------------------------------------
function scoreShadeForSkin(product, shade, profile) {
  if (!profile) return { score: 0, badge: "" };

  const cat = product.category;
  const shadeRgb = hexToRgb(shade.hex);
  const shadeLab = rgbToLab(shadeRgb.r, shadeRgb.g, shadeRgb.b);

  // Base products (Foundation, Concealer, Compact): exact CIE L*a*b* ΔE + depth/undertone rules
  if (cat === "foundation" || cat === "concealer" || cat === "compact_powder") {
    // Concealers look best ~2-3 L* points lighter than foundation to brighten under-eyes
    const targetLab =
      cat === "concealer"
        ? { L: Math.min(92, profile.lab.L + 3.0), a: profile.lab.a, b: profile.lab.b }
        : profile.lab;

    const dE = deltaE(targetLab, shadeLab);

    const userDepthIdx = Math.max(0, DEPTH_ORDER.indexOf(profile.depth));
    const shadeDepthIdx = DEPTH_ORDER.indexOf(shade.skin_depth || "medium");
    const depthDiff =
      shadeDepthIdx >= 0 ? Math.abs(userDepthIdx - shadeDepthIdx) : 1.5;

    let utPenalty = 0;
    const sUt = shade.undertone_hint || "neutral";
    const uUt = profile.undertone;
    if (sUt === uUt) utPenalty = 0;
    else if (
      (uUt === "golden" && sUt === "warm") ||
      (uUt === "warm" && sUt === "golden")
    )
      utPenalty = 2;
    else if (sUt === "neutral" || uUt === "neutral") utPenalty = 4;
    else if (uUt === "olive" && (sUt === "golden" || sUt === "warm")) utPenalty = 4;
    else utPenalty = 11;

    // Combined perceptual + Indian undertone match %
    const rawPenalty = dE * 1.45 + depthDiff * 7.5 + utPenalty;
    const pct = Math.max(52, Math.min(99, Math.round(100 - rawPenalty * 0.85)));
    let badge = "";
    if (pct >= 88) badge = `${pct}% Match`;
    else if (pct >= 78) badge = `${pct}% Close`;
    return { score: pct, badge, isTop: pct >= 88 };
  }

  // Lipsticks, Lip Glosses, Lip Liners: depth-contrast + undertone harmony
  if (cat === "lipstick" || cat === "lip_gloss" || cat === "lip_liner") {
    const shadeHue = (Math.atan2(shadeLab.b, shadeLab.a) * 180) / Math.PI;
    const isWarmShade = shadeHue >= 26 || shade.undertone_hint === "warm";
    const isCoolShade = shadeHue < 18 || shade.undertone_hint === "cool";
    const isDeepSkin = ["medium_tan", "tan", "medium_deep", "deep"].includes(profile.depth);
    const isLightSkin = ["fair", "light"].includes(profile.depth);

    let score = 75;
    // Prevent chalky pale shades on deeper Indian skin tones
    if (isDeepSkin && shadeLab.L > 58) score -= 24;
    if (isDeepSkin && shadeLab.L <= 46) score += 12;
    if (isLightSkin && shadeLab.L >= 36 && shadeLab.L <= 62) score += 8;

    if (["warm", "golden", "olive"].includes(profile.undertone)) {
      if (isWarmShade) score += 14;
      else if (isCoolShade) score -= 4;
      else score += 6;
    } else if (profile.undertone === "cool") {
      if (isCoolShade) score += 14;
      else if (isWarmShade) score -= 4;
      else score += 6;
    } else {
      score += 10; // Neutral flatters nearly all lip shades
    }

    if (shade.available) score += 3;
    score = Math.max(50, Math.min(98, Math.round(score)));
    const badge = score >= 88 ? "Best for you" : score >= 80 ? "Flattering" : "";
    return { score, badge, isTop: score >= 88 };
  }

  // Blushes & Face Palettes: avoid chalky pale pinks on deeper skin, match undertone
  if (cat === "blush" || cat === "face_palette") {
    const shadeHue = (Math.atan2(shadeLab.b, shadeLab.a) * 180) / Math.PI;
    const isDeepSkin = ["medium_tan", "tan", "medium_deep", "deep"].includes(profile.depth);
    let score = 76;
    if (isDeepSkin && shadeLab.L > 64) score -= 20;
    if (isDeepSkin && shadeLab.L < 54) score += 12;
    if (["warm", "golden", "olive"].includes(profile.undertone) && shadeHue >= 22) score += 14;
    if (profile.undertone === "cool" && shadeHue < 22) score += 14;
    if (profile.undertone === "neutral") score += 10;
    if (shade.available) score += 3;
    score = Math.max(50, Math.min(98, Math.round(score)));
    const badge = score >= 88 ? "Best for you" : score >= 80 ? "Flattering" : "";
    return { score, badge, isTop: score >= 88 };
  }

  // Highlighter / Bronzer / Eyes / Brows
  let score = 80;
  if (shade.undertone_hint === profile.undertone) score += 12;
  if (
    ["warm", "golden", "olive"].includes(profile.undertone) &&
    (shade.undertone_hint === "warm" || shade.shade_name.toLowerCase().includes("gold") || shade.shade_name.toLowerCase().includes("peach"))
  ) {
    score += 10;
  }
  if (cat === "kajal" || cat === "eyeliner") {
    if (shade.shade_name.toLowerCase().includes("black")) score += 12;
  }
  if (shade.available) score += 3;
  score = Math.max(55, Math.min(96, Math.round(score)));
  const badge = score >= 88 ? "Top pick" : "";
  return { score, badge, isTop: score >= 88 };
}

function getBestRecommendedLook() {
  const pickBest = (cat) => {
    let best = null;
    for (const p of state.catalog) {
      if (p.category !== cat) continue;
      for (const s of p.shades) {
        const sc = scoreShadeForSkin(p, s, state.skinProfile);
        // Prefer in-stock hero items slightly for the 1-click full look
        const rank = sc.score + (s.available ? 4 : 0);
        if (!best || rank > best.rank) {
          best = { product: p, shade: s, rank };
        }
      }
    }
    return best;
  };

  return {
    foundation: pickBest("foundation"),
    blush: pickBest("blush"),
    kajal: pickBest("kajal"),
    eyeliner: pickBest("eyeliner"),
    lipstick: pickBest("lipstick"),
  };
}

// ----------------------------------------------------------------------------
// 7. REALISTIC OPTICAL MAKEUP RENDERING ENGINE (HTML5 Canvas)
// ----------------------------------------------------------------------------
function pt(landmarks, idx, w, h) {
  return { x: landmarks[idx].x * w, y: landmarks[idx].y * h };
}

function traceSmoothPolygon(ctx, points, close = true) {
  if (!points.length) return;
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) {
    ctx.lineTo(points[i].x, points[i].y);
  }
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

function scalePolygonFromCenter(points, scale) {
  const c = centroid(points);
  return points.map((p) => ({
    x: c.x + (p.x - c.x) * scale,
    y: c.y + (p.y - c.y) * scale,
  }));
}

function getFaceMetrics(landmarks, w, h) {
  const leftEdge = pt(landmarks, 234, w, h);
  const rightEdge = pt(landmarks, 454, w, h);
  const topHead = pt(landmarks, 10, w, h);
  const chin = pt(landmarks, 152, w, h);
  const faceWidth = dist(leftEdge, rightEdge);
  const faceHeight = dist(topHead, chin);
  const leftEyeW = dist(pt(landmarks, 33, w, h), pt(landmarks, 133, w, h));
  const rightEyeW = dist(pt(landmarks, 263, w, h), pt(landmarks, 362, w, h));
  const eyeWidth = (leftEyeW + rightEyeW) / 2;
  return { faceWidth, faceHeight, eyeWidth };
}

// Build feathered face-skin mask (face oval minus eyes, brows, lips, nostrils)
function buildSkinMask(maskCtx, landmarks, w, h, blurPx) {
  maskCtx.clearRect(0, 0, w, h);
  maskCtx.save();
  maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;

  const oval = scalePolygonFromCenter(
    LM.FACE_OVAL.map((i) => pt(landmarks, i, w, h)),
    0.985
  );
  maskCtx.fillStyle = "#ffffff";
  maskCtx.beginPath();
  traceSmoothPolygon(maskCtx, oval, true);
  maskCtx.fill();

  // Punch out eyes, brows, lips, nostrils cleanly so foundation never covers them
  maskCtx.globalCompositeOperation = "destination-out";

  const punchPoly = (indices, scale = 1.0) => {
    const pts = scalePolygonFromCenter(
      indices.map((i) => pt(landmarks, i, w, h)),
      scale
    );
    maskCtx.beginPath();
    traceSmoothPolygon(maskCtx, pts, true);
    maskCtx.fill();
  };

  punchPoly(LM.LEFT_EYE_FULL, 1.24);
  punchPoly(LM.RIGHT_EYE_FULL, 1.24);
  punchPoly(LM.LEFT_BROW, 1.15);
  punchPoly(LM.RIGHT_BROW, 1.15);
  punchPoly(LM.LIPS_OUTER, 1.06);

  // Subtle nostril cutouts
  const noseTip = pt(landmarks, 2, w, h);
  const leftNostril = pt(landmarks, 98, w, h);
  const rightNostril = pt(landmarks, 327, w, h);
  const nr = dist(leftNostril, rightNostril) * 0.16;
  maskCtx.beginPath();
  maskCtx.arc((leftNostril.x + noseTip.x) / 2, (leftNostril.y + noseTip.y) / 2, nr, 0, Math.PI * 2);
  maskCtx.arc((rightNostril.x + noseTip.x) / 2, (rightNostril.y + noseTip.y) / 2, nr, 0, Math.PI * 2);
  maskCtx.fill();

  maskCtx.restore();
}

// Helper: fill a masked pigment layer onto workCanvas, then blend onto outCtx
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

function renderFoundationLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  const blurPx = Math.max(4, metrics.faceWidth * 0.032);
  buildSkinMask(maskCtx, landmarks, w, h, blurPx);

  const isCompact = product.category === "compact_powder";
  const mult = isCompact ? 0.65 : 1.0;

  // Pass 1: Undertone & hue shift preserving 100% of real skin luminance/pores
  compositeMaskedColor(outCtx, w, h, shade.hex, "color", 0.34 * intensity * mult);
  // Pass 2: Depth accuracy (shows true lightness/ashiness vs warmth)
  compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.30 * intensity * mult);
  // Pass 3: Subtle real-world tone-evening coverage
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.14 * intensity * mult);

  // Dewy finish: whisper of natural radiance on high points
  if (product.finish === "dewy") {
    renderHighlighterPoints(outCtx, landmarks, w, h, metrics, "#fff6eb", 0.18 * intensity);
  }
}

function renderConcealerLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);
  maskCtx.save();
  maskCtx.filter = `blur(${Math.max(4, metrics.eyeWidth * 0.22).toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";

  const drawUnderEye = (upperIdx, lowerIdx) => {
    const pts = [
      ...upperIdx.map((i) => pt(landmarks, i, w, h)),
      ...lowerIdx.map((i) => pt(landmarks, i, w, h)),
    ];
    maskCtx.beginPath();
    traceSmoothPolygon(maskCtx, pts, true);
    maskCtx.fill();
  };

  drawUnderEye(LM.LEFT_EYE_LOWER, LM.LEFT_UNDEREYE_BOTTOM);
  drawUnderEye(LM.RIGHT_EYE_LOWER, LM.RIGHT_UNDEREYE_BOTTOM);

  // Keep actual eye opening clean
  maskCtx.globalCompositeOperation = "destination-out";
  for (const eyeRing of [LM.LEFT_EYE_FULL, LM.RIGHT_EYE_FULL]) {
    const pts = scalePolygonFromCenter(
      eyeRing.map((i) => pt(landmarks, i, w, h)),
      1.12
    );
    maskCtx.beginPath();
    traceSmoothPolygon(maskCtx, pts, true);
    maskCtx.fill();
  }
  maskCtx.restore();

  compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.32 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.22 * intensity);
}

function clipMaskToFaceOval(maskCtx, landmarks, w, h) {
  maskCtx.save();
  maskCtx.globalCompositeOperation = "destination-in";
  const oval = scalePolygonFromCenter(
    LM.FACE_OVAL.map((i) => pt(landmarks, i, w, h)),
    0.96
  );
  maskCtx.fillStyle = "#ffffff";
  maskCtx.beginPath();
  traceSmoothPolygon(maskCtx, oval, true);
  maskCtx.fill();
  maskCtx.restore();
}

function drawTiltedRadialMask(ctx, cx, cy, rx, ry, angleRad) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angleRad);
  ctx.scale(1, ry / rx);
  const grad = ctx.createRadialGradient(0, 0, rx * 0.08, 0, 0, rx);
  grad.addColorStop(0, "rgba(255,255,255,0.92)");
  grad.addColorStop(0.55, "rgba(255,255,255,0.45)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(0, 0, rx, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function renderBlushLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);

  const lApple = pt(landmarks, 50, w, h);
  const lBone = pt(landmarks, 123, w, h);
  const rApple = pt(landmarks, 280, w, h);
  const rBone = pt(landmarks, 352, w, h);

  const rx = metrics.faceWidth * 0.165;
  const ry = metrics.faceWidth * 0.11;

  const lCenter = { x: (lApple.x + lBone.x) / 2, y: (lApple.y + lBone.y) / 2 };
  const lAngle = Math.atan2(lBone.y - lApple.y, lBone.x - lApple.x);
  drawTiltedRadialMask(maskCtx, lCenter.x, lCenter.y, rx, ry, lAngle);

  const rCenter = { x: (rApple.x + rBone.x) / 2, y: (rApple.y + rBone.y) / 2 };
  const rAngle = Math.atan2(rBone.y - rApple.y, rBone.x - rApple.x);
  drawTiltedRadialMask(maskCtx, rCenter.x, rCenter.y, rx, ry, rAngle);

  clipMaskToFaceOval(maskCtx, landmarks, w, h);

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.38 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.24 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.08 * intensity);

  if (product.finish === "dewy" || product.finish === "shimmer") {
    renderHighlighterPoints(outCtx, landmarks, w, h, metrics, "#ffe7ec", 0.16 * intensity);
  }
}

function renderBronzerLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);

  const rx = metrics.faceWidth * 0.15;
  const ry = metrics.faceWidth * 0.07;

  // Cheekbone hollows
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

  // Outer forehead temples
  const lTemple = pt(landmarks, 54, w, h);
  const rTemple = pt(landmarks, 284, w, h);
  drawTiltedRadialMask(maskCtx, lTemple.x, lTemple.y, rx * 0.8, ry * 0.9, -0.4);
  drawTiltedRadialMask(maskCtx, rTemple.x, rTemple.y, rx * 0.8, ry * 0.9, 0.4);

  clipMaskToFaceOval(maskCtx, landmarks, w, h);

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.34 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.16 * intensity);
}

function renderHighlighterPoints(outCtx, landmarks, w, h, metrics, hex, alpha) {
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);

  const lHigh = centroid([116, 117, 123].map((i) => pt(landmarks, i, w, h)));
  const rHigh = centroid([345, 346, 352].map((i) => pt(landmarks, i, w, h)));
  const rx = metrics.faceWidth * 0.11;
  const ry = metrics.faceWidth * 0.045;

  drawTiltedRadialMask(maskCtx, lHigh.x, lHigh.y, rx, ry, -0.35);
  drawTiltedRadialMask(maskCtx, rHigh.x, rHigh.y, rx, ry, 0.35);

  // Nose bridge + tip glow
  const noseMid = pt(landmarks, 197, w, h);
  const noseTip = pt(landmarks, 4, w, h);
  drawTiltedRadialMask(maskCtx, noseMid.x, noseMid.y, metrics.faceWidth * 0.025, metrics.faceWidth * 0.075, 0);
  drawTiltedRadialMask(maskCtx, noseTip.x, noseTip.y, metrics.faceWidth * 0.032, metrics.faceWidth * 0.032, 0);

  // Cupid's bow whisper
  const cupid = pt(landmarks, 0, w, h);
  drawTiltedRadialMask(maskCtx, cupid.x, cupid.y - metrics.faceWidth * 0.012, metrics.faceWidth * 0.035, metrics.faceWidth * 0.016, 0);

  clipMaskToFaceOval(maskCtx, landmarks, w, h);
  compositeMaskedColor(outCtx, w, h, hex, "screen", alpha);
  compositeMaskedColor(outCtx, w, h, hex, "soft-light", alpha * 0.7);
}

function renderEyeshadowLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);
  maskCtx.save();
  maskCtx.filter = `blur(${Math.max(3, metrics.eyeWidth * 0.16).toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";

  const drawLid = (upperIdx, creaseIdx) => {
    const pts = [
      ...upperIdx.map((i) => pt(landmarks, i, w, h)),
      ...creaseIdx.slice().reverse().map((i) => pt(landmarks, i, w, h)),
    ];
    maskCtx.beginPath();
    traceSmoothPolygon(maskCtx, pts, true);
    maskCtx.fill();
  };

  drawLid(LM.LEFT_EYE_UPPER, LM.LEFT_EYESHADOW_TOP);
  drawLid(LM.RIGHT_EYE_UPPER, LM.RIGHT_EYESHADOW_TOP);

  // Punch out the eye opening so eyeball stays crystal clear
  maskCtx.globalCompositeOperation = "destination-out";
  for (const ring of [LM.LEFT_EYE_FULL, LM.RIGHT_EYE_FULL]) {
    maskCtx.beginPath();
    traceSmoothPolygon(maskCtx, ring.map((i) => pt(landmarks, i, w, h)), true);
    maskCtx.fill();
  }
  maskCtx.restore();

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.56 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.18 * intensity);
  if (product.finish === "shimmer" || product.finish === "gloss") {
    compositeMaskedColor(outCtx, w, h, shade.hex, "screen", 0.22 * intensity);
  }
}

function renderEyebrowLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);
  maskCtx.save();
  maskCtx.filter = `blur(${Math.max(1.5, metrics.eyeWidth * 0.06).toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";
  for (const ring of [LM.LEFT_BROW, LM.RIGHT_BROW]) {
    maskCtx.beginPath();
    traceSmoothPolygon(maskCtx, ring.map((i) => pt(landmarks, i, w, h)), true);
    maskCtx.fill();
  }
  maskCtx.restore();

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.62 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.12 * intensity);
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
      // Push outward onto lower waterline & lash root
      const push = metrics.eyeWidth * (isSmoked ? 0.042 : 0.025);
      return { x: p.x + (dx / d) * push, y: p.y + (dy / d) * push };
    });

    maskCtx.save();
    maskCtx.lineCap = "round";
    maskCtx.lineJoin = "round";
    maskCtx.strokeStyle = "#ffffff";
    maskCtx.filter = `blur(${Math.max(1, metrics.eyeWidth * (isSmoked ? 0.08 : 0.032)).toFixed(1)}px)`;

    // Taper from outer corner (index 0) to inner tear duct (last index)
    for (let i = 0; i < pts.length - 1; i++) {
      const t = i / (pts.length - 1);
      const thickness =
        metrics.eyeWidth *
        (isSmoked ? 0.115 * (1 - 0.52 * t) : 0.062 * (1 - 0.55 * t));
      maskCtx.lineWidth = Math.max(1.2, thickness);
      maskCtx.beginPath();
      maskCtx.moveTo(pts[i].x, pts[i].y);
      maskCtx.lineTo(pts[i + 1].x, pts[i + 1].y);
      maskCtx.stroke();
    }
    maskCtx.restore();
  };

  drawWaterline(LM.LEFT_EYE_LOWER, LM.LEFT_EYE_FULL);
  drawWaterline(LM.RIGHT_EYE_LOWER, LM.RIGHT_EYE_FULL);

  // Never let kajal cover the iris/sclera inside the eye opening
  maskCtx.save();
  maskCtx.globalCompositeOperation = "destination-out";
  maskCtx.fillStyle = "#ffffff";
  for (const ring of [LM.LEFT_EYE_FULL, LM.RIGHT_EYE_FULL]) {
    const inset = scalePolygonFromCenter(
      ring.map((i) => pt(landmarks, i, w, h)),
      0.92
    );
    maskCtx.beginPath();
    traceSmoothPolygon(maskCtx, inset, true);
    maskCtx.fill();
  }
  maskCtx.restore();

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.85 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.55 * intensity);
}

function renderEyelinerLayer(outCtx, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const style = state.eyelinerStyle; // "classic" | "wing" | "cat"
  const maskCtx = state.maskCanvas.getContext("2d");
  maskCtx.clearRect(0, 0, w, h);

  const drawUpperLiner = (upperIdx, lowerOuterIdx, browTailIdx, eyeFullIdx) => {
    const center = centroid(eyeFullIdx.map((i) => pt(landmarks, i, w, h)));
    const rawPts = upperIdx.map((i) => pt(landmarks, i, w, h));
    const eyeW = dist(rawPts[0], rawPts[rawPts.length - 1]);

    // Shift slightly upward onto the lash line
    const pts = rawPts.map((p) => {
      const dx = p.x - center.x;
      const dy = p.y - center.y;
      const d = Math.hypot(dx, dy) || 1;
      return { x: p.x + (dx / d) * eyeW * 0.025, y: p.y + (dy / d) * eyeW * 0.03 };
    });

    const maxThick =
      style === "cat" ? eyeW * 0.115 : style === "wing" ? eyeW * 0.082 : eyeW * 0.065;

    maskCtx.save();
    maskCtx.fillStyle = "#ffffff";
    maskCtx.filter = `blur(${Math.max(0.7, eyeW * 0.018).toFixed(1)}px)`;

    // Build tapered closed ribbon along upper lash line (outer corner 0 -> inner corner N-1)
    const outerTop = [];
    for (let i = 0; i < pts.length; i++) {
      const t = i / (pts.length - 1); // 0 = outer corner, 1 = inner corner
      const thick = maxThick * Math.pow(1 - t * 0.82, 0.9);
      outerTop.push({ x: pts[i].x, y: pts[i].y - thick });
    }

    // Add anatomically aligned flick/wing pointing naturally toward brow tail
    if (style === "wing" || style === "cat") {
      const outerCorner = pts[0];
      const lowerNext = pt(landmarks, lowerOuterIdx, w, h);
      const browTail = pt(landmarks, browTailIdx, w, h);

      // Blend natural lower-lash continuation vector with outer-corner-to-brow-tail vector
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

      const wingLen = eyeW * (style === "cat" ? 0.34 : 0.21);
      const wingTip = {
        x: outerCorner.x + wx * wingLen,
        y: outerCorner.y + wy * wingLen,
      };

      maskCtx.beginPath();
      maskCtx.moveTo(wingTip.x, wingTip.y);
      traceSmoothCurve(maskCtx, outerTop);
      for (let i = pts.length - 1; i >= 0; i--) {
        maskCtx.lineTo(pts[i].x, pts[i].y);
      }
      maskCtx.closePath();
      maskCtx.fill();
    } else {
      maskCtx.beginPath();
      traceSmoothCurve(maskCtx, outerTop);
      for (let i = pts.length - 1; i >= 0; i--) {
        maskCtx.lineTo(pts[i].x, pts[i].y);
      }
      maskCtx.closePath();
      maskCtx.fill();
    }
    maskCtx.restore();
  };

  drawUpperLiner(LM.LEFT_EYE_UPPER, 7, 70, LM.LEFT_EYE_FULL);
  drawUpperLiner(LM.RIGHT_EYE_UPPER, 249, 300, LM.RIGHT_EYE_FULL);

  // Keep inner eye opening untouched
  maskCtx.save();
  maskCtx.globalCompositeOperation = "destination-out";
  maskCtx.fillStyle = "#ffffff";
  for (const ring of [LM.LEFT_EYE_FULL, LM.RIGHT_EYE_FULL]) {
    const inset = scalePolygonFromCenter(
      ring.map((i) => pt(landmarks, i, w, h)),
      0.94
    );
    maskCtx.beginPath();
    traceSmoothPolygon(maskCtx, inset, true);
    maskCtx.fill();
  }
  maskCtx.restore();

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.90 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.78 * intensity);
  if (product.finish === "gloss") {
    compositeMaskedColor(outCtx, w, h, "#ffffff", "screen", 0.12 * intensity);
  }
}

function buildLipMask(maskCtx, landmarks, w, h, blurPx) {
  maskCtx.clearRect(0, 0, w, h);
  maskCtx.save();
  maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";

  const outer = LM.LIPS_OUTER.map((i) => pt(landmarks, i, w, h));
  const inner = LM.LIPS_INNER.map((i) => pt(landmarks, i, w, h));

  maskCtx.beginPath();
  traceSmoothPolygon(maskCtx, outer, true);
  traceSmoothPolygon(maskCtx, inner, true);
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
  maskCtx.lineWidth = Math.max(1.8, lipW * 0.042);
  maskCtx.lineJoin = "round";
  maskCtx.filter = `blur(${Math.max(1.0, lipW * 0.018).toFixed(1)}px)`;
  maskCtx.beginPath();
  traceSmoothPolygon(maskCtx, outer, true);
  maskCtx.stroke();
  maskCtx.restore();

  compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.72 * intensity);
  compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.25 * intensity);
}

function renderLipLayer(outCtx, landmarks, w, h, metrics, layer, isGloss = false) {
  const { shade, product, intensity } = layer;
  const lipH = dist(pt(landmarks, 0, w, h), pt(landmarks, 17, w, h));
  const lipW = dist(pt(landmarks, 61, w, h), pt(landmarks, 291, w, h));
  const blurPx = Math.max(1.2, lipH * 0.055);

  const maskCtx = state.maskCanvas.getContext("2d");
  buildLipMask(maskCtx, landmarks, w, h, blurPx);

  const finish = isGloss ? "gloss" : product.finish;

  if (finish === "gloss") {
    // Translucent juicy tint + specular wet-light reflection
    compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.44 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.18 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.22 * intensity);
  } else if (finish === "satin") {
    compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.62 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.28 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.16 * intensity);
  } else {
    // Rich velvet matte preserving real lip lines & natural depth
    compositeMaskedColor(outCtx, w, h, shade.hex, "multiply", 0.68 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "source-over", 0.32 * intensity);
    compositeMaskedColor(outCtx, w, h, shade.hex, "soft-light", 0.14 * intensity);
  }

  // Realistic specular sheen for Gloss & Satin finishes (clipped strictly inside lip mask)
  if (finish === "gloss" || finish === "satin") {
    const shineStrength = finish === "gloss" ? 0.42 * intensity : 0.16 * intensity;
    const workCtx = state.workCanvas.getContext("2d");
    workCtx.clearRect(0, 0, w, h);
    workCtx.save();
    workCtx.filter = `blur(${Math.max(2.2, lipH * 0.11).toFixed(1)}px)`;
    workCtx.strokeStyle = "#ffffff";
    workCtx.lineCap = "round";

    // Lower lip central cushion highlight
    const pL = pt(landmarks, 84, w, h);
    const pC = pt(landmarks, 17, w, h);
    const pR = pt(landmarks, 314, w, h);
    const innerC = pt(landmarks, 14, w, h);
    const midY = (pC.y + innerC.y) / 2;

    workCtx.lineWidth = Math.max(2, lipH * (finish === "gloss" ? 0.18 : 0.10));
    workCtx.beginPath();
    workCtx.moveTo(pL.x, midY);
    workCtx.quadraticCurveTo(pC.x, midY + lipH * 0.04, pR.x, midY);
    workCtx.stroke();

    // Subtle Cupid's bow light catch
    const cL = pt(landmarks, 37, w, h);
    const cR = pt(landmarks, 267, w, h);
    workCtx.lineWidth = Math.max(1.5, lipH * 0.08);
    workCtx.beginPath();
    workCtx.moveTo(cL.x, cL.y + lipH * 0.06);
    workCtx.lineTo(cR.x, cR.y + lipH * 0.06);
    workCtx.stroke();

    // Clip highlights strictly to lips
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

// Master compositor — renders makeup in exact real-world application order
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

  // Real makeup application sequence (base -> contour/blush -> eyes -> lips)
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
      0.34 * layers.highlighter.intensity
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

// Fast 60fps view composite handling Before / After split & Hold-for-Original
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
    el.splitHandle.classList.add("active");
    el.splitHandle.style.left = `${(state.splitRatio * 100).toFixed(1)}%`;
    el.labelBefore.classList.remove("hidden");
    el.labelAfter.classList.remove("hidden");
  } else {
    ctx.drawImage(state.renderedCanvas, 0, 0);
    el.splitHandle.classList.remove("active");
    el.labelBefore.classList.add("hidden");
    el.labelAfter.classList.remove("hidden");
  }
}

// ----------------------------------------------------------------------------
// 8. MEDIAPIPE FACE LANDMARKER INITIALIZATION
// ----------------------------------------------------------------------------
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

    state.faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
      baseOptions: {
        modelAssetPath: MEDIAPIPE_MODEL_URL,
        delegate: "GPU",
      },
      runningMode: "IMAGE",
      numFaces: 1,
      minFaceDetectionConfidence: 0.55,
      minFacePresenceConfidence: 0.55,
    });

    el.modelBadge.textContent = "478-Point Face AI Ready";
    el.modelBadge.className = "pill pill-ok";
  } catch (err) {
    console.warn("GPU FaceLandmarker init failed, retrying CPU:", err);
    try {
      const visionMod = await import(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs"
      );
      const { FaceLandmarker, FilesetResolver } = visionMod;
      const filesetResolver = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
      state.faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath: MEDIAPIPE_MODEL_URL,
          delegate: "CPU",
        },
        runningMode: "IMAGE",
        numFaces: 1,
      });
      el.modelBadge.textContent = "Face AI Ready (CPU)";
      el.modelBadge.className = "pill pill-ok";
    } catch (cpuErr) {
      console.error("MediaPipe load error:", cpuErr);
      el.modelBadge.textContent = "Face AI Failed — Check Internet";
    }
  }
}

async function loadCatalog() {
  try {
    const resp = await fetch("products.json", { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.catalog = await resp.json();
    const totalShades = state.catalog.reduce((sum, p) => sum + p.shades.length, 0);
    el.catalogBadge.textContent = `${state.catalog.length} Products · ${totalShades} Shades`;
    el.catalogBadge.className = "pill pill-ok";
  } catch (err) {
    console.error("Failed to load products.json:", err);
    el.catalogBadge.textContent = "products.json missing";
    el.protocolWarning.classList.remove("hidden");
  }
}

// ----------------------------------------------------------------------------
// 9. CAMERA STREAM & LIVE WHITE-LIGHT CHECK LOOP
// ----------------------------------------------------------------------------
function setCheckState(rowEl, detailEl, ok, msg) {
  rowEl.classList.remove("pending", "pass", "fail");
  rowEl.classList.add(ok ? "pass" : "fail");
  detailEl.textContent = msg;
}

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert("Camera requires HTTPS or localhost. You can still use Upload Selfie or run via localhost.");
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
    el.flipCameraBtn.classList.remove("hidden");
    el.livePrompt.textContent = "Align your face in the oval under white light...";

    startLiveAnalysisLoop();
  } catch (err) {
    console.error("Camera error:", err);
    el.livePrompt.textContent = "Camera blocked — allow camera permission or upload a selfie.";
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

      // Downscale to 320px width for fast, battery-friendly live lighting checks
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
        setCheckState(el.chkFace, el.chkFaceDetail, false, "No face detected inside oval");
        el.ovalStroke.setAttribute("stroke", "#f43f5e");
        el.livePrompt.className = "live-prompt";
        el.livePrompt.textContent = "Position your face clearly inside the oval";
        updateCaptureButton(false);
        return;
      }

      const evalRes = evaluateFrameAndLighting(
        liveProbeCanvas,
        res.faceLandmarks[0],
        el.whitePaperToggle.checked
      );
      state.lastGatePass = evalRes.allPass;
      state.lastLighting = evalRes;

      setCheckState(el.chkFace, el.chkFaceDetail, evalRes.faceOk, evalRes.faceMsg);
      setCheckState(
        el.chkWhiteLight,
        el.chkWhiteLightDetail,
        evalRes.whiteLightOk,
        evalRes.whiteLightMsg
      );
      setCheckState(el.chkEven, el.chkEvenDetail, evalRes.evenOk, evalRes.evenMsg);
      setCheckState(el.chkExposure, el.chkExposureDetail, evalRes.exposureOk, evalRes.exposureMsg);

      if (evalRes.allPass) {
        el.ovalStroke.setAttribute("stroke", "#10b981");
        el.livePrompt.className = "live-prompt ready";
        el.livePrompt.textContent = `✓ White Light Verified (${evalRes.illuminant.cct}K) — Click Capture!`;
      } else {
        el.ovalStroke.setAttribute("stroke", "#f59e0b");
        el.livePrompt.className = "live-prompt warn";
        const firstIssue = !evalRes.faceOk
          ? evalRes.faceMsg
          : !evalRes.whiteLightOk
          ? evalRes.whiteLightMsg
          : !evalRes.evenOk
          ? evalRes.evenMsg
          : evalRes.exposureMsg;
        el.livePrompt.textContent = firstIssue;
      }

      updateCaptureButton(evalRes.allPass);
    } finally {
      state.liveBusy = false;
    }
  }, 220);
}

function updateCaptureButton(allPass) {
  const override = el.demoOverrideToggle.checked;
  if (allPass) {
    el.captureBtn.disabled = false;
    el.captureBtn.className = "btn btn-capture ready";
    el.captureBtnText.textContent = "Capture Selfie & Scan Skin Tone";
  } else if (override && state.stream) {
    el.captureBtn.disabled = false;
    el.captureBtn.className = "btn btn-capture override";
    el.captureBtnText.textContent = "Capture Anyway (Demo Override)";
  } else {
    el.captureBtn.disabled = true;
    el.captureBtn.className = "btn btn-capture";
    el.captureBtnText.textContent = "Waiting for White Light...";
  }
}

// ----------------------------------------------------------------------------
// 10. CAPTURE / UPLOAD & HIGH-RES SKIN SCAN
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
  showLoader("Scanning 478 landmarks & computing CIE L*a*b* skin tone...");

  // Small yield so loader paints smoothly
  await new Promise((r) => setTimeout(r, 40));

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

  showLoader("Checking lighting & scanning uploaded selfie...");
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
    alert("Could not read image file.");
  };
  img.src = url;
}

async function finalizeSelfieScan(fromUpload) {
  try {
    const res = state.faceLandmarker.detect(state.baseCanvas);
    if (!res.faceLandmarks || !res.faceLandmarks.length) {
      hideLoader();
      alert("No clear face was detected. Please face the camera directly in good light.");
      return;
    }

    const landmarks = res.faceLandmarks[0];
    const evalRes = evaluateFrameAndLighting(
      state.baseCanvas,
      landmarks,
      el.whitePaperToggle.checked
    );

    if (fromUpload && !evalRes.whiteLightOk && !el.demoOverrideToggle.checked) {
      const proceed = confirm(
        `Lighting warning: ${evalRes.whiteLightMsg}.\n\nFor the most accurate SUGAR foundation match, use a selfie clicked under neutral white light.\n\nClick OK to continue anyway, or Cancel to pick another photo.`
      );
      if (!proceed) {
        hideLoader();
        return;
      }
    }

    stopCamera();

    const tone = classifySkinTone(evalRes.skinLab);
    const hex = rgbToHex(evalRes.skinRgb.r, evalRes.skinRgb.g, evalRes.skinRgb.b);

    state.landmarks = landmarks;
    state.skinProfile = {
      ...tone,
      hex,
      rgb: evalRes.skinRgb,
      lab: evalRes.skinLab,
      cct: evalRes.illuminant.cct,
      whiteLightVerified: evalRes.whiteLightOk,
    };

    // Reset active layers cleanly for the new scan
    state.activeLayers = {};
    state.focusedLayer = null;
    state.splitEnabled = false;
    el.toggleSplitBtn.textContent = "Split Compare: OFF";

    // Update diagnosis header UI
    el.scannedSwatch.style.background = hex;
    el.skinDepthLabel.textContent = tone.depthLabel;
    el.skinUndertoneLabel.textContent = tone.undertoneLabel;
    const lightTag = evalRes.whiteLightOk
      ? `${evalRes.illuminant.cct}K Neutral White ✓`
      : `${evalRes.illuminant.cct}K (Non-white light — demo mode)`;
    el.skinMetricsText.textContent = `Tone ${hex.toUpperCase()} · ITA° ${tone.ita} · Light: ${lightTag}`;

    // Render original face first, switch to Studio view
    renderMakeupLook();
    renderActiveLayersUI();
    renderCategoryTabs();
    renderCatalogList();

    el.scannerView.classList.add("hidden");
    el.studioView.classList.remove("hidden");
    window.scrollTo({ top: 0, behavior: "smooth" });
  } finally {
    hideLoader();
  }
}

// ----------------------------------------------------------------------------
// 11. STUDIO UI — TABS, CATALOG, SWATCH SELECTION & LAYER CONTROLS
// ----------------------------------------------------------------------------
function renderCategoryTabs() {
  el.categoryTabs.innerHTML = "";
  for (const tab of CATEGORY_TABS) {
    const btn = document.createElement("button");
    btn.className = `cat-tab ${state.activeTab === tab.id ? "active" : ""}`;
    btn.textContent = tab.label;
    btn.onclick = () => {
      state.activeTab = tab.id;
      renderCategoryTabs();
      renderCatalogList();
    };
    el.categoryTabs.appendChild(btn);
  }
}

function matchesTab(category, tabId) {
  if (tabId === "for_you") return true;
  if (tabId === "concealer_compact")
    return category === "concealer" || category === "compact_powder";
  if (tabId === "lip_gloss_liner")
    return category === "lip_gloss" || category === "lip_liner";
  if (tabId === "bronzer_glow")
    return (
      category === "bronzer_contour" ||
      category === "highlighter" ||
      category === "face_palette"
    );
  return category === tabId;
}

function toggleShade(product, shade) {
  const cat = product.category;
  const current = state.activeLayers[cat];

  if (current && current.shade.variant_id === shade.variant_id) {
    // Clicking the already active shade removes it
    delete state.activeLayers[cat];
    if (state.focusedLayer === cat) {
      const remaining = Object.keys(state.activeLayers);
      state.focusedLayer = remaining.length ? remaining[remaining.length - 1] : null;
    }
  } else {
    state.activeLayers[cat] = {
      product,
      shade,
      intensity: current ? current.intensity : DEFAULT_INTENSITY[cat] ?? 0.65,
    };
    state.focusedLayer = cat;
  }

  renderMakeupLook();
  renderActiveLayersUI();
  renderCatalogList();
}

function renderActiveLayersUI() {
  const keys = Object.keys(state.activeLayers);
  el.activeCountLabel.textContent = `${keys.length} product${keys.length === 1 ? "" : "s"}`;
  el.activeLayersList.innerHTML = "";

  if (!keys.length) {
    el.activeLayersList.innerHTML =
      '<span class="empty-hint">Pick any shade on the right — or click "Apply Recommended Full Look" above.</span>';
    el.layerControls.classList.add("hidden");
    return;
  }

  for (const cat of keys) {
    const item = state.activeLayers[cat];
    const chip = document.createElement("div");
    chip.className = `layer-chip ${state.focusedLayer === cat ? "focused" : ""}`;
    chip.innerHTML = `
      <span class="chip-dot" style="background:${item.shade.hex}"></span>
      <span><strong>${LAYER_LABELS[cat] || cat}:</strong> ${escapeHtml(item.shade.shade_name)}</span>
      <button class="chip-remove" title="Remove layer">&times;</button>
    `;
    chip.addEventListener("click", (e) => {
      if (e.target.classList.contains("chip-remove")) {
        delete state.activeLayers[cat];
        const rem = Object.keys(state.activeLayers);
        state.focusedLayer = rem.length ? rem[rem.length - 1] : null;
        renderMakeupLook();
        renderActiveLayersUI();
        renderCatalogList();
      } else {
        state.focusedLayer = cat;
        renderActiveLayersUI();
      }
    });
    el.activeLayersList.appendChild(chip);
  }

  // Show fine-tuning controls for focused layer
  const focused = state.focusedLayer && state.activeLayers[state.focusedLayer];
  if (focused) {
    el.layerControls.classList.remove("hidden");
    const pct = Math.round(focused.intensity * 100);
    el.intensityLabel.textContent = `${LAYER_LABELS[state.focusedLayer]} Intensity`;
    el.intensityValue.textContent = `${pct}%`;
    el.intensitySlider.value = pct;

    el.eyelinerStyleRow.classList.toggle("hidden", state.focusedLayer !== "eyeliner");
    el.kajalStyleRow.classList.toggle("hidden", state.focusedLayer !== "kajal");
  } else {
    el.layerControls.classList.add("hidden");
  }
}

function thumbUrl(url, width = 140) {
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

function renderCatalogList() {
  const q = el.catalogSearch.value.trim().toLowerCase();
  const brand = el.brandFilter.value;
  const stockOnly = el.inStockOnly.checked;

  el.catalogList.innerHTML = "";

  // Filter & score products
  const scoredProducts = [];
  for (const product of state.catalog) {
    if (!matchesTab(product.category, state.activeTab)) continue;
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

    // Sort shades so best match for user's skin tone appears FIRST
    matchingShades.sort((a, b) => b.match.score - a.match.score);

    // In "For Your Skin" tab, curate top matches per product (max 4 best shades) so user isn't overwhelmed
    const displayShades =
      state.activeTab === "for_you" && !q
        ? matchingShades.filter((x) => x.match.score >= 82).slice(0, 4)
        : matchingShades;

    if (!displayShades.length) continue;

    scoredProducts.push({
      product,
      shades: displayShades,
      topScore: displayShades[0].match.score,
    });
  }

  // Prioritize key categories & highest skin match score
  const catPriority = {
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
    lip_liner: 13,
    eyebrow: 14,
  };

  scoredProducts.sort((a, b) => {
    if (state.activeTab === "for_you") {
      const pa = catPriority[a.product.category] || 99;
      const pb = catPriority[b.product.category] || 99;
      if (pa !== pb) return pa - pb;
    }
    return b.topScore - a.topScore;
  });

  if (!scoredProducts.length) {
    el.catalogList.innerHTML =
      '<div class="panel-card"><p class="muted-text">No SUGAR products match your current filter. Try clearing search or toggling off "In stock".</p></div>';
    return;
  }

  for (const entry of scoredProducts) {
    const { product, shades } = entry;
    const activeForCat = state.activeLayers[product.category];

    const card = document.createElement("article");
    card.className = "product-card";
    card.innerHTML = `
      <div class="product-top">
        <img class="product-img" src="${escapeHtml(thumbUrl(product.image_url, 140))}" alt="${escapeHtml(product.title)}" loading="lazy" />
        <div class="product-info">
          <div class="product-title">${escapeHtml(product.title)}</div>
          <div class="product-sub">${escapeHtml(product.brand_line)} · ${escapeHtml(LAYER_LABELS[product.category] || product.category)} · ${escapeHtml(product.finish)} finish</div>
        </div>
        <a class="buy-link" href="${escapeHtml(product.product_url)}" target="_blank" rel="noopener">Buy on SUGAR ↗</a>
      </div>
      <div class="shades-grid"></div>
    `;

    const grid = card.querySelector(".shades-grid");
    for (const { shade, match } of shades) {
      const isSelected =
        activeForCat && activeForCat.shade.variant_id === shade.variant_id;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `shade-btn ${isSelected ? "selected" : ""}`;
      const badgeHtml = match.badge
        ? `<span class="match-badge ${match.isTop ? "" : "good"}">${escapeHtml(match.badge)}</span>`
        : "";
      btn.innerHTML = `
        <span class="shade-swatch" style="background:${escapeHtml(shade.hex)}"></span>
        <span class="shade-text">
          <div class="shade-name" title="${escapeHtml(shade.shade_name)}">${escapeHtml(shade.shade_name)}</div>
          <div class="shade-meta">
            <span>₹${Math.round(shade.price_inr)}</span>
            ${badgeHtml}
          </div>
        </span>
      `;
      btn.addEventListener("click", () => toggleShade(product, shade));
      grid.appendChild(btn);
    }

    el.catalogList.appendChild(card);
  }
}

// ----------------------------------------------------------------------------
// 12. EVENT LISTENERS & INTERACTIVE CONTROLS
// ----------------------------------------------------------------------------
function setupEvents() {
  // Ring-light toggle
  el.ringLightToggle.addEventListener("change", () => {
    el.ringLightFrame.classList.toggle("ring-light-on", el.ringLightToggle.checked);
  });

  el.demoOverrideToggle.addEventListener("change", () => {
    updateCaptureButton(state.lastGatePass);
  });

  el.startCameraBtn.addEventListener("click", startCamera);
  el.captureBtn.addEventListener("click", captureFromCamera);

  el.flipCameraBtn.addEventListener("click", () => {
    state.facingMode = state.facingMode === "user" ? "environment" : "user";
    startCamera();
  });

  el.uploadInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) handlePhotoUpload(file);
    e.target.value = "";
  });

  // Retake selfie
  el.retakeBtn.addEventListener("click", () => {
    el.studioView.classList.add("hidden");
    el.scannerView.classList.remove("hidden");
    el.cameraPlaceholder.classList.remove("hidden");
    el.flipCameraBtn.classList.add("hidden");
    updateCaptureButton(false);
  });

  // 1-Click Apply Recommended Full Look
  el.applyRecommendedLookBtn.addEventListener("click", () => {
    const rec = getBestRecommendedLook();
    state.activeLayers = {};
    for (const [cat, pick] of Object.entries(rec)) {
      if (pick) {
        state.activeLayers[cat] = {
          product: pick.product,
          shade: pick.shade,
          intensity: DEFAULT_INTENSITY[cat] ?? 0.65,
        };
      }
    }
    state.focusedLayer = state.activeLayers.lipstick
      ? "lipstick"
      : Object.keys(state.activeLayers)[0] || null;
    renderMakeupLook();
    renderActiveLayersUI();
    renderCatalogList();
  });

  // Download PNG
  el.downloadLookBtn.addEventListener("click", () => {
    const link = document.createElement("a");
    link.download = `sugar-shade-studio-look.png`;
    link.href = state.renderedCanvas.toDataURL("image/png");
    link.click();
  });

  // Clear all makeup
  el.clearAllBtn.addEventListener("click", () => {
    state.activeLayers = {};
    state.focusedLayer = null;
    renderMakeupLook();
    renderActiveLayersUI();
    renderCatalogList();
  });

  // Toggle split compare
  el.toggleSplitBtn.addEventListener("click", () => {
    state.splitEnabled = !state.splitEnabled;
    el.toggleSplitBtn.textContent = `Split Compare: ${state.splitEnabled ? "ON" : "OFF"}`;
    drawVisibleTryonCanvas();
  });

  // Hold-for-original compare
  const startHold = () => {
    state.holdingOriginal = true;
    drawVisibleTryonCanvas();
  };
  const endHold = () => {
    state.holdingOriginal = false;
    drawVisibleTryonCanvas();
  };
  el.holdOriginalBtn.addEventListener("mousedown", startHold);
  el.holdOriginalBtn.addEventListener("touchstart", startHold, { passive: true });
  window.addEventListener("mouseup", endHold);
  window.addEventListener("touchend", endHold);

  // Draggable Before / After Split Handle (mouse + touch)
  let draggingSplit = false;
  const updateSplitFromClientX = (clientX) => {
    const rect = el.tryonStage.getBoundingClientRect();
    const ratio = (clientX - rect.left) / rect.width;
    state.splitRatio = Math.max(0.04, Math.min(0.96, ratio));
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

  // Intensity slider
  el.intensitySlider.addEventListener("input", () => {
    if (!state.focusedLayer || !state.activeLayers[state.focusedLayer]) return;
    const val = Number(el.intensitySlider.value) / 100;
    state.activeLayers[state.focusedLayer].intensity = val;
    el.intensityValue.textContent = `${Math.round(val * 100)}%`;
    renderMakeupLook();
  });

  // Eyeliner wing style buttons
  el.eyelinerStyleRow.querySelectorAll("[data-liner-style]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.eyelinerStyle = btn.dataset.linerStyle;
      el.eyelinerStyleRow
        .querySelectorAll("[data-liner-style]")
        .forEach((b) => b.classList.toggle("active", b === btn));
      renderMakeupLook();
    });
  });

  // Kajal style buttons
  el.kajalStyleRow.querySelectorAll("[data-kajal-style]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.kajalStyle = btn.dataset.kajalStyle;
      el.kajalStyleRow
        .querySelectorAll("[data-kajal-style]")
        .forEach((b) => b.classList.toggle("active", b === btn));
      renderMakeupLook();
    });
  });

  // Search & filters
  el.catalogSearch.addEventListener("input", renderCatalogList);
  el.brandFilter.addEventListener("change", renderCatalogList);
  el.inStockOnly.addEventListener("change", renderCatalogList);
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
