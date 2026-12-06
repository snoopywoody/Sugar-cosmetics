// ============================================================================
// SUGAR Shade Studio v7 — BiSeNet 19-Class Pixel Face Parsing + Optical Try-On
// 100% Client-Side: MediaPipe 478 Landmarks + BiSeNet ONNX + Frequency Separation
// ============================================================================

const MEDIAPIPE_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MEDIAPIPE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// BiSeNet ResNet-18 19-Class CelebAMask-HQ ONNX (yakhyo/face-parsing weights, CORS-enabled HF Hub)
const BISENET_MODEL_URL =
  "https://huggingface.co/PayamFard123/dermaintel-face-parsing/resolve/main/resnet18.onnx";
const ORT_WASM_PATHS =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const BISENET_CACHE_NAME = "sugar-bisenet-onnx-v1";
const BISENET_SIZE = 512;

// BiSeNet 19-Class Indices (zllrunning / yakhyo CelebAMask-HQ ordering)
const PARSE_CLS = {
  BG: 0,
  SKIN: 1,
  L_BROW: 2,
  R_BROW: 3,
  L_EYE: 4,
  R_EYE: 5,
  GLASSES: 6,
  L_EAR: 7,
  R_EAR: 8,
  EARRING: 9,
  NOSE: 10,
  MOUTH: 11,
  U_LIP: 12,
  L_LIP: 13,
  NECK: 14,
  NECKLACE: 15,
  CLOTH: 16,
  HAIR: 17,
  HAT: 18,
};

const EXCLUDED_CATEGORIES = new Set(["kajal", "eyeliner"]);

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

// Focused shade-matching categories (kajal & eyeliner removed)
const CATEGORY_TABS = [
  { id: "for_you", label: "For You" },
  { id: "foundation", label: "Foundation" },
  { id: "lipstick", label: "Lipstick" },
  { id: "blush", label: "Blush" },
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
  foundation: 0.54,
  concealer: 0.48,
  compact_powder: 0.40,
  bronzer_contour: 0.44,
  blush: 0.46,
  highlighter: 0.44,
  face_palette: 0.45,
  eyeshadow: 0.46,
  eyebrow: 0.42,
  lip_liner: 0.62,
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

  // BiSeNet ONNX Runtime Session + Pixel Masks
  bisenetSession: null,
  bisenetStatus: "loading", // "loading" | "ready" | "error"
  bisenetProgress: 0,
  parseMasks: null, // { w, h, skin, lips, uLip, lLip, mouth, glasses, hair, brow, hasGlasses }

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
  baseOrigData: null,
  baseLowData: null,
  highFreqDetail: null,
  skinMedLum: 145,
  landmarks: null,
  skinProfile: null,

  // Individual applied products: { [category]: { product, shade, intensity } }
  activeLayers: {},
  focusedLayer: null,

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
  diagParser: document.getElementById("diagParser"),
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
  parserBadge: document.getElementById("parserBadge"),

  activeOverlay: document.getElementById("activeOverlay"),
  activeLayersList: document.getElementById("activeLayersList"),
  clearAllBtn: document.getElementById("clearAllBtn"),
  layerControls: document.getElementById("layerControls"),
  intensityLabel: document.getElementById("intensityLabel"),
  intensitySlider: document.getElementById("intensitySlider"),
  intensityValue: document.getElementById("intensityValue"),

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
  modalParser: document.getElementById("modalParser"),
};

// ----------------------------------------------------------------------------
// 4. COLOR SCIENCE & MATH HELPERS
// ----------------------------------------------------------------------------
function clamp255(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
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
// 5. BISENET 19-CLASS PIXEL FACE PARSING (ONNX RUNTIME WEB)
// ----------------------------------------------------------------------------
async function fetchBiSeNetWithCache() {
  // Check browser Cache API first so repeat loads are instant
  if ("caches" in window) {
    try {
      const cache = await caches.open(BISENET_CACHE_NAME);
      const cached = await cache.match(BISENET_MODEL_URL);
      if (cached) {
        state.bisenetProgress = 100;
        return await cached.arrayBuffer();
      }
    } catch {}
  }

  const resp = await fetch(BISENET_MODEL_URL, { mode: "cors" });
  if (!resp.ok) throw new Error(`BiSeNet download HTTP ${resp.status}`);

  const total = Number(resp.headers.get("content-length") || 53205364);
  let buffer;

  if (resp.body && resp.body.getReader) {
    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      state.bisenetProgress = Math.min(99, Math.round((received / total) * 100));
      updateParserStatusUI();
    }
    const merged = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.byteLength;
    }
    buffer = merged.buffer;
  } else {
    buffer = await resp.arrayBuffer();
    state.bisenetProgress = 100;
  }

  // Save in Cache API for instant startup next visit
  if ("caches" in window) {
    try {
      const cache = await caches.open(BISENET_CACHE_NAME);
      await cache.put(
        BISENET_MODEL_URL,
        new Response(buffer.slice(0), {
          headers: { "Content-Type": "application/octet-stream" },
        })
      );
    } catch {}
  }

  return buffer;
}

function updateParserStatusUI() {
  if (state.bisenetStatus === "ready") {
    el.diagParser.textContent = "BiSeNet 19-Class Ready ✓";
  } else if (state.bisenetStatus === "loading") {
    el.diagParser.textContent =
      state.bisenetProgress > 0
        ? `Downloading (${state.bisenetProgress}%)...`
        : "Initializing...";
  } else {
    el.diagParser.textContent = "Landmark fallback";
  }

  if (state.parseMasks) {
    const gTxt = state.parseMasks.hasGlasses ? " · Glasses Masked ✓" : "";
    el.modalParser.textContent = `BiSeNet 19-Class AI ✓${gTxt}`;
  } else if (state.bisenetStatus === "loading") {
    el.modalParser.textContent = `Loading BiSeNet (${state.bisenetProgress}%)...`;
  } else {
    el.modalParser.textContent = "478-Point Landmarks (Fallback)";
  }

  // Update non-blocking badge in Studio if user is already viewing a selfie while BiSeNet loads
  if (!el.studioView.classList.contains("hidden") && !state.parseMasks) {
    if (state.bisenetStatus === "loading") {
      el.parserBadge.textContent =
        state.bisenetProgress > 0
          ? `HD Face Parser ${state.bisenetProgress}%`
          : "Loading HD Parser...";
      el.parserBadge.classList.remove("hidden", "done");
    } else if (state.bisenetStatus === "error") {
      el.parserBadge.classList.add("hidden");
    }
  }
}

async function initBiSeNetParser() {
  try {
    if (!window.ort) throw new Error("onnxruntime-web not loaded");
    window.ort.env.wasm.wasmPaths = ORT_WASM_PATHS;
    // Force single-threaded SIMD WASM so it runs cleanly on GitHub Pages without COOP/COEP
    window.ort.env.wasm.numThreads = 1;
    window.ort.env.wasm.simd = true;

    state.bisenetStatus = "loading";
    updateParserStatusUI();

    const modelBuf = await fetchBiSeNetWithCache();
    state.bisenetSession = await window.ort.InferenceSession.create(modelBuf, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    state.bisenetStatus = "ready";
    state.bisenetProgress = 100;
    updateParserStatusUI();
    refreshReadyPill();

    // If user already captured a selfie while BiSeNet was downloading, upgrade masks live!
    if (state.landmarks && state.baseCanvas.width && !state.parseMasks) {
      el.parserBadge.textContent = "Applying HD Pixel Masks...";
      el.parserBadge.classList.remove("hidden", "done");
      await new Promise((r) => setTimeout(r, 30));
      await runBiSeNetOnBaseCanvas();
      renderMakeupLook();
    }
  } catch (err) {
    console.warn("BiSeNet Face Parsing unavailable, using MediaPipe fallback:", err);
    state.bisenetStatus = "error";
    updateParserStatusUI();
    refreshReadyPill();
  }
}

// Upscale a 512x512 grayscale probability channel cleanly to portrait W x H with optional feather blur
function upscaleProbChannel(alphaArr512, srcW, srcH, dstW, dstH, blurPx = 0) {
  const small = document.createElement("canvas");
  small.width = srcW;
  small.height = srcH;
  const sctx = small.getContext("2d");
  const img = sctx.createImageData(srcW, srcH);
  const d = img.data;
  for (let p = 0, i = 0; p < srcW * srcH; p++, i += 4) {
    d[i] = 255;
    d[i + 1] = 255;
    d[i + 2] = 255;
    d[i + 3] = alphaArr512[p];
  }
  sctx.putImageData(img, 0, 0);

  const big = document.createElement("canvas");
  big.width = dstW;
  big.height = dstH;
  const bctx = big.getContext("2d", { willReadFrequently: true });
  bctx.imageSmoothingEnabled = true;
  bctx.imageSmoothingQuality = "high";
  if (blurPx > 0.2) bctx.filter = `blur(${blurPx.toFixed(1)}px)`;
  bctx.drawImage(small, 0, 0, dstW, dstH);
  bctx.filter = "none";

  const outData = bctx.getImageData(0, 0, dstW, dstH).data;
  const outAlpha = new Uint8ClampedArray(dstW * dstH);
  for (let p = 0, i = 3; p < dstW * dstH; p++, i += 4) {
    outAlpha[p] = outData[i];
  }
  return outAlpha;
}

// Run BiSeNet 512x512 inference on state.baseCanvas and cache soft pixel masks
async function runBiSeNetOnBaseCanvas() {
  if (!state.bisenetSession || !state.baseCanvas.width) return false;

  try {
    const dstW = state.baseCanvas.width;
    const dstH = state.baseCanvas.height;

    // 1. Resize base portrait to 512x512 RGB
    const inpCanvas = document.createElement("canvas");
    inpCanvas.width = BISENET_SIZE;
    inpCanvas.height = BISENET_SIZE;
    const ictx = inpCanvas.getContext("2d", { willReadFrequently: true });
    ictx.imageSmoothingEnabled = true;
    ictx.imageSmoothingQuality = "high";
    ictx.drawImage(state.baseCanvas, 0, 0, BISENET_SIZE, BISENET_SIZE);
    const rgba = ictx.getImageData(0, 0, BISENET_SIZE, BISENET_SIZE).data;

    // 2. Build NCHW Float32 tensor normalized with ImageNet mean/std
    const plane = BISENET_SIZE * BISENET_SIZE;
    const inputArr = new Float32Array(3 * plane);
    const inv255 = 1 / 255;
    for (let p = 0, i = 0; p < plane; p++, i += 4) {
      inputArr[p] = (rgba[i] * inv255 - 0.485) / 0.229;
      inputArr[plane + p] = (rgba[i + 1] * inv255 - 0.456) / 0.224;
      inputArr[2 * plane + p] = (rgba[i + 2] * inv255 - 0.406) / 0.225;
    }

    const inputTensor = new window.ort.Tensor("float32", inputArr, [
      1,
      3,
      BISENET_SIZE,
      BISENET_SIZE,
    ]);
    const inputName = state.bisenetSession.inputNames[0];
    const results = await state.bisenetSession.run({ [inputName]: inputTensor });
    const outTensor = results[state.bisenetSession.outputNames[0]];
    const logits = outTensor.data;
    const [, numCls, outH, outW] = outTensor.dims;
    const outPlane = outH * outW;

    // 3. Numerically stable 19-class softmax into soft probability channels
    const skin512 = new Uint8ClampedArray(outPlane);
    const lips512 = new Uint8ClampedArray(outPlane);
    const uLip512 = new Uint8ClampedArray(outPlane);
    const lLip512 = new Uint8ClampedArray(outPlane);
    const mouth512 = new Uint8ClampedArray(outPlane);
    const glasses512 = new Uint8ClampedArray(outPlane);
    const hair512 = new Uint8ClampedArray(outPlane);
    const brow512 = new Uint8ClampedArray(outPlane);
    const eye512 = new Uint8ClampedArray(outPlane);

    const exps = new Float32Array(numCls);
    let glassesPixels = 0;

    for (let p = 0; p < outPlane; p++) {
      let maxL = -1e9;
      for (let c = 0; c < numCls; c++) {
        const v = logits[c * outPlane + p];
        if (v > maxL) maxL = v;
      }
      let sumE = 0;
      for (let c = 0; c < numCls; c++) {
        const e = Math.exp(logits[c * outPlane + p] - maxL);
        exps[c] = e;
        sumE += e;
      }
      const invSum = 255 / (sumE || 1);

      const pSkin = (exps[PARSE_CLS.SKIN] + exps[PARSE_CLS.NOSE]) * invSum;
      const pULip = exps[PARSE_CLS.U_LIP] * invSum;
      const pLLip = exps[PARSE_CLS.L_LIP] * invSum;
      const pMouth = exps[PARSE_CLS.MOUTH] * invSum;
      const pGlass = exps[PARSE_CLS.GLASSES] * invSum;
      const pHair = (exps[PARSE_CLS.HAIR] + exps[PARSE_CLS.HAT]) * invSum;
      const pBrow = (exps[PARSE_CLS.L_BROW] + exps[PARSE_CLS.R_BROW]) * invSum;
      const pEye = (exps[PARSE_CLS.L_EYE] + exps[PARSE_CLS.R_EYE]) * invSum;

      if (pGlass > 110) glassesPixels++;

      skin512[p] = clamp255(pSkin);
      uLip512[p] = clamp255(pULip);
      lLip512[p] = clamp255(pLLip);
      lips512[p] = clamp255(pULip + pLLip);
      mouth512[p] = clamp255(pMouth);
      // Slight boost on glasses probability so thin metallic frames get clean protection
      glasses512[p] = clamp255(pGlass * 1.35);
      hair512[p] = clamp255(pHair);
      brow512[p] = clamp255(pBrow);
      eye512[p] = clamp255(pEye);
    }

    const hasGlasses = glassesPixels / outPlane > 0.0025;

    // 4. Bilinearly upscale soft probability masks to exact portrait dimensions
    const scaleFactor = Math.max(1, dstW / 512);
    state.parseMasks = {
      w: dstW,
      h: dstH,
      hasGlasses,
      skin: upscaleProbChannel(skin512, outW, outH, dstW, dstH, 2.2 * scaleFactor),
      lips: upscaleProbChannel(lips512, outW, outH, dstW, dstH, 1.0 * scaleFactor),
      uLip: upscaleProbChannel(uLip512, outW, outH, dstW, dstH, 0.8 * scaleFactor),
      lLip: upscaleProbChannel(lLip512, outW, outH, dstW, dstH, 0.8 * scaleFactor),
      mouth: upscaleProbChannel(mouth512, outW, outH, dstW, dstH, 0.8 * scaleFactor),
      glasses: upscaleProbChannel(glasses512, outW, outH, dstW, dstH, 2.0 * scaleFactor),
      hair: upscaleProbChannel(hair512, outW, outH, dstW, dstH, 1.6 * scaleFactor),
      brow: upscaleProbChannel(brow512, outW, outH, dstW, dstH, 1.2 * scaleFactor),
      eyes: upscaleProbChannel(eye512, outW, outH, dstW, dstH, 1.5 * scaleFactor),
    };

    updateParserStatusUI();

    // Flash subtle confirmation toast in Studio then auto-hide
    el.parserBadge.textContent = hasGlasses
      ? "BiSeNet HD · Glasses Protected ✓"
      : "BiSeNet HD Masks Active ✓";
    el.parserBadge.classList.remove("hidden");
    el.parserBadge.classList.add("done");
    setTimeout(() => el.parserBadge.classList.add("hidden"), 2600);

    return true;
  } catch (err) {
    console.warn("BiSeNet inference failed, falling back to landmark masks:", err);
    state.parseMasks = null;
    el.parserBadge.classList.add("hidden");
    return false;
  }
}

// ----------------------------------------------------------------------------
// 6. PIXEL SAMPLING & WHITE-LIGHT QUALITY GATE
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
// 7. INDIVIDUAL SHADE MATCH SCORING (UNCLAMPED SORT SCORE)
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
  if (shade.available) score += 3;
  score = Math.max(55, Math.min(96, Math.round(score)));
  return { score, sortScore: score, badge: score >= 88 ? "Top pick" : "", isTop: score >= 88 };
}

// ----------------------------------------------------------------------------
// 8. BISENET-POWERED FREQUENCY-SEPARATED OPTICAL MAKEUP ENGINE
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

function buildFrequencyCache(landmarks) {
  const w = state.baseCanvas.width;
  const h = state.baseCanvas.height;
  const metrics = getFaceMetrics(landmarks, w, h);

  const bctx = state.baseCanvas.getContext("2d", { willReadFrequently: true });
  const origImg = bctx.getImageData(0, 0, w, h);
  state.baseOrigData = origImg.data;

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

// Compute occlusion factor from BiSeNet (0 on glasses/hair/eyes/mouth, 1 on clean skin)
function getBiSeNetOcclusionGuard(p, excludeLips = true) {
  const pm = state.parseMasks;
  if (!pm) return 1;
  const g = pm.glasses[p] / 255;
  const hr = pm.hair[p] / 255;
  const ey = pm.eyes[p] / 255;
  const m = pm.mouth[p] / 255;
  const lp = excludeLips ? pm.lips[p] / 255 : 0;
  return clamp(1 - Math.max(g * 1.15, hr * 1.1, ey * 1.1, m, lp), 0, 1);
}

function clipMaskToFaceOval(maskCtx, landmarks, w, h) {
  maskCtx.save();
  maskCtx.globalCompositeOperation = "destination-in";
  const oval = scalePoly(LM.FACE_OVAL.map((i) => pt(landmarks, i, w, h)), 0.96);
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

// A. FOUNDATION / COMPACT — BiSeNet Skin Mask (Automatically Excludes Glasses, Hair, Brows, Eyes, Lips!)
function applyFoundationPixels(outData, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const pm = state.parseMasks;
  const ovalPts = scalePoly(LM.FACE_OVAL.map((i) => pt(landmarks, i, w, h)), 0.99);
  const blurPx = clamp(metrics.faceWidth * 0.045, 6, 24);
  const bbox = getPointsBBox(ovalPts, w, h, Math.ceil(blurPx * 2));

  // Build soft face-boundary mask (prevents spilling onto neck/background)
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });
  maskCtx.clearRect(bbox.x0, bbox.y0, bbox.bw, bbox.bh);
  maskCtx.save();
  maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;
  maskCtx.fillStyle = "#ffffff";
  maskCtx.beginPath();
  tracePoly(maskCtx, ovalPts, true);
  maskCtx.fill();

  // If BiSeNet isn't ready yet, punch out landmarks as fallback
  if (!pm) {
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
  }
  maskCtx.restore();

  const ovalMaskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  const low = state.baseLowData;
  const detail = state.highFreqDetail;
  const skinMed = state.skinMedLum;

  const pigLum = Math.max(40, 0.2126 * pig.r + 0.7152 * pig.g + 0.0722 * pig.b);
  const isCompact = product.category === "compact_powder";
  const coverage = intensity * (isCompact ? 0.36 : 0.54);
  const texKeep = isCompact ? 0.91 : 0.89;

  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const ovalA = ovalMaskData[(ly * bbox.bw + lx) * 4 + 3] / 255;
      if (ovalA < 0.008) continue;

      const gx = bbox.x0 + lx;
      const p = gy * w + gx;

      // Pixel-exact BiSeNet skin mask excluding glasses frames, hair, eyes, brows, lips!
      let mAlpha = ovalA;
      if (pm) {
        const pSkin = pm.skin[p] / 255;
        const pGlass = pm.glasses[p] / 255;
        const pHair = pm.hair[p] / 255;
        const pBrow = pm.brow[p] / 255;
        const pLip = pm.lips[p] / 255;
        const pEye = pm.eyes[p] / 255;
        const cleanSkin = pSkin * clamp(1 - Math.max(pGlass * 1.25, pHair * 1.15, pBrow, pLip, pEye), 0, 1);
        mAlpha = ovalA * smoothstep(0.12, 0.72, cleanSkin);
      }
      if (mAlpha < 0.008) continue;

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

      // Extra beard stubble & dark-rim protection
      const darkGuard = clamp((origLum - skinMed * 0.45) / (skinMed * 0.28), 0, 1);
      const detMag = Math.abs(detail[d]) + Math.abs(detail[d + 1]) + Math.abs(detail[d + 2]);
      const hairGuard = detMag > 82 ? clamp(1 - (detMag - 82) / 68, 0.14, 1) : 1;

      const a = mAlpha * coverage * darkGuard * hairGuard;
      if (a < 0.004) continue;

      const localShading = clamp(lowLum / skinMed, 0.38, 1.32);
      const depthScale = (pigLum / skinMed) * 0.42 + 0.58;
      const shadeScale = (localShading * depthScale * skinMed) / pigLum;

      const tr = pig.r * shadeScale;
      const tg = pig.g * shadeScale;
      const tb = pig.b * shadeScale;

      outData[i] = clamp255(lr * (1 - a) + tr * a + detail[d] * (1 - a * (1 - texKeep)));
      outData[i + 1] = clamp255(lg * (1 - a) + tg * a + detail[d + 1] * (1 - a * (1 - texKeep)));
      outData[i + 2] = clamp255(lb * (1 - a) + tb * a + detail[d + 2] * (1 - a * (1 - texKeep)));
    }
  }

  if (product.finish === "dewy") {
    applyHighlighterPixels(outData, landmarks, w, h, metrics, "#fff6eb", 0.13 * intensity);
  }
}

// B. CONCEALER — Texture-Preserving Under-Eye Brightening (Glasses-Protected)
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
      const occ = getBiSeNetOcclusionGuard(p, true);
      if (occ < 0.02) continue;

      const i = p * 4;
      const d = p * 3;
      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const curLum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
      const darkGuard = clamp((curLum - skinMed * 0.38) / (skinMed * 0.25), 0, 1);

      const a = mAlpha * occ * intensity * 0.44 * darkGuard;
      if (a < 0.004) continue;

      const targetLum = curLum * 0.72 + Math.min(235, skinMed * 1.06) * 0.28;
      const scale = targetLum / pigLum;

      outData[i] = clamp255(cr * (1 - a) + (pig.r * scale + detail[d] * 0.85) * a);
      outData[i + 1] = clamp255(cg * (1 - a) + (pig.g * scale + detail[d + 1] * 0.85) * a);
      outData[i + 2] = clamp255(cb * (1 - a) + (pig.b * scale + detail[d + 2] * 0.85) * a);
    }
  }
}

// C. BLUSH & BRONZER — Translucent Powder Absorption + BiSeNet Skin/Glasses Guard
function applyCheekPowderPixels(outData, landmarks, w, h, metrics, layer, mode) {
  const { shade, product, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const pm = state.parseMasks;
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

      // Restrict strictly to BiSeNet skin pixels (never paints over glasses rims, hair, or ears!)
      let skinGate = 1;
      if (pm) {
        skinGate = smoothstep(0.1, 0.65, pm.skin[p] / 255) * getBiSeNetOcclusionGuard(p, true);
      }
      if (skinGate < 0.02) continue;

      const i = p * 4;
      const d = p * 3;
      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const curLum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;

      const darkGuard = clamp((curLum - skinMed * 0.45) / (skinMed * 0.26), 0, 1);
      const a = mAlpha * skinGate * strength * darkGuard;
      if (a < 0.004) continue;

      const baseR = cr - detail[d];
      const baseG = cg - detail[d + 1];
      const baseB = cb - detail[d + 2];
      const illum = clamp((0.2126 * low[i] + 0.7152 * low[i + 1] + 0.0722 * low[i + 2]) / skinMed, 0.4, 1.3);

      const pr = ((baseR * pig.r) / 255) * multMix + pig.r * illum * (1 - multMix);
      const pg = ((baseG * pig.g) / 255) * multMix + pig.g * illum * (1 - multMix);
      const pb = ((baseB * pig.b) / 255) * multMix + pig.b * illum * (1 - multMix);

      outData[i] = clamp255(baseR * (1 - a) + pr * a + detail[d] * 0.98);
      outData[i + 1] = clamp255(baseG * (1 - a) + pg * a + detail[d + 1] * 0.98);
      outData[i + 2] = clamp255(baseB * (1 - a) + pb * a + detail[d + 2] * 0.98);
    }
  }

  if (mode === "blush" && (product.finish === "dewy" || product.finish === "shimmer")) {
    applyHighlighterPixels(outData, landmarks, w, h, metrics, "#ffe7ec", 0.14 * intensity);
  }
}

// D. HIGHLIGHTER — Specular-Gated Skin Glow (Glasses & Hair Protected)
function applyHighlighterPixels(outData, landmarks, w, h, metrics, hex, strength) {
  const pig = hexToRgb(hex);
  const pm = state.parseMasks;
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
      const p = gy * w + gx;
      const skinGate = pm
        ? smoothstep(0.1, 0.65, pm.skin[p] / 255) * getBiSeNetOcclusionGuard(p, true)
        : 1;
      if (skinGate < 0.02) continue;

      const i = p * 4;
      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const curLum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;

      const lightCatch = clamp((curLum - skinMed * 0.65) / (skinMed * 0.45), 0.18, 1.2);
      const a = clamp(mAlpha * skinGate * strength * lightCatch, 0, 0.55);

      outData[i] = clamp255(cr + (255 - cr) * (pig.r / 255) * a);
      outData[i + 1] = clamp255(cg + (255 - cg) * (pig.g / 255) * a);
      outData[i + 2] = clamp255(cb + (255 - cb) * (pig.b / 255) * a);
    }
  }
}

// E. EYEBROWS — BiSeNet Pixel Brow Mask + Luminance Hair Gating (Glasses Protected)
function applyEyebrowPixels(outData, landmarks, w, h, metrics, layer) {
  const { shade, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const pm = state.parseMasks;
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });
  const blurPx = clamp(metrics.eyeWidth * 0.06, 1.5, 5);
  const lPts = LM.LEFT_BROW.map((i) => pt(landmarks, i, w, h));
  const rPts = LM.RIGHT_BROW.map((i) => pt(landmarks, i, w, h));
  const bbox = getPointsBBox([...lPts, ...rPts], w, h, Math.ceil(metrics.eyeWidth * 0.28));

  let lmMaskData = null;
  if (!pm) {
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
    lmMaskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  }

  const skinMed = state.skinMedLum;

  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const gx = bbox.x0 + lx;
      const p = gy * w + gx;

      let mAlpha = 0;
      if (pm) {
        const gGuard = clamp(1 - (pm.glasses[p] / 255) * 1.3, 0, 1);
        mAlpha = smoothstep(0.15, 0.75, pm.brow[p] / 255) * gGuard;
      } else {
        mAlpha = lmMaskData[(ly * bbox.bw + lx) * 4 + 3] / 255;
      }
      if (mAlpha < 0.01) continue;

      const i = p * 4;
      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const lum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;

      const hairWeight = clamp(1.12 - (lum / Math.max(40, skinMed)) * 0.72, 0.22, 1.0);
      const a = mAlpha * intensity * 0.60 * hairWeight;

      const mr = (cr * pig.r) / 255;
      const mg = (cg * pig.g) / 255;
      const mb = (cb * pig.b) / 255;

      outData[i] = clamp255(cr * (1 - a) + (mr * 0.78 + pig.r * 0.22) * a);
      outData[i + 1] = clamp255(cg * (1 - a) + (mg * 0.78 + pig.g * 0.22) * a);
      outData[i + 2] = clamp255(cb * (1 - a) + (mb * 0.78 + pig.b * 0.22) * a);
    }
  }
}

// F. EYESHADOW — Vertical Lid Gradient (Glasses & Eye-Opening Protected)
function applyEyeshadowPixels(outData, landmarks, w, h, metrics, layer) {
  const { shade, product, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const pm = state.parseMasks;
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

  const paintLidGrad = (lidPts, lashPt, browPt) => {
    const grad = maskCtx.createLinearGradient(lashPt.x, lashPt.y, browPt.x, browPt.y);
    grad.addColorStop(0, "rgba(255,255,255,0.95)");
    grad.addColorStop(0.55, "rgba(255,255,255,0.50)");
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
      const occ = pm
        ? getBiSeNetOcclusionGuard(p, true) * clamp(1 - pm.brow[p] / 255, 0, 1)
        : 1;
      if (occ < 0.02) continue;

      const i = p * 4;
      const d = p * 3;
      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];
      const baseR = cr - detail[d];
      const baseG = cg - detail[d + 1];
      const baseB = cb - detail[d + 2];

      const illum = clamp((0.2126 * low[i] + 0.7152 * low[i + 1] + 0.0722 * low[i + 2]) / skinMed, 0.35, 1.3);
      const a = mAlpha * occ * intensity * 0.60;

      const pr = ((baseR * pig.r) / 255) * 0.58 + pig.r * illum * 0.42;
      const pg = ((baseG * pig.g) / 255) * 0.58 + pig.g * illum * 0.42;
      const pb = ((baseB * pig.b) / 255) * 0.58 + pig.b * illum * 0.42;

      let outR = baseR * (1 - a) + pr * a + detail[d] * 0.94;
      let outG = baseG * (1 - a) + pg * a + detail[d + 1] * 0.94;
      let outB = baseB * (1 - a) + pb * a + detail[d + 2] * 0.94;

      if (isShimmer && illum > 0.85) {
        const spec = (illum - 0.85) * mAlpha * occ * intensity * 42;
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

// G. LIPSTICK, LIP GLOSS & LIP LINER — BiSeNet Pixel Lip Mask + Kubelka-Munk 3D Shader!
function applyLipPixels(outData, landmarks, w, h, metrics, layer, mode) {
  const { shade, product, intensity } = layer;
  const pig = hexToRgb(shade.hex);
  const pm = state.parseMasks;
  const maskCtx = state.maskCanvas.getContext("2d", { willReadFrequently: true });

  const outerPts = LM.LIPS_OUTER.map((i) => pt(landmarks, i, w, h));
  const innerPts = LM.LIPS_INNER.map((i) => pt(landmarks, i, w, h));
  const lipH = dist(pt(landmarks, 0, w, h), pt(landmarks, 17, w, h));
  const lipW = dist(pt(landmarks, 61, w, h), pt(landmarks, 291, w, h));
  const blurPx = clamp(lipH * (mode === "liner" ? 0.042 : 0.055), 1.2, 5.0);
  const bbox = getPointsBBox(outerPts, w, h, Math.ceil(lipH * 0.35 + 8));

  // Build Landmark region mask:
  // - For liner: crisp feathered outer contour
  // - With BiSeNet active: generous 1.24x safety ROI so BiSeNet's exact pixel lip edge drives the shape without stray artifacts
  // - Without BiSeNet (fallback): exact MediaPipe outer minus inner polygon
  maskCtx.clearRect(bbox.x0, bbox.y0, bbox.bw, bbox.bh);
  maskCtx.save();
  if (mode === "liner") {
    maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;
    maskCtx.strokeStyle = "#ffffff";
    maskCtx.lineWidth = Math.max(1.4, lipW * 0.03);
    maskCtx.lineJoin = "round";
    maskCtx.beginPath();
    tracePoly(maskCtx, outerPts, true);
    maskCtx.stroke();
  } else if (pm) {
    maskCtx.filter = `blur(${Math.max(2, lipH * 0.08).toFixed(1)}px)`;
    maskCtx.fillStyle = "#ffffff";
    maskCtx.beginPath();
    tracePoly(maskCtx, scalePoly(outerPts, 1.24), true);
    maskCtx.fill();
  } else {
    maskCtx.filter = `blur(${blurPx.toFixed(1)}px)`;
    maskCtx.fillStyle = "#ffffff";
    maskCtx.beginPath();
    tracePoly(maskCtx, outerPts, true);
    tracePoly(maskCtx, innerPts, true);
    maskCtx.fill("evenodd");
  }
  maskCtx.restore();

  const lmMaskData = maskCtx.getImageData(bbox.x0, bbox.y0, bbox.bw, bbox.bh).data;
  const orig = state.baseOrigData;
  const low = state.baseLowData;
  const detail = state.highFreqDetail;
  const skinMed = state.skinMedLum;

  // Helper returning exact per-pixel lip alpha (BiSeNet soft prob × ROI guard minus teeth & hair)
  const getLipAlpha = (lx, ly, p) => {
    const lmA = lmMaskData[(ly * bbox.bw + lx) * 4 + 3] / 255;
    if (lmA < 0.01) return 0;
    if (!pm) return lmA;

    const pMouth = pm.mouth[p] / 255;
    const pHair = pm.hair[p] / 255;
    const pLip = pm.lips[p] / 255;

    if (mode === "liner") {
      // Keep lip liner hugging the BiSeNet lip perimeter cleanly (never on teeth or mustache)
      return lmA * clamp(1 - Math.max(pMouth * 1.4, pHair * 1.2), 0, 1);
    }

    // Soft smoothstep vermilion edge — completely eliminates the hard "drawn-on" Snapchat outline!
    const cleanLip = smoothstep(0.18, 0.84, pLip) * clamp(1 - Math.max(pMouth * 1.35, pHair * 1.25), 0, 1);
    return cleanLip * lmA;
  };

  // Step 1: Compute true median luminance of the user's real lip surface
  const lipLums = [];
  for (let ly = 0; ly < bbox.bh; ly += 2) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx += 2) {
      const p = gy * w + (bbox.x0 + lx);
      if (getLipAlpha(lx, ly, p) > 0.55) {
        const i = p * 4;
        lipLums.push(0.2126 * low[i] + 0.7152 * low[i + 1] + 0.0722 * low[i + 2]);
      }
    }
  }
  lipLums.sort((a, b) => a - b);
  const lipMedLum = lipLums.length ? Math.max(38, lipLums[Math.floor(lipLums.length * 0.52)]) : 110;

  const finish = mode === "gloss" ? "gloss" : mode === "liner" ? "matte" : product.finish;
  const coverage =
    finish === "gloss" ? 0.50 : finish === "satin" ? 0.70 : mode === "liner" ? 0.62 : 0.78;
  // Subtractive absorption blend ratio (gives real-skin pigment depth rather than flat RGB paint)
  const stainMix = finish === "gloss" ? 0.44 : finish === "satin" ? 0.32 : 0.24;
  const specMul = finish === "gloss" ? 56 : finish === "satin" ? 24 : 6;

  // Lower-lip natural cushion for subtle organic gloss light catch
  const lowerCushion = {
    x: (pt(landmarks, 17, w, h).x + pt(landmarks, 14, w, h).x) / 2,
    y: (pt(landmarks, 17, w, h).y + pt(landmarks, 14, w, h).y) / 2,
  };
  const cushionRx = Math.max(8, lipW * 0.23);
  const cushionRy = Math.max(4, lipH * 0.15);

  // Step 2: Per-pixel 3D physically shaded pigment + real vertical lip-crease texture
  for (let ly = 0; ly < bbox.bh; ly++) {
    const gy = bbox.y0 + ly;
    for (let lx = 0; lx < bbox.bw; lx++) {
      const gx = bbox.x0 + lx;
      const p = gy * w + gx;
      const mAlpha = getLipAlpha(lx, ly, p);
      if (mAlpha < 0.008) continue;

      const i = p * 4;
      const d = p * 3;
      const cr = outData[i],
        cg = outData[i + 1],
        cb = outData[i + 2];

      const origLum = 0.2126 * orig[i] + 0.7152 * orig[i + 1] + 0.0722 * orig[i + 2];
      const lowLum = 0.2126 * low[i] + 0.7152 * low[i + 1] + 0.0722 * low[i + 2];

      // Protect overlapping dark mustache/facial hairs at the very edge of the upper lip
      let mustacheGuard = 1;
      if (mAlpha < 0.75 && origLum < skinMed * 0.44) {
        mustacheGuard = clamp((origLum - skinMed * 0.26) / (skinMed * 0.18), 0.15, 1);
      }

      // 3D lip curvature lighting (preserves dark mouth corners & upper/lower lip parting shadow)
      const shading = Math.pow(clamp(lowLum / lipMedLum, 0.26, 1.34), 0.94);

      // Keep 100% of dark lip creases/parting troughs and ~86% of fine bright ridges
      const kR = detail[d] < 0 ? 1.0 : finish === "gloss" ? 0.74 : 0.88;
      const kG = detail[d + 1] < 0 ? 1.0 : finish === "gloss" ? 0.74 : 0.88;
      const kB = detail[d + 2] < 0 ? 1.0 : finish === "gloss" ? 0.74 : 0.88;

      // Preserve natural existing lip catchlights
      const origSpec = clamp((origLum - lipMedLum * 1.15) / 85, 0, 1);
      let specular = origSpec * specMul;

      if (finish === "gloss" && shading > 0.86) {
        const nx = (gx - lowerCushion.x) / cushionRx;
        const ny = (gy - lowerCushion.y) / cushionRy;
        const d2 = nx * nx + ny * ny;
        if (d2 < 1) {
          specular += Math.pow(1 - d2, 2.4) * 34 * intensity * mAlpha;
        }
      }

      // Kubelka-Munk hybrid: subtractive lip-stain + 3D-lit diffuse pigment + real micro-creases
      const baseR = cr - detail[d];
      const baseG = cg - detail[d + 1];
      const baseB = cb - detail[d + 2];

      const diffuseR = pig.r * shading;
      const diffuseG = pig.g * shading;
      const diffuseB = pig.b * shading;

      const stainR = (baseR * pig.r) / 215;
      const stainG = (baseG * pig.g) / 215;
      const stainB = (baseB * pig.b) / 215;

      const tr = diffuseR * (1 - stainMix) + stainR * stainMix + detail[d] * kR + specular;
      const tg = diffuseG * (1 - stainMix) + stainG * stainMix + detail[d + 1] * kG + specular;
      const tb = diffuseB * (1 - stainMix) + stainB * stainMix + detail[d + 2] * kB + specular;

      // Taper coverage softly at outer edge so lipstick melts naturally into skin
      const edgeSoft = Math.pow(mAlpha, 0.92);
      const a = clamp(edgeSoft * mustacheGuard * intensity * coverage, 0, 0.90);

      outData[i] = clamp255(cr * (1 - a) + tr * a);
      outData[i + 1] = clamp255(cg * (1 - a) + tg * a);
      outData[i + 2] = clamp255(cb * (1 - a) + tb * a);
    }
  }
}

// Master Pixel-Accurate Compositor (Kajal & Eyeliner removed)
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
      0.30 * layers.highlighter.intensity
    );
  }
  if (layers.eyebrow) applyEyebrowPixels(outData, lm, w, h, metrics, layers.eyebrow);
  if (layers.eyeshadow) applyEyeshadowPixels(outData, lm, w, h, metrics, layers.eyeshadow);
  if (layers.lip_liner) applyLipPixels(outData, lm, w, h, metrics, layers.lip_liner, "liner");
  if (layers.lipstick) applyLipPixels(outData, lm, w, h, metrics, layers.lipstick, "lipstick");
  if (layers.lip_gloss) applyLipPixels(outData, lm, w, h, metrics, layers.lip_gloss, "gloss");

  ctx.putImageData(outImg, 0, 0);
  drawVisibleTryonCanvas();
}

// ----------------------------------------------------------------------------
// 9. RETINA ZOOM, PAN & HAIRLINE SPLIT RENDERING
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

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, stageH);
    ctx.clip();
    ctx.drawImage(state.baseCanvas, dx, dy, drawW, drawH);
    ctx.restore();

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
// 10. MEDIAPIPE & CATALOG LOADING
// ----------------------------------------------------------------------------
function refreshReadyPill() {
  if (state.modelReady && state.catalogReady) {
    if (state.bisenetStatus === "ready") {
      el.readyPill.textContent = "HD Parser Ready";
    } else {
      el.readyPill.textContent = "Ready";
    }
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
    const rawCatalog = await resp.json();
    // Strictly exclude kajal & eyeliner even if an older products.json is present
    state.catalog = rawCatalog.filter((p) => !EXCLUDED_CATEGORIES.has(p.category));
    state.catalogReady = true;
    refreshReadyPill();
  } catch (err) {
    console.error("Catalog load error:", err);
    el.protocolWarning.classList.remove("hidden");
  }
}

// ----------------------------------------------------------------------------
// 11. CAMERA STREAM & LIVE WHITE-LIGHT GATE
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
        width: { ideal: 1440 },
        height: { ideal: 1080 },
      },
      audio: false,
    });
    state.stream = stream;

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
      } catch {}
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
// 12. CAPTURE / UPLOAD, PORTRAIT FRAMING & BISENET PARSING
// ----------------------------------------------------------------------------
function showLoader(msg) {
  el.loaderText.textContent = msg;
  el.scanLoader.classList.remove("hidden");
}

function hideLoader() {
  el.scanLoader.classList.add("hidden");
}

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

  const desiredH = faceH * 2.75;
  const desiredW = Math.max(faceW * 2.6, desiredH * 0.78);

  let cropW = Math.min(sw, desiredW);
  let cropH = Math.min(sh, desiredH);

  if (cropW / Math.max(1, cropH) < 0.62) {
    cropH = Math.min(sh, cropW / 0.62);
  }

  let cropX = fcx - cropW / 2;
  let cropY = fcy - cropH * 0.45;
  cropX = clamp(cropX, 0, Math.max(0, sw - cropW));
  cropY = clamp(cropY, 0, Math.max(0, sh - cropH));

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

  const refined = state.faceLandmarker.detect(state.baseCanvas);
  if (refined.faceLandmarks && refined.faceLandmarks.length) {
    return refined.faceLandmarks[0];
  }

  return sourceLandmarks.map((pt) => ({
    x: (pt.x * sw - cropX) / cropW,
    y: (pt.y * sh - cropY) / cropH,
    z: pt.z,
  }));
}

async function captureFromCamera() {
  if (!state.stream || !state.faceLandmarker) return;
  showLoader("Focusing & scanning your face...");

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

  showLoader("Scanning & parsing uploaded selfie...");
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

    const croppedLandmarks = autoCropToFacePortrait(rawCanvas, rawLandmarks);

    const tone = classifySkinTone(ev.skinLab);
    const hex = rgbToHex(ev.skinRgb.r, ev.skinRgb.g, ev.skinRgb.b);

    state.landmarks = croppedLandmarks;
    state.parseMasks = null;
    state.skinProfile = {
      ...tone,
      hex,
      rgb: ev.skinRgb,
      lab: ev.skinLab,
      cct: ev.illuminant.cct,
      whiteLightVerified: ev.whiteLightOk,
    };

    buildFrequencyCache(croppedLandmarks);

    // Run BiSeNet 19-Class Pixel Face Parsing immediately if model is ready
    if (state.bisenetSession) {
      showLoader("Running BiSeNet 19-class pixel parsing...");
      await new Promise((r) => setTimeout(r, 25));
      await runBiSeNetOnBaseCanvas();
    }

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
    updateParserStatusUI();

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
// 13. STUDIO TRAY (CATEGORY -> INDIVIDUAL PRODUCT -> SWATCHES)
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
    if (EXCLUDED_CATEGORIES.has(product.category)) continue;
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

    matchingShades.sort(
      (a, b) => (b.match.sortScore ?? b.match.score) - (a.match.sortScore ?? a.match.score)
    );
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
    concealer: 4,
    lip_gloss: 5,
    compact_powder: 6,
    bronzer_contour: 7,
    highlighter: 8,
    face_palette: 9,
    eyeshadow: 10,
    eyebrow: 11,
    lip_liner: 12,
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
      intensity: current ? current.intensity : DEFAULT_INTENSITY[cat] ?? 0.54,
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
  } else {
    el.layerControls.classList.add("hidden");
  }
}

// ----------------------------------------------------------------------------
// 14. GESTURE ENGINE (2-FINGER PINCH+PAN, 1-FINGER PAN, DOUBLE-TAP, SPLIT)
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
    target.closest(".stage-topbar, .stage-bottom-hud, .zoom-pill, .parser-badge") !== null;

  const updateSplit = (clientX) => {
    const rect = el.tryonStage.getBoundingClientRect();
    state.splitRatio = clamp((clientX - rect.left) / Math.max(1, rect.width), 0.04, 0.96);
    drawVisibleTryonCanvas();
  };

  const nearSplitLine = (clientX) => {
    if (!state.splitEnabled || state.bareMode) return false;
    const rect = el.tryonStage.getBoundingClientRect();
    const splitScreenX = rect.left + rect.width * state.splitRatio;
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

        state.panX += curMidX - pinchPrevMidX;
        state.panY += curMidY - pinchPrevMidY;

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
      beginPan(e.touches[0].clientX, e.touches[0].clientY);
    }
  });

  el.tryonStage.addEventListener("touchcancel", () => {
    mode = null;
  });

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

  el.zoomPillBtn.addEventListener("click", () => {
    const rect = el.tryonStage.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    setZoomAroundPoint(state.zoom > 1.1 ? 1 : 2.2, cx, cy);
  });
}

// ----------------------------------------------------------------------------
// 15. EVENT LISTENERS
// ----------------------------------------------------------------------------
function setupEvents() {
  el.startCameraBtn.addEventListener("click", startCamera);

  el.cameraVideo.addEventListener("click", async (e) => {
    if (!state.stream) return;
    const rect = el.cameraVideo.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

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
    el.parserBadge.classList.add("hidden");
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

  el.toggleSplitBtn.addEventListener("click", () => {
    state.splitEnabled = !state.splitEnabled;
    if (state.splitEnabled && state.bareMode) {
      state.bareMode = false;
      el.toggleBareBtn.classList.remove("active");
    }
    el.toggleSplitBtn.classList.toggle("active", state.splitEnabled);
    drawVisibleTryonCanvas();
  });

  el.toggleBareBtn.addEventListener("click", () => {
    state.bareMode = !state.bareMode;
    el.toggleBareBtn.classList.toggle("active", state.bareMode);
    drawVisibleTryonCanvas();
  });

  el.intensitySlider.addEventListener("input", () => {
    if (!state.focusedLayer || !state.activeLayers[state.focusedLayer]) return;
    const val = Number(el.intensitySlider.value) / 100;
    state.activeLayers[state.focusedLayer].intensity = val;
    el.intensityValue.textContent = `${Math.round(val * 100)}%`;
    renderMakeupLook();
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
// 16. BOOTSTRAP
// ----------------------------------------------------------------------------
async function init() {
  if (window.location.protocol === "file:") {
    el.protocolWarning.classList.remove("hidden");
  }
  setupEvents();
  // Load catalog + MediaPipe first so camera is instant; load BiSeNet ONNX concurrently in background
  initBiSeNetParser();
  await Promise.all([loadCatalog(), initFaceLandmarker()]);
}

init();
