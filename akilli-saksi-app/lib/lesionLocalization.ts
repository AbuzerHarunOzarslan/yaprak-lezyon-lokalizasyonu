// On-device lesion localization: classical segmentation + gradient-free CAM.
// Pure TypeScript port of backend/localization (lesion_segmentation.py, cam.py, combine.py).
// No native code, no imports: runs in Hermes and in Node tests. OpenCV behaviour is mirrored
// where it matters (8-bit Lab, elliptic kernels, morphology borders, Otsu, bilinear resize).

export type Mask = Uint8Array; // 0 / 1, row-major
export type Box = { x: number; y: number; w: number; h: number; area: number };
export type LesionLocalization = {
  width: number; height: number;
  /** Lesion area / leaf area, percent. */
  affectedPercent: number;
  leafPercent: number;
  /** SVG path (viewBox 0 0 width height) filling the lesion pixels. */
  lesionPath: string;
  /** SVG path of the lesion outlines (pixel edges). */
  outlinePath: string;
  boxes: Box[];
  /** CAM resampled to gridWidth x gridHeight cells, values 0..1 (heat map layer). */
  cam: number[]; gridWidth: number; gridHeight: number;
  suppressed: boolean;
  /** Model leans healthy but is not sure: regions are only shown when the user asks. */
  tentative: boolean;
  ms: number;
};

// Same values as backend/localization (chosen on the PlantSeg val subset).
export const PARAMS = { MIN_A_SHIFT: 8, B_WEIGHT: 0.5, CAM_THRESHOLD: 0.4, MEDIAN: 5, MIN_AREA_FRAC: 0.0008 };

// ---------------------------------------------------------------- helpers
/** Working size for localization: longest side = maxSide, aspect ratio kept, never upscaled. */
export function fitSize(width: number, height: number, maxSide = 256) {
  const s = Math.min(1, maxSide / Math.max(width, height));
  return { width: Math.max(1, Math.round(width * s)), height: Math.max(1, Math.round(height * s)) };
}

// Python's round(): half to even (kernel sizes must match the prototype).
export function roundHalfEven(x: number) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}
export const scaleK = (w: number, h: number, frac: number) => Math.max(3, roundHalfEven(Math.max(w, h) * frac) | 1);

// cv2.getStructuringElement(MORPH_ELLIPSE, (k, k)) as half-widths per row.
export function ellipseRows(size: number): number[] {
  const k = Math.max(1, Math.trunc(size)) | 1, r = Math.floor(k / 2);
  const rows: number[] = [];
  for (let i = 0; i < k; i++) {
    const dy = i - r;
    rows.push(r === 0 ? 0 : Math.round(r * Math.sqrt((r * r - dy * dy) / (r * r))));
  }
  return rows;
}

// Binary morphology with an elliptic kernel. OpenCV's default border makes out-of-image
// pixels neutral: they count as foreground for erosion and as background for dilation.
function morph(mask: Mask, w: number, h: number, size: number, erode: boolean): Mask {
  const rows = ellipseRows(size), r = (rows.length - 1) / 2;
  const prefix = new Int32Array((w + 1) * h);
  for (let y = 0; y < h; y++) {
    let s = 0; const o = y * (w + 1);
    for (let x = 0; x < w; x++) { s += mask[y * w + x]; prefix[o + x + 1] = s; }
  }
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let hit = erode;
    for (let i = 0; i < rows.length; i++) {
      const yy = y + i - r;
      if (yy < 0 || yy >= h) continue; // neutral row
      const dx = rows[i], x0 = x - dx, x1 = x + dx;
      const a = Math.max(0, x0), b = Math.min(w - 1, x1), o = yy * (w + 1);
      const count = prefix[o + b + 1] - prefix[o + a];
      if (erode) { if (count < b - a + 1) { hit = false; break; } } // outside columns are neutral
      else if (count > 0) { hit = true; break; }
    }
    out[y * w + x] = hit ? 1 : 0;
  }
  return out;
}
export const erode = (m: Mask, w: number, h: number, k: number) => morph(m, w, h, k, true);
export const dilate = (m: Mask, w: number, h: number, k: number) => morph(m, w, h, k, false);
export const open = (m: Mask, w: number, h: number, k: number) => dilate(erode(m, w, h, k), w, h, k);
export const close = (m: Mask, w: number, h: number, k: number) => erode(dilate(m, w, h, k), w, h, k);

/** Otsu threshold of arbitrary float values (256-bin quantisation, as in the prototype). */
export function otsuThreshold(values: ArrayLike<number>): number {
  const n = values.length;
  if (!n) return 0;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) { const v = values[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
  if (hi - lo < 1e-9) return hi;
  const hist = new Float64Array(256);
  for (let i = 0; i < n; i++) hist[Math.round((values[i] - lo) / (hi - lo) * 255)]++;
  // Literal port of OpenCV's getThreshVal_Otsu_8u (including its running-mean update).
  let mu = 0; for (let i = 0; i < 256; i++) mu += i * hist[i] / n;
  const EPS = 1.1920928955078125e-7;
  let q1 = 0, mu1 = 0, best = 0, bestT = 0;
  for (let t = 0; t < 256; t++) {
    const p = hist[t] / n;
    mu1 *= q1;
    q1 += p;
    const q2 = 1 - q1;
    if (Math.min(q1, q2) < EPS || Math.max(q1, q2) > 1 - EPS) continue;
    mu1 = (mu1 + t * p) / q1;
    const mu2 = (mu - q1 * mu1) / q2;
    const v = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
    if (v > best) { best = v; bestT = t; }
  }
  return lo + (bestT + 0.5) / 255 * (hi - lo);
}

/** numpy.percentile (linear) for integer values 0..255 given as a histogram. */
function histPercentile(hist: Uint32Array, total: number, q: number) {
  const rank = q / 100 * (total - 1), lo = Math.floor(rank), frac = rank - lo;
  const valueAt = (k: number) => { let seen = 0; for (let v = 0; v < 256; v++) { seen += hist[v]; if (seen > k) return v; } return 255; };
  const a = valueAt(lo);
  return frac > 0 ? a + frac * (valueAt(lo + 1) - a) : a;
}

// ---------------------------------------------------------------- colour
const SRGB = new Float64Array(256).map((_, i) => { const v = i / 255; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
const fLab = (t: number) => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;

/** cv2.cvtColor(RGB2LAB) for 8-bit images: L*255/100, a+128, b+128, rounded to 0..255. */
export function rgbToLab(rgb: ArrayLike<number>, n: number, channels = 3) {
  const L = new Uint8Array(n), A = new Uint8Array(n), B = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const r = SRGB[rgb[i * channels]], g = SRGB[rgb[i * channels + 1]], b = SRGB[rgb[i * channels + 2]];
    const X = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456;
    const Y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    const Z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754;
    const fy = fLab(Y);
    const l = Y > 0.008856 ? 116 * fy - 16 : 903.3 * Y;
    const clamp = (v: number) => v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
    L[i] = clamp(l * 255 / 100);
    A[i] = clamp(500 * (fLab(X) - fy) + 128);
    B[i] = clamp(200 * (fy - fLab(Z)) + 128);
  }
  return { L, A, B };
}

/** 5x5 median per channel with replicated borders (cv2.medianBlur); Huang's sliding histogram. */
export function medianFilter(rgb: Uint8Array, w: number, h: number, size = 5, channels = 3): Uint8Array {
  const out = new Uint8Array(w * h * channels), r = size >> 1, half = (size * size) >> 1;
  const hist = new Int32Array(256);
  const px = (x: number, y: number, c: number) => rgb[((y < 0 ? 0 : y >= h ? h - 1 : y) * w + (x < 0 ? 0 : x >= w ? w - 1 : x)) * channels + c];
  for (let c = 0; c < channels; c++) for (let y = 0; y < h; y++) {
    hist.fill(0);
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) hist[px(dx, y + dy, c)]++;
    let med = 0, below = 0; // below = number of values < med
    while (below + hist[med] <= half) { below += hist[med]; med++; }
    out[(y * w) * channels + c] = med;
    for (let x = 1; x < w; x++) {
      for (let dy = -r; dy <= r; dy++) {
        const o = px(x - r - 1, y + dy, c), n = px(x + r, y + dy, c);
        hist[o]--; if (o < med) below--;
        hist[n]++; if (n < med) below++;
      }
      while (below > half) { med--; below -= hist[med]; }
      while (below + hist[med] <= half) { below += hist[med]; med++; }
      out[(y * w + x) * channels + c] = med;
    }
  }
  return out;
}

// ---------------------------------------------------------------- regions
/** Connected components (8-neighbourhood). Returns labels (0 = background) and boxes (index = label-1). */
export function components(mask: Mask, w: number, h: number) {
  const labels = new Int32Array(w * h), stack = new Int32Array(w * h), boxes: Box[] = [];
  for (let start = 0; start < w * h; start++) {
    if (!mask[start] || labels[start]) continue;
    const id = boxes.length + 1;
    let top = 0, x0 = w, y0 = h, x1 = -1, y1 = -1, area = 0;
    stack[top++] = start; labels[start] = id;
    while (top) {
      const p = stack[--top], x = p % w, y = (p - x) / w;
      area++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
        const q = yy * w + xx;
        if (mask[q] && !labels[q]) { labels[q] = id; stack[top++] = q; }
      }
    }
    boxes.push({ x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1, area });
  }
  return { labels, boxes };
}

export function largestComponent(mask: Mask, w: number, h: number): Mask {
  const { labels, boxes } = components(mask, w, h);
  const out = new Uint8Array(w * h);
  if (!boxes.length) return out;
  let best = 0; boxes.forEach((b, i) => { if (b.area > boxes[best].area) best = i; });
  for (let i = 0; i < w * h; i++) out[i] = labels[i] === best + 1 ? 1 : 0;
  return out;
}

/** Background not 4-connected to the border becomes foreground (cv2.floodFill from a padded corner). */
export function fillHoles(mask: Mask, w: number, h: number): Mask {
  const seen = new Uint8Array(w * h), stack = new Int32Array(w * h);
  let top = 0;
  const push = (p: number) => { if (!mask[p] && !seen[p]) { seen[p] = 1; stack[top++] = p; } };
  for (let x = 0; x < w; x++) { push(x); push((h - 1) * w + x); }
  for (let y = 0; y < h; y++) { push(y * w); push(y * w + w - 1); }
  while (top) {
    const p = stack[--top], x = p % w;
    if (x > 0) push(p - 1); if (x < w - 1) push(p + 1);
    if (p >= w) push(p - w); if (p < w * (h - 1)) push(p + w);
  }
  const out = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) out[i] = mask[i] || !seen[i] ? 1 : 0;
  return out;
}

function removeSmall(mask: Mask, w: number, h: number, minArea: number): Mask {
  const { labels, boxes } = components(mask, w, h);
  const out = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) if (labels[i] && boxes[labels[i] - 1].area >= minArea) out[i] = 1;
  return out;
}

const count = (m: Mask) => { let s = 0; for (let i = 0; i < m.length; i++) s += m[i]; return s; };

// ---------------------------------------------------------------- segmentation
export type Segmentation = { leaf: Mask; lesion: Mask; severity: number };

/** Leaf mask (green seed + yellow/brown band, largest component, closing, hole filling). */
export function leafMask(lab: ReturnType<typeof rgbToLab>, w: number, h: number): Mask {
  const n = w * h, green = new Float32Array(n), yg = new Float32Array(n);
  for (let i = 0; i < n; i++) { green[i] = 128 - lab.A[i]; yg[i] = lab.B[i] - lab.A[i]; }
  const tg = Math.min(Math.max(otsuThreshold(green), 3), 6), ty = Math.min(Math.max(otsuThreshold(yg), 6), 12);
  let seed: Mask = new Uint8Array(n);
  for (let i = 0; i < n; i++) seed[i] = green[i] > tg ? 1 : 0;
  const band = dilate(seed, w, h, scaleK(w, h, 0.04));
  for (let i = 0; i < n; i++) if (band[i] && yg[i] > ty) seed[i] = 1;
  seed = open(seed, w, h, 3);
  const leaf = close(largestComponent(seed, w, h), w, h, scaleK(w, h, 0.04));
  return fillHoles(leaf, w, h);
}

/** Lesions inside the leaf: Lab a* and b* shift from the greenest quarter, threshold max(Otsu, MIN_A_SHIFT). */
export function lesionMask(lab: ReturnType<typeof rgbToLab>, leaf: Mask, w: number, h: number): Mask {
  const n = w * h, inner = erode(leaf, w, h, scaleK(w, h, 0.012)), out = new Uint8Array(n);
  const total = count(inner);
  if (total < 50) return out;
  const ha = new Uint32Array(256), hb = new Uint32Array(256);
  for (let i = 0; i < n; i++) if (inner[i]) { ha[lab.A[i]]++; hb[lab.B[i]]++; }
  const aRef = histPercentile(ha, total, 25), bRef = histPercentile(hb, total, 25);
  const score = new Float32Array(n), inside = new Float32Array(total);
  let j = 0;
  for (let i = 0; i < n; i++) {
    score[i] = (lab.A[i] - aRef) + PARAMS.B_WEIGHT * Math.max(lab.B[i] - bRef, 0);
    if (inner[i]) inside[j++] = score[i];
  }
  const t = Math.max(otsuThreshold(inside), PARAMS.MIN_A_SHIFT);
  for (let i = 0; i < n; i++) if (inner[i] && score[i] > t && !(lab.L[i] < 50 && lab.A[i] < 128)) out[i] = 1;
  const leafArea = count(leaf);
  let m = close(open(out, w, h, 3), w, h, scaleK(w, h, 0.012));
  m = removeSmall(m, w, h, Math.max(4, Math.trunc(PARAMS.MIN_AREA_FRAC * (leafArea || n))));
  for (let i = 0; i < n; i++) m[i] &= leaf[i];
  return m;
}

export function severity(lesion: Mask, leaf: Mask) {
  let l = 0, a = 0;
  for (let i = 0; i < leaf.length; i++) if (leaf[i]) { a++; if (lesion[i]) l++; }
  return a ? 100 * l / a : 0;
}

/** Full classical pipeline on an RGB(A) image (already at the working size, e.g. <= 256 px). */
export function segment(pixels: Uint8Array, w: number, h: number, channels = 3): Segmentation {
  let rgb = pixels;
  if (channels !== 3) { rgb = new Uint8Array(w * h * 3); for (let i = 0; i < w * h; i++) { rgb[i * 3] = pixels[i * channels]; rgb[i * 3 + 1] = pixels[i * channels + 1]; rgb[i * 3 + 2] = pixels[i * channels + 2]; } }
  const lab = rgbToLab(medianFilter(rgb, w, h, PARAMS.MEDIAN), w * h);
  const leaf = leafMask(lab, w, h);
  const lesion = lesionMask(lab, leaf, w, h);
  return { leaf, lesion, severity: severity(lesion, leaf) };
}

// ---------------------------------------------------------------- CAM
export function decodeFloat32(base64: string): Float32Array {
  const bin = globalThis.atob(base64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer), out = new Float32Array(bytes.length / 4);
  for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
  return out;
}

/** CAM_c = ReLU(sum_k w[c,k] F_k), scaled to [0,1]. features: NCHW 1 x K x fh x fw. */
export function computeCam(features: ArrayLike<number>, weights: ArrayLike<number>, classIndex: number, channels = 512, fh = 4, fw = 4): Float32Array {
  const cells = fh * fw, out = new Float32Array(cells), base = classIndex * channels;
  for (let k = 0; k < channels; k++) {
    const wk = weights[base + k];
    if (wk === 0) continue;
    for (let i = 0; i < cells; i++) out[i] += wk * features[k * cells + i];
  }
  let peak = 0;
  for (let i = 0; i < cells; i++) { if (out[i] < 0) out[i] = 0; if (out[i] > peak) peak = out[i]; }
  for (let i = 0; i < cells; i++) out[i] = peak > 0 ? out[i] / peak : 0;
  return out;
}

/** cv2.resize(INTER_LINEAR) of a float map (half-pixel centres, edge clamping). */
export function resizeBilinear(src: ArrayLike<number>, sw: number, sh: number, dw: number, dh: number): Float32Array {
  const out = new Float32Array(dw * dh), sx = sw / dw, sy = sh / dh;
  const axis = (d: number, scale: number, size: number): [number, number] => {
    let f = (d + 0.5) * scale - 0.5, i = Math.floor(f); f -= i;
    if (i < 0) { i = 0; f = 0; }
    if (i >= size - 1) { i = size - 1; f = 0; }
    return [i, f];
  };
  for (let y = 0; y < dh; y++) {
    const [y0, fy] = axis(y, sy, sh), y1 = Math.min(y0 + 1, sh - 1);
    for (let x = 0; x < dw; x++) {
      const [x0, fx] = axis(x, sx, sw), x1 = Math.min(x0 + 1, sw - 1);
      out[y * dw + x] = (src[y0 * sw + x0] * (1 - fx) + src[y0 * sw + x1] * fx) * (1 - fy)
        + (src[y1 * sw + x0] * (1 - fx) + src[y1 * sw + x1] * fx) * fy;
    }
  }
  return out;
}

/** Same rule as the classifier UI: uncertain if top < 0.65 or top - second < 0.15. */
export function confidentlyHealthy(probabilities: ArrayLike<number>, labels: string[]) {
  let best = 0, second = -1;
  for (let i = 1; i < probabilities.length; i++) {
    if (probabilities[i] > probabilities[best]) { second = best; best = i; }
    else if (second < 0 || probabilities[i] > probabilities[second]) second = i;
  }
  const top = probabilities[best], margin = top - (second >= 0 ? probabilities[second] : 0);
  return labels[best].toLowerCase().endsWith('healthy') && top >= 0.65 && margin >= 0.15;
}

/** Top class is healthy, with any confidence. Colour alone marked lesions on most healthy leaves here. */
export function leansHealthy(probabilities: ArrayLike<number>, labels: string[]) {
  let best = 0;
  for (let i = 1; i < probabilities.length; i++) if (probabilities[i] > probabilities[best]) best = i;
  return labels[best].toLowerCase().endsWith('healthy');
}

// ---------------------------------------------------------------- drawing
/** Lesion pixels as horizontal runs: "M x y h n v 1 h -n z". */
export function maskToPath(mask: Mask, w: number, h: number): string {
  const parts: string[] = [];
  for (let y = 0; y < h; y++) {
    let x = 0;
    while (x < w) {
      if (!mask[y * w + x]) { x++; continue; }
      const s = x; while (x < w && mask[y * w + x]) x++;
      parts.push(`M${s} ${y}h${x - s}v1h${s - x}z`);
    }
  }
  return parts.join('');
}

/** Pixel-edge outlines, merged into straight runs. */
export function outlinePath(mask: Mask, w: number, h: number): string {
  const on = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && mask[y * w + x] === 1;
  const parts: string[] = [];
  for (let y = 0; y <= h; y++) { // horizontal edges between rows y-1 and y
    let x = 0;
    while (x < w) {
      if (on(x, y - 1) === on(x, y)) { x++; continue; }
      const s = x; while (x < w && on(x, y - 1) !== on(x, y)) x++;
      parts.push(`M${s} ${y}h${x - s}`);
    }
  }
  for (let x = 0; x <= w; x++) { // vertical edges between columns x-1 and x
    let y = 0;
    while (y < h) {
      if (on(x - 1, y) === on(x, y)) { y++; continue; }
      const s = y; while (y < h && on(x - 1, y) !== on(x, y)) y++;
      parts.push(`M${x} ${s}v${y - s}`);
    }
  }
  return parts.join('');
}

/** Approximation of OpenCV COLORMAP_JET for value 0..1 -> [r, g, b]. */
export function jet(v: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, v));
  const c = (x: number) => Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - x))));
  return [c(3), c(2), c(1)];
}

// ---------------------------------------------------------------- full pipeline
export type LocalizeInput = {
  pixels: Uint8Array; width: number; height: number; channels?: number;
  features: ArrayLike<number>; probabilities: ArrayLike<number>; labels: string[];
  weights: ArrayLike<number>; featureShape?: [number, number, number];
};

export function localizeLesions(input: LocalizeInput, now: () => number = Date.now): LesionLocalization {
  const t0 = now();
  const { width: w, height: h } = input;
  const [channels, fh, fw] = input.featureShape ?? [512, 4, 4];
  let best = 0;
  for (let i = 1; i < input.probabilities.length; i++) if (input.probabilities[i] > input.probabilities[best]) best = i;
  const seg = segment(input.pixels, w, h, input.channels ?? 4);
  const cam4 = computeCam(input.features, input.weights, best, channels, fh, fw);
  const camFull = resizeBilinear(cam4, fw, fh, w, h);
  const suppressed = confidentlyHealthy(input.probabilities, input.labels);
  const lesion = new Uint8Array(w * h);
  if (!suppressed) for (let i = 0; i < w * h; i++) lesion[i] = seg.lesion[i] && camFull[i] > PARAMS.CAM_THRESHOLD ? 1 : 0;
  const boxes = components(lesion, w, h).boxes.filter(b => b.area >= 6).sort((a, b) => b.area - a.area).slice(0, 40);
  const gridWidth = w >= h ? 24 : Math.max(1, Math.round(24 * w / h)), gridHeight = h > w ? 24 : Math.max(1, Math.round(24 * h / w));
  const grid = resizeBilinear(cam4, fw, fh, gridWidth, gridHeight);
  return {
    width: w, height: h,
    affectedPercent: severity(lesion, seg.leaf),
    leafPercent: 100 * count(seg.leaf) / (w * h),
    lesionPath: maskToPath(lesion, w, h), outlinePath: outlinePath(lesion, w, h), boxes,
    cam: Array.from(grid, v => Math.round(v * 1000) / 1000), gridWidth, gridHeight,
    suppressed, tentative: !suppressed && boxes.length > 0 && leansHealthy(input.probabilities, input.labels), ms: now() - t0,
  };
}
