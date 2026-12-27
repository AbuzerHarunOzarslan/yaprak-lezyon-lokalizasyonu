const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const L = require('../lib/lesionLocalization.ts');
const fixtures = require('./fixtures/lesion-localization.json');
const camWeights = require('../assets/models/leaf-cam-weights.json');
const metadata = require('../assets/models/metadata.json');
const labels = require('../assets/models/labels.json');

const bits = (b64, n) => { const b = Buffer.from(b64, 'base64'); const m = new Uint8Array(n); for (let i = 0; i < n; i++) m[i] = (b[i >> 3] >> (7 - (i & 7))) & 1; return m; };
const iou = (a, b) => { let i = 0, u = 0; for (let k = 0; k < a.length; k++) { i += a[k] & b[k]; u += a[k] | b[k]; } return u ? i / u : 1; };
const weights = L.decodeFloat32(camWeights.weights);

// Synthetic leaf: grey background, green disc (r = 100), three brown spots.
function synthetic(spots = [[100, 100, 12], [160, 120, 16], [120, 175, 9]], size = 256) {
  const rgb = new Uint8Array(size * size * 3), leaf = new Uint8Array(size * size), lesion = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const i = y * size + x; let c = [128, 128, 128];
    if ((x - 128) ** 2 + (y - 128) ** 2 <= 100 * 100) { c = [60, 140, 50]; leaf[i] = 1; }
    if (spots.some(([cx, cy, r]) => (x - cx) ** 2 + (y - cy) ** 2 <= r * r)) { c = [120, 70, 30]; lesion[i] = 1; }
    rgb.set(c, i * 3);
  }
  return { rgb, leaf, lesion, size };
}

test('model asset exposes features and the CAM weights belong to it', () => {
  const bytes = fs.readFileSync(path.join(__dirname, '../assets/models/leaf-resnet18.onnx'));
  assert.equal(crypto.createHash('sha256').update(bytes).digest('hex'), camWeights.modelSha256);
  assert.deepEqual(metadata.outputs, { probabilities: [1, 38], features: [1, 512, 4, 4] });
  assert.equal(metadata.camExport.maxProbabilityDiffVsPreviousOnnx, 0);
  assert.ok(metadata.camExport.images >= 200);
  assert.equal(weights.length, camWeights.classes * camWeights.channels);
  assert.equal(camWeights.classes, labels.length);
});

test('CAM and bilinear upsampling match the Python/OpenCV reference', () => {
  for (const f of fixtures.cam) {
    const cam = L.computeCam(L.decodeFloat32(f.features), weights, f.classIndex);
    cam.forEach((v, i) => assert.ok(Math.abs(v - f.cam4[i]) < 1e-5, f.file));
    L.resizeBilinear(cam, 4, 4, 19, 13).forEach((v, i) => assert.ok(Math.abs(v - f.cam_19x13[i]) < 1e-5, f.file));
  }
  const flat = L.computeCam(new Float32Array(512 * 16).fill(1), new Float32Array(512).fill(-1), 0);
  assert.ok(flat.every(v => v === 0), 'all-negative CAM is zero, not NaN');
});

test('segmentation matches the Python prototype on real photos', () => {
  assert.equal(fixtures.params.MIN_A_SHIFT, L.PARAMS.MIN_A_SHIFT);
  assert.equal(fixtures.params.B_WEIGHT, L.PARAMS.B_WEIGHT);
  for (const f of fixtures.segmentation) {
    const n = f.width * f.height;
    const seg = L.segment(new Uint8Array(Buffer.from(f.rgb, 'base64')), f.width, f.height, 3);
    assert.ok(iou(seg.leaf, bits(f.leaf, n)) > 0.98, f.file + ' leaf');
    const expected = bits(f.lesion, n);
    if (expected.some(Boolean)) assert.ok(iou(seg.lesion, expected) > 0.9, f.file + ' lesion');
    assert.ok(Math.abs(seg.severity - f.severity) < 1, f.file + ' severity');
  }
});

test('synthetic leaf: leaf mask, three lesions and severity', () => {
  const s = synthetic();
  const seg = L.segment(s.rgb, s.size, s.size, 3);
  assert.ok(iou(seg.leaf, s.leaf) > 0.95);
  assert.ok(iou(seg.lesion, s.lesion) > 0.85);
  assert.equal(L.components(seg.lesion, s.size, s.size).boxes.length, 3);
  const truth = 100 * s.lesion.reduce((a, b) => a + b, 0) / s.leaf.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(seg.severity - truth) < 1.5);
  const healthy = synthetic([]);
  assert.ok(L.segment(healthy.rgb, healthy.size, healthy.size, 3).severity < 0.5);
});

test('image-processing building blocks', () => {
  assert.deepEqual(L.ellipseRows(3), [0, 1, 0]);
  assert.deepEqual(L.ellipseRows(5), [0, 2, 2, 2, 0]);  // same as cv2.getStructuringElement
  assert.deepEqual(L.ellipseRows(11), [0, 3, 4, 5, 5, 5, 5, 5, 4, 3, 0]);
  assert.equal(L.roundHalfEven(2.5), 2); assert.equal(L.roundHalfEven(3.5), 4); assert.equal(L.scaleK(256, 256, 0.04), 11);
  const t = L.otsuThreshold([...Array(500).fill(10), ...Array(500).fill(50)]);
  assert.ok(t > 10 && t < 50);
  // morphology: erosion removes a 1-pixel speck, image borders are neutral
  const m = new Uint8Array(100).fill(1); m[55] = 0;
  assert.equal(L.erode(m, 10, 10, 3)[0], 1, 'border pixel survives erosion');
  assert.equal(L.erode(m, 10, 10, 3)[45], 0);
  const speck = new Uint8Array(100); speck[55] = 1;
  assert.equal(L.open(speck, 10, 10, 3).reduce((a, b) => a + b, 0), 0);
  assert.equal(L.dilate(speck, 10, 10, 3).reduce((a, b) => a + b, 0), 5);
  // holes and components
  const ring = new Uint8Array(49); for (let y = 1; y < 6; y++) for (let x = 1; x < 6; x++) ring[y * 7 + x] = (x === 3 && y === 3) ? 0 : 1;
  assert.equal(L.fillHoles(ring, 7, 7)[24], 1);
  const two = new Uint8Array(100); two[0] = two[1] = two[99] = 1;
  const { boxes } = L.components(two, 10, 10);
  assert.deepEqual(boxes.map(b => b.area), [2, 1]);
  assert.deepEqual(L.largestComponent(two, 10, 10).reduce((a, b) => a + b, 0), 2);
  // median filter removes salt noise and keeps flat areas
  const img = new Uint8Array(20 * 20 * 3).fill(100); img[(10 * 20 + 10) * 3] = 255;
  assert.equal(L.medianFilter(img, 20, 20)[(10 * 20 + 10) * 3], 100);
  // Lab of pure green / grey (OpenCV 8-bit convention)
  const lab = L.rgbToLab([0, 255, 0, 128, 128, 128], 2);
  assert.ok(lab.A[0] < 60 && lab.B[0] > 180);
  assert.equal(lab.A[1], 128); assert.equal(lab.B[1], 128);
  assert.deepEqual(L.fitSize(4000, 3000), { width: 256, height: 192 });
  assert.deepEqual(L.fitSize(100, 50), { width: 100, height: 50 });
});

test('drawing paths cover exactly the mask', () => {
  const m = new Uint8Array(12); m[1] = m[2] = m[6] = 1; // 4x3
  assert.equal(L.maskToPath(m, 4, 3), 'M1 0h2v1h-2zM2 1h1v1h-1z');
  const outline = L.outlinePath(m, 4, 3);
  assert.ok(outline.startsWith('M1 0h2'));
  assert.equal(L.outlinePath(new Uint8Array(12), 4, 3), '');
  assert.deepEqual(L.jet(0), [0, 0, 128]); assert.deepEqual(L.jet(1), [128, 0, 0]);
});

function probs(label, top = 0.95) {
  return labels.map(l => l === label ? top : (1 - top) / (labels.length - 1));
}

test('full pipeline: lesions gated by CAM, nothing drawn on confidently healthy leaves, under 1 s at 256 px', () => {
  const s = synthetic();
  const rgba = new Uint8Array(s.size * s.size * 4);
  for (let i = 0; i < s.size * s.size; i++) { rgba.set(s.rgb.subarray(i * 3, i * 3 + 3), i * 4); rgba[i * 4 + 3] = 255; }
  const features = new Float32Array(512 * 16).fill(1);          // uniform CAM -> everything "hot"
  const w = new Float32Array(38 * 512).fill(0.01);
  const input = { pixels: rgba, width: s.size, height: s.size, channels: 4, features, weights: w, labels };
  const sick = L.localizeLesions({ ...input, probabilities: probs('Tomato___Early_blight') });
  assert.equal(sick.suppressed, false);
  assert.equal(sick.boxes.length, 3);
  assert.ok(sick.affectedPercent > 3 && sick.affectedPercent < 6);
  assert.ok(sick.lesionPath.length > 0 && sick.outlinePath.length > 0);
  assert.equal(sick.cam.length, sick.gridWidth * sick.gridHeight);
  assert.ok(sick.ms < 1000, `took ${sick.ms} ms`);

  const healthy = L.localizeLesions({ ...input, probabilities: probs('Tomato___healthy') });
  assert.equal(healthy.suppressed, true); assert.equal(healthy.affectedPercent, 0); assert.equal(healthy.lesionPath, '');
  assert.equal(sick.tentative, false); assert.equal(healthy.tentative, false);
  // An *uncertain* healthy prediction keeps the regions, but only on request (tentative).
  const unsure = L.localizeLesions({ ...input, probabilities: probs('Tomato___healthy', 0.5) });
  assert.equal(unsure.suppressed, false); assert.ok(unsure.affectedPercent > 3); assert.equal(unsure.tentative, true);
  // An uncertain *disease* prediction is drawn as before.
  const unsureSick = L.localizeLesions({ ...input, probabilities: probs('Tomato___Early_blight', 0.5) });
  assert.equal(unsureSick.tentative, false); assert.ok(unsureSick.affectedPercent > 3);
  // Cold CAM (all features zero) removes every lesion.
  const cold = L.localizeLesions({ ...input, features: new Float32Array(512 * 16), probabilities: probs('Tomato___Early_blight') });
  assert.equal(cold.affectedPercent, 0);
});

test('real photo through the full pipeline stays within the mobile budget', () => {
  const f = fixtures.segmentation[0], cam = fixtures.cam.find(c => c.file === f.file);
  const pr = new Float32Array(38); pr[cam.classIndex] = 1;
  const r = L.localizeLesions({ pixels: new Uint8Array(Buffer.from(f.rgb, 'base64')), width: f.width, height: f.height, channels: 3,
    features: L.decodeFloat32(cam.features), weights, probabilities: pr, labels });
  assert.ok(r.affectedPercent > 5, String(r.affectedPercent));
  assert.ok(r.boxes.length > 0);
  assert.ok(r.ms < 1000);
});
