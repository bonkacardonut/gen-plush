// Step 1 of the engine: pixels in, regions out (all in working-resolution px).
//
//  1. Foreground mask: transparent PNG alpha, or flood-fill the background
//     from the image border.
//  2. Ink detection: if the silhouette edge is a dark line (typical for
//     drawings), find that "ink" color and its stroke width.
//  3. Optional opening to drop thin bits (whiskers, stray lines) from the
//     silhouette.
//  4. Color regions: k-means in Lab on non-ink pixels, drop slivers, decide
//     which ink parts are features (eyes, mouths) vs. outlines, then let the
//     outlines get absorbed by the regions next to them.
//  5. Trace contours for the body silhouette and every non-body region.

import { connectedComponents, distanceTransform, fillHoles, keepLargest, openMask } from './morph'
import { cleanContour, polygonArea, traceOuterContour, type Pt } from './contour'
import { deltaE, downscale, imageToLab, median, toHex, type RawImage, type RGB } from './image'
import { segment, KINDS, type RegionKind } from './segment'

export interface AnalyzeOptions {
  /** Longest side of the working image, px. Bigger = slower and more detail. */
  maxDim: number
  /** Lab deltaE: how different a pixel can be from the border color and still count as background. */
  bgTolerance: number
  /** Color clusters for the initial over-segmentation (adjacent similar ones get merged after). */
  colors: number
  /** Lab deltaE: touching regions closer than this merge into one piece. */
  colorMerge: number
  /** 0-1: how close to the outline color a pixel must be to count as ink. */
  inkTolerance: number
  /** Radius (working px) of the opening that removes thin parts. 'auto' = 0.75 x stroke width, 0 = off. */
  thinPartRemoval: 'auto' | number
  /** Smallest feature piece, as a fraction of the silhouette area. */
  minFeatureArea: number
  /** Contour smoothing radius in points. */
  smoothing: number
  /** RNG seed for k-means, so results are repeatable. */
  seed: number
}

export const DEFAULT_ANALYZE_OPTIONS: AnalyzeOptions = {
  maxDim: 800,
  bgTolerance: 18,
  colors: 12,
  colorMerge: 10,
  inkTolerance: 0.4,
  thinPartRemoval: 'auto',
  minFeatureArea: 0.0005,
  smoothing: 2,
  seed: 1,
}

export type FeatureKind = RegionKind

export interface FeatureRegion {
  id: string
  kind: FeatureKind
  /** Index into Analysis.palette. Same label = same felt color. */
  label: number
  color: RGB
  hex: string
  /** Outer outline, working px. */
  contour: Pt[]
  areaPx: number
  /** Widest inscribed circle diameter, working px. Small = thin sliver. */
  maxWidthPx: number
}

export interface Analysis {
  /** Working resolution (after downscale). All px values are in this space. */
  width: number
  height: number
  sourceWidth: number
  sourceHeight: number
  usedAlpha: boolean
  /** Outline stroke width in px, 0 if the image has no dark outline. */
  strokeWidthPx: number
  thinPartRadiusPx: number
  body: { contour: Pt[]; areaPx: number; label: number; color: RGB; hex: string }
  /** Non-body regions, largest first (bottom of the stack first). */
  features: FeatureRegion[]
  palette: RGB[]
  /** Palette index used for ink features, -1 if no ink. */
  inkLabel: number
  /** Per-pixel palette index, -1 = background. For debug views. */
  labels: Int32Array
  timingsMs: Record<string, number>
}

export function analyzeImage(source: RawImage, options: Partial<AnalyzeOptions> = {}): Analysis {
  const o = { ...DEFAULT_ANALYZE_OPTIONS, ...options }
  const t0 = now()
  const timings: Record<string, number> = {}
  const lap = (name: string, since: number) => { timings[name] = Math.round(now() - since); return now() }

  const img = downscale(source, o.maxDim)
  const { width: w, height: h } = img
  const n = w * h
  const lab = imageToLab(img)
  let t = lap('prepare', t0)

  // 1. Foreground
  const fgResult = foregroundMask(img, lab, o.bgTolerance)
  let fg: Uint8Array = fgResult.mask
  let fgDist = distanceTransform(fg, w, h)
  t = lap('foreground', t)

  // 2. Ink
  let ink = detectInk(lab, fg, fgDist, w, h, o.inkTolerance)
  t = lap('ink', t)

  // 2b. Broken outlines: if the background leaked in through a gap, put the
  // cut-off area back and redo ink detection on the corrected silhouette.
  if (fgResult.bgLike && ink.ref) {
    const closed = closeOutlineGaps(fg, fgResult.bgLike, lab, ink.ref, ink.thr, ink.strokeWidth, w, h)
    if (closed) {
      fg = closed
      fgDist = distanceTransform(fg, w, h)
      ink = detectInk(lab, fg, fgDist, w, h, o.inkTolerance)
    }
  }
  t = lap('gaps', t)

  // 3. Thin part removal
  const thinR = o.thinPartRemoval === 'auto' ? (ink.strokeWidth > 0 ? ink.strokeWidth * 0.75 : 0) : o.thinPartRemoval
  if (thinR > 0) {
    fg = fillHoles(keepLargest(openMask(fg, w, h, thinR), w, h), w, h)
    fgDist = distanceTransform(fg, w, h)
    for (let i = 0; i < n; i++) if (!fg[i]) ink.mask[i] = 0
  }
  t = lap('thinParts', t)

  // 4. Color regions
  let fgArea0 = 0
  for (let i = 0; i < n; i++) fgArea0 += fg[i]
  const seg = segment({
    img, lab, fg, fgDist, inkMask: ink.mask, strokeWidth: ink.strokeWidth, inkLab: ink.ref,
    colors: o.colors, colorMerge: o.colorMerge, minPx: Math.max(12, o.minFeatureArea * fgArea0), seed: o.seed,
  })
  t = lap('segment', t)

  // 5. Contours
  let fgArea = 0
  for (let i = 0; i < n; i++) fgArea += fg[i]
  const bodyContour = cleanContour(traceOuterContour(fg, w, h), o.smoothing + 1, 0.4)
  const minPx = Math.max(12, o.minFeatureArea * fgArea)
  const features = traceFeatures(seg.labels, seg.kinds, w, h, seg.bodyLabel, minPx, seg.palette, o.smoothing, fgDist, 2.5 * Math.max(1, ink.strokeWidth) + 1)
  lap('contours', t)
  timings.total = Math.round(now() - t0)

  return {
    width: w,
    height: h,
    sourceWidth: source.width,
    sourceHeight: source.height,
    usedAlpha: fgResult.usedAlpha,
    strokeWidthPx: ink.strokeWidth,
    thinPartRadiusPx: thinR,
    body: {
      contour: bodyContour,
      areaPx: fgArea,
      label: seg.bodyLabel,
      color: seg.palette[seg.bodyLabel],
      hex: toHex(seg.palette[seg.bodyLabel]),
    },
    features,
    palette: seg.palette,
    inkLabel: seg.inkLabel,
    labels: seg.labels,
    timingsMs: timings,
  }
}

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now())

// ---------------------------------------------------------------------------
// 1. Foreground

function foregroundMask(img: RawImage, lab: Float32Array, tol: number) {
  const { width: w, height: h, data } = img
  const n = w * h
  let transparent = 0
  for (let i = 0; i < n; i++) if (data[i * 4 + 3] < 128) transparent++

  let mask: Uint8Array = new Uint8Array(n)
  let usedAlpha = false
  let bgLike: Uint8Array | null = null
  if (transparent > n * 0.005) {
    usedAlpha = true
    for (let i = 0; i < n; i++) mask[i] = data[i * 4 + 3] >= 128 ? 1 : 0
  } else {
    // Reference background = median color of the border. Using the median
    // (not a corner pixel) survives scan lines or a stray strip on one edge.
    const border: number[] = []
    for (let x = 0; x < w; x++) border.push(x, (h - 1) * w + x)
    for (let y = 1; y < h - 1; y++) border.push(y * w, y * w + w - 1)
    const ref = new Float32Array([0, 1, 2].map((c) => median(border.map((i) => lab[i * 3 + c]))))

    const bg = new Uint8Array(n)
    const stack = new Int32Array(n)
    let sp = 0
    const push = (i: number) => {
      if (!bg[i] && deltaE(lab, i, ref) < tol) { bg[i] = 1; stack[sp++] = i }
    }
    for (const i of border) push(i)
    while (sp > 0) {
      const i = stack[--sp]
      const x = i % w, y = (i - x) / w
      if (x > 0) push(i - 1)
      if (x < w - 1) push(i + 1)
      if (y > 0) push(i - w)
      if (y < h - 1) push(i + w)
    }
    for (let i = 0; i < n; i++) mask[i] = bg[i] ? 0 : 1
    bgLike = new Uint8Array(n)
    for (let i = 0; i < n; i++) if (deltaE(lab, i, ref) < tol) bgLike[i] = 1
  }
  mask = fillHoles(keepLargest(mask, w, h), w, h)
  return { mask, usedAlpha, bgLike }
}

/**
 * Seals gaps in the outline (up to ~2 stroke widths) and re-floods the
 * background. Large, wide pockets that the sealed outline encloses but the
 * first flood reached were leaks: add them back. Narrow pockets (the slot
 * between two ears) stay background. Returns null when nothing changed.
 */
function closeOutlineGaps(
  fg: Uint8Array, bgLike: Uint8Array, lab: Float32Array, inkRef: Float32Array, thr: number,
  sw: number, w: number, h: number,
): Uint8Array | null {
  const n = w * h
  const r = Math.max(2, sw)
  const notInk = new Uint8Array(n)
  for (let i = 0; i < n; i++) notInk[i] = deltaE(lab, i, inkRef) < thr ? 0 : 1
  const toInk = distanceTransform(notInk, w, h, true)
  const barrier = (i: number) => toInk[i] <= r
  // Flood the background again, this time blocked by the thickened outline.
  const reached = new Uint8Array(n)
  const stack = new Int32Array(n)
  let sp = 0
  const push = (i: number) => {
    if (!reached[i] && bgLike[i] && !barrier(i)) { reached[i] = 1; stack[sp++] = i }
  }
  for (let x = 0; x < w; x++) { push(x); push((h - 1) * w + x) }
  for (let y = 0; y < h; y++) { push(y * w); push(y * w + w - 1) }
  while (sp > 0) {
    const i = stack[--sp]
    const x = i % w, y = (i - x) / w
    if (x > 0) push(i - 1)
    if (x < w - 1) push(i + 1)
    if (y > 0) push(i - w)
    if (y < h - 1) push(i + w)
  }
  // Pockets: background-colored, unreached, not part of the barrier, and
  // background in the original mask (i.e. the first flood leaked in here).
  const pocket = new Uint8Array(n)
  for (let i = 0; i < n; i++) if (!fg[i] && bgLike[i] && !reached[i] && !barrier(i)) pocket[i] = 1
  const cc = connectedComponents(pocket, w, h, 0)
  if (cc.count === 0) return null
  const pd = distanceTransform(pocket, w, h)
  const wide = new Float64Array(cc.count)
  for (let i = 0; i < n; i++) if (cc.ids[i] >= 0 && pd[i] > wide[cc.ids[i]]) wide[cc.ids[i]] = pd[i]
  let fgArea = 0
  for (let i = 0; i < n; i++) fgArea += fg[i]
  const accept = new Uint8Array(cc.count)
  let any = false
  for (let c = 0; c < cc.count; c++) {
    if (cc.areas[c] >= Math.max(0.01 * fgArea, 16 * r * r) && wide[c] >= 1.5 * r) { accept[c] = 1; any = true }
  }
  if (!any) return null
  // Add the pockets plus the sealed band around them, but not the band on the
  // outside of the outline (pixels near the re-flooded background).
  const notReached = new Uint8Array(n)
  for (let i = 0; i < n; i++) notReached[i] = reached[i] ? 0 : 1
  const toOutside = distanceTransform(notReached, w, h)
  const out = fg.slice()
  for (let i = 0; i < n; i++) {
    if (out[i]) continue
    const c = cc.ids[i]
    if ((c >= 0 && accept[c]) || (barrier(i) && !reached[i] && toOutside[i] > r + 1)) out[i] = 1
  }
  return fillHoles(keepLargest(out, w, h), w, h)
}

// ---------------------------------------------------------------------------
// 2. Ink

interface Ink {
  mask: Uint8Array
  dist: Float32Array
  strokeWidth: number
  /** Outline color (Lab) and match threshold, null when there's no outline. */
  ref: Float32Array | null
  thr: number
}

function detectInk(lab: Float32Array, fg: Uint8Array, fgDist: Float32Array, w: number, h: number, tolFactor: number): Ink {
  const n = w * h
  const none: Ink = { mask: new Uint8Array(n), dist: new Float32Array(n), strokeWidth: 0, ref: null, thr: 0 }

  // Outline candidates: the darkest quarter of a band ~20px deep along the
  // edge. Deep enough to get past anti-aliasing or a light sticker halo.
  let maxD = 0
  for (let i = 0; i < n; i++) if (fgDist[i] > maxD) maxD = fgDist[i]
  const bandDepth = Math.max(6, Math.min(0.025 * Math.max(w, h), maxD * 0.3))
  const deep = Math.max(bandDepth + 2, Math.min(maxD * 0.4, 30))
  const band: number[] = []
  const interior: number[] = []
  for (let i = 0; i < n; i++) {
    if (!fg[i]) continue
    if (fgDist[i] <= bandDepth) band.push(i)
    else if (fgDist[i] > deep) interior.push(i)
  }
  if (band.length < 50 || interior.length < 20) return none
  const bandS = sample(band)
  const dark = [...bandS].sort((p, q) => lab[p * 3] - lab[q * 3]).slice(0, Math.max(10, bandS.length >> 2))
  const ref = (idx: number[]) => new Float32Array([0, 1, 2].map((c) => median(sample(idx).map((i) => lab[i * 3 + c]))))
  const inkRef = ref(dark)
  const intRef = ref(interior)
  const contrast = deltaE(inkRef, 0, intRef, 0)
  if (intRef[0] - inkRef[0] < 15 || contrast < 25) return none

  const thr = Math.max(12, Math.min(40, tolFactor * contrast))
  // A real outline covers a good share of the edge band.
  let inBand = 0
  for (const i of bandS) if (deltaE(lab, i, inkRef) < thr) inBand++
  if (inBand < bandS.length * 0.12) return none

  const mask = new Uint8Array(n)
  for (let i = 0; i < n; i++) if (fg[i] && deltaE(lab, i, inkRef) < thr) mask[i] = 1
  const dist = distanceTransform(mask, w, h)

  // Stroke width from the ridge of the ink running along the edge band.
  const cc = connectedComponents(mask, w, h, 0)
  const outer = new Uint8Array(cc.count)
  for (let i = 0; i < n; i++) if (cc.ids[i] >= 0 && fgDist[i] <= bandDepth) outer[cc.ids[i]] = 1
  const ridge: number[] = []
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x
      if (!mask[i] || !outer[cc.ids[i]]) continue
      const d = dist[i]
      let isMax = true
      for (let dy = -1; dy <= 1 && isMax; dy++) for (let dx = -1; dx <= 1; dx++) if (dist[i + dy * w + dx] > d) { isMax = false; break }
      if (isMax) ridge.push(d)
    }
  }
  // Single-pixel specks (noise, anti-aliasing) would drag the median down.
  const solid = ridge.filter((d) => d >= 1.5)
  const use = solid.length >= Math.max(10, ridge.length * 0.2) ? solid : ridge
  if (use.length < 10) return none
  const strokeWidth = Math.max(1, 2 * median(use) - 1)
  return { mask, dist, strokeWidth, ref: inkRef, thr }
}

function sample(idx: number[], max = 20000): number[] {
  if (idx.length <= max) return idx
  const step = idx.length / max
  const out: number[] = []
  for (let k = 0; k < max; k++) out.push(idx[Math.floor(k * step)])
  return out
}

// ---------------------------------------------------------------------------
// 5. Feature contours

function traceFeatures(
  labels: Int32Array, kinds: Uint8Array, w: number, h: number, bodyLabel: number, minPx: number,
  palette: RGB[], smoothing: number, fgDist: Float32Array, edgeBand: number,
): FeatureRegion[] {
  const n = w * h
  const shifted = new Int32Array(n)
  for (let i = 0; i < n; i++) shifted[i] = labels[i] >= 0 ? labels[i] + 1 : 0
  const cc = connectedComponents(shifted, w, h, 0)
  // Body-colored areas that reach the silhouette edge ARE the body fabric.
  // Body-colored areas enclosed by other pieces (a red mouth inside a brown
  // face on a red body) still need their own piece, or the piece around them
  // would cover them up.
  const isBodyFabric = new Uint8Array(cc.count)
  for (let i = 0; i < n; i++) {
    const c = cc.ids[i]
    if (c >= 0 && labels[i] === bodyLabel && fgDist[i] <= edgeBand) isBodyFabric[c] = 1
  }
  const boxes = Array.from({ length: cc.count }, () => ({ x0: w, y0: h, x1: -1, y1: -1 }))
  for (let i = 0; i < n; i++) {
    const c = cc.ids[i]
    if (c < 0) continue
    const x = i % w, y = (i - x) / w
    const b = boxes[c]
    if (x < b.x0) b.x0 = x
    if (y < b.y0) b.y0 = y
    if (x > b.x1) b.x1 = x
    if (y > b.y1) b.y1 = y
  }

  const out: Omit<FeatureRegion, 'id'>[] = []
  for (let c = 0; c < cc.count; c++) {
    if (cc.areas[c] < minPx || isBodyFabric[c]) continue
    const b = boxes[c]
    const bw = b.x1 - b.x0 + 1, bh = b.y1 - b.y0 + 1
    const crop = new Uint8Array(bw * bh)
    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < bw; x++) if (cc.ids[(y + b.y0) * w + x + b.x0] === c) crop[y * bw + x] = 1
    }
    const filled = fillHoles(crop, bw, bh)
    const d = distanceTransform(filled, bw, bh)
    let maxR = 0
    for (let i = 0; i < d.length; i++) if (d[i] > maxR) maxR = d[i]
    // Bigger pieces get more smoothing; thin lines keep their shape.
    const radius = Math.max(1, Math.min(Math.round(smoothing * Math.sqrt(cc.areas[c]) / 20), Math.floor(maxR), smoothing * 4))
    const kindVotes = [0, 0, 0]
    for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) if (crop[y * bw + x]) kindVotes[kinds[(y + b.y0) * w + x + b.x0]]++
    const kind = KINDS[kindVotes.indexOf(Math.max(...kindVotes))]
    const contour = cleanContour(traceOuterContour(filled, bw, bh), radius, 0.4, 3).map(([x, y]) => [x + b.x0, y + b.y0] as Pt)
    if (contour.length < 3) continue
    const label = cc.values[c] - 1
    const maxWidthPx = 2 * maxR
    out.push({ kind, label, color: palette[label], hex: toHex(palette[label]), contour, areaPx: cc.areas[c], maxWidthPx })
  }
  // Stack by outline area, not pixel count: a ring (a mouth's frame) must go
  // under what it surrounds, even though it has fewer pixels.
  out.sort((a, b) => Math.abs(polygonArea(b.contour)) - Math.abs(polygonArea(a.contour)))
  return out.map((f, i) => ({ id: `f${i}`, ...f }))
}

/** RGBA image of the label map, for debugging the segmentation. */
export function renderLabels(a: Analysis): RawImage {
  const data = new Uint8ClampedArray(a.width * a.height * 4)
  for (let i = 0; i < a.labels.length; i++) {
    const l = a.labels[i]
    if (l < 0) continue
    const [r, g, b] = a.palette[l]
    data[i * 4] = r
    data[i * 4 + 1] = g
    data[i * 4 + 2] = b
    data[i * 4 + 3] = 255
  }
  return { width: a.width, height: a.height, data }
}
