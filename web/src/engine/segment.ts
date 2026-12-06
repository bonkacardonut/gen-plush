// Color segmentation for line-art (v2).
//
//  A. Ink split by shape: thick ink is a fill (hair, big pupils), compact ink
//     blobs not glued into outline junctions are features (eyes, noses), the
//     rest is line work.
//  B. Over-segment the non-ink pixels with k-means, then merge *adjacent*
//     regions whose colors are close. Gradients collapse into one region,
//     but two different colors (lime vs yellow) stay apart even if similar.
//  C. Drop tiny and sliver regions (anti-aliasing halos).
//  D. Keep isolated lines (mouths, closed eyes): lines whose two sides are
//     the same region. Lines between two different regions are outlines.
//  E. Absorb outlines and slivers into the nearest kept region (Euclidean),
//     then a majority filter to clean up stair-stepping.
//  F. Group regions into felt colors; body fabric = color along the edge.

import { connectedComponents, distanceTransform, openMask } from './morph'
import { deltaE, mulberry32, type RawImage, type RGB } from './image'

export type RegionKind = 'region' | 'ink-blob' | 'ink-line'

export interface SegmentInput {
  img: RawImage
  lab: Float32Array
  fg: Uint8Array
  fgDist: Float32Array
  inkMask: Uint8Array
  strokeWidth: number
  /** Outline color (Lab), null when there's no outline. */
  inkLab: Float32Array | null
  colors: number
  colorMerge: number
  minPx: number
  seed: number
}

export interface Segmentation {
  /** Felt color index per pixel, -1 = background. */
  labels: Int32Array
  /** Kind of the region each pixel belongs to (index into KINDS), for feature typing. */
  kinds: Uint8Array
  palette: RGB[]
  bodyLabel: number
  /** Felt color used for ink features, -1 if none. */
  inkLabel: number
}

export const KINDS: RegionKind[] = ['region', 'ink-blob', 'ink-line']
const NONE = -1
const UNASSIGNED = -2

interface Region { area: number; L: number; a: number; b: number; r: number; g: number; bl: number; kind: number }

export function segment(s: SegmentInput): Segmentation {
  const { img, lab, fg, fgDist, inkMask, strokeWidth: sw, minPx } = s
  const { width: w, height: h, data } = img
  const n = w * h
  const region = new Int32Array(n).fill(NONE)
  const regions: Region[] = []
  const newRegion = (kind: number) => {
    regions.push({ area: 0, L: 0, a: 0, b: 0, r: 0, g: 0, bl: 0, kind })
    return regions.length - 1
  }
  const addPixel = (rid: number, i: number) => {
    const R = regions[rid]
    R.area++
    R.L += lab[i * 3]; R.a += lab[i * 3 + 1]; R.b += lab[i * 3 + 2]
    R.r += data[i * 4]; R.g += data[i * 4 + 1]; R.bl += data[i * 4 + 2]
    region[i] = rid
  }
  const meanLab = (R: Region) => [R.L / R.area, R.a / R.area, R.b / R.area]

  // ---- A. ink: fills vs lines
  const lineInk = new Uint8Array(n)
  if (sw > 0) {
    // Judge shapes with small holes filled, so an eye with a white highlight
    // still reads as a solid blob rather than a thin ring.
    const shape = fillSmallHoles(inkMask, w, h, 4 * sw * sw)
    const shapeDist = distanceTransform(shape, w, h)
    const opened = openMask(shape, w, h, Math.max(1.5, 0.75 * sw))
    const cc = connectedComponents(opened, w, h, 0)
    const border = new Float64Array(cc.count)
    const contact = new Float64Array(cc.count)
    const onEdge = new Uint8Array(cc.count)
    const rmax = new Float64Array(cc.count)
    const isLine = (j: number) => shape[j] === 1 && cc.ids[j] === -1
    for (let i = 0; i < n; i++) {
      const c = cc.ids[i]
      if (c < 0) continue
      if (shapeDist[i] > rmax[c]) rmax[c] = shapeDist[i]
      if (fgDist[i] <= 1.5) onEdge[c] = 1
      const x = i % w, y = (i - x) / w
      if (x < 2 || y < 2 || x >= w - 2 || y >= h - 2) continue
      if (cc.ids[i - 1] === c && cc.ids[i + 1] === c && cc.ids[i - w] === c && cc.ids[i + w] === c) continue
      border[c]++
      if (isLine(i - 1) || isLine(i + 1) || isLine(i - w) || isLine(i + w) ||
        isLine(i - 2) || isLine(i + 2) || isLine(i - 2 * w) || isLine(i + 2 * w)) contact[c]++
    }
    const kindOf = new Int8Array(cc.count).fill(-1)
    for (let c = 0; c < cc.count; c++) {
      if (cc.areas[c] < minPx * 0.5) continue
      const compact = cc.areas[c] <= 6 * Math.PI * rmax[c] * rmax[c]
      // Outline-colored filled area (hair, big pupils): clearly wider than a
      // stroke, and either really wide or blob-shaped (not a thick stretch of line).
      // Compact ones are dots (eyes, noses) and are typed as blobs.
      if (rmax[c] >= 1.5 * sw && compact) kindOf[c] = 1
      else if (rmax[c] >= 3 * sw) kindOf[c] = 0
      // Small solid dot (eye, nose) not welded into outline junctions.
      else if (cc.areas[c] <= 2.5 * Math.PI * rmax[c] * rmax[c] && !onEdge[c] && contact[c] <= 0.35 * border[c]) kindOf[c] = 1
    }
    const rid = new Int32Array(cc.count).fill(-1)
    for (let i = 0; i < n; i++) {
      if (!inkMask[i]) continue
      const c = cc.ids[i]
      if (c >= 0 && kindOf[c] >= 0) {
        if (rid[c] < 0) rid[c] = newRegion(kindOf[c])
        addPixel(rid[c], i)
      } else lineInk[i] = 1
    }
  }

  // ---- B. over-segment non-ink pixels, then merge adjacent similar regions
  const cand: number[] = []
  for (let i = 0; i < n; i++) if (fg[i] && !inkMask[i]) cand.push(i)
  const centers = kmeans(lab, subsample(cand, 20000), s.colors, mulberry32(s.seed))
  const K = centers.length / 3
  const cluster = new Int32Array(n).fill(-1)
  for (const i of cand) {
    let best = 0, bestD = Infinity
    for (let c = 0; c < K; c++) {
      const d = deltaE(lab, i, centers, c)
      if (d < bestD) { bestD = d; best = c }
    }
    cluster[i] = best + 1
  }
  {
    const cc = connectedComponents(cluster, w, h, -1)
    const base = regions.length
    for (let c = 0; c < cc.count; c++) newRegion(0)
    for (let i = 0; i < n; i++) if (cc.ids[i] >= 0) addPixel(base + cc.ids[i], i)
  }

  const parent = regions.map((_, i) => i)
  const find = (x: number): number => {
    while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x] }
    return x
  }
  const union = (a: number, b: number) => {
    const ra = find(a), rb = find(b)
    if (ra === rb) return
    const A = regions[ra], B = regions[rb]
    A.area += B.area; A.L += B.L; A.a += B.a; A.b += B.b; A.r += B.r; A.g += B.g; A.bl += B.bl
    parent[rb] = ra
  }
  const colorDist = (ra: number, rb: number) => {
    const A = meanLab(regions[ra]), B = meanLab(regions[rb])
    return Math.hypot(A[0] - B[0], A[1] - B[1], A[2] - B[2])
  }
  // Adjacent pairs, with how much border they share.
  const shared = new Map<number, number>()
  const R = regions.length
  for (let i = 0; i < n; i++) {
    const a = region[i]
    if (a < 0) continue
    const x = i % w
    if (x < w - 1) { const b = region[i + 1]; if (b >= 0 && b !== a) bump(shared, a, b, R) }
    if (i + w < n) { const b = region[i + w]; if (b >= 0 && b !== a) bump(shared, a, b, R) }
  }
  const pairs = [...shared.entries()].map(([k, len]) => ({ a: Math.floor(k / R), b: k % R, len }))
  for (let pass = 0; pass < 6; pass++) {
    pairs.sort((p, q) => colorDist(find(p.a), find(p.b)) - colorDist(find(q.a), find(q.b)))
    let merged = 0
    for (const p of pairs) {
      const ra = find(p.a), rb = find(p.b)
      if (ra === rb) continue
      // Ink fills and blobs only merge with each other, so an eye never melts into dark hair.
      if ((regions[ra].kind === 1) !== (regions[rb].kind === 1)) continue
      // Tiny specks merge into anything they touch; real regions need close colors.
      const tiny = Math.min(regions[ra].area, regions[rb].area) < minPx * 0.25
      if (colorDist(ra, rb) < s.colorMerge || (tiny && colorDist(ra, rb) < s.colorMerge * 2.5)) {
        union(ra, rb)
        merged++
      }
    }
    if (!merged) break
  }
  for (let i = 0; i < n; i++) if (region[i] >= 0) region[i] = find(region[i])

  // ---- C. drop tiny / sliver regions
  const perim = new Float64Array(R)
  for (let i = 0; i < n; i++) {
    const r = region[i]
    if (r < 0) continue
    const x = i % w, y = (i - x) / w
    if (x === 0 || y === 0 || x === w - 1 || y === h - 1 ||
      region[i - 1] !== r || region[i + 1] !== r || region[i - w] !== r || region[i + w] !== r) perim[r]++
  }
  // How wide each region is: distance from its pixels to the nearest other region.
  const inner = new Uint8Array(n)
  for (let i = 0; i < n; i++) {
    const r = region[i]
    if (r < 0) continue
    const x = i % w, y = (i - x) / w
    if (x > 0 && y > 0 && x < w - 1 && y < h - 1 &&
      region[i - 1] === r && region[i + 1] === r && region[i - w] === r && region[i + w] === r) inner[i] = 1
  }
  const innerDist = distanceTransform(inner, w, h)
  const halfWidth = new Float64Array(R)
  for (let i = 0; i < n; i++) if (region[i] >= 0 && innerDist[i] + 1 > halfWidth[region[i]]) halfWidth[region[i]] = innerDist[i] + 1

  const keep = new Uint8Array(R)
  for (let r = 0; r < R; r++) {
    if (find(r) !== r) continue
    const A = regions[r]
    keep[r] = A.area >= minPx && A.area / Math.max(1, perim[r]) >= 2 ? 1 : 0
    if (A.kind === 1 && A.area >= minPx * 0.5) keep[r] = 1
    // Long, stroke-thin, dark strips are outline (sketchy drawings draw
    // outlines in a dark shade of the fill). Let the neighbors absorb them.
    if (keep[r] && A.kind === 0 && s.inkLab && sw > 0) {
      const hw = halfWidth[r]
      const L = meanLab(A)
      const outlineLike = Math.hypot(L[0] - s.inkLab[0], L[1] - s.inkLab[1], L[2] - s.inkLab[2]) < 25
      if (outlineLike && hw < 2 * Math.max(2, sw) && A.area > 6 * Math.PI * hw * hw) keep[r] = 0
    }
  }

  // ---- D. isolated line features
  const lineRegions: number[] = []
  if (sw > 0) {
    const cc = connectedComponents(lineInk, w, h, 0)
    const px: number[][] = Array.from({ length: cc.count }, () => [])
    for (let i = 0; i < n; i++) if (cc.ids[i] >= 0) px[cc.ids[i]].push(i)
    const d = Math.round(sw / 2 + 3)
    const dirs = [[1, 0], [0, 1], [1, 1], [1, -1]]
    const labelAt = (x: number, y: number) => {
      if (x < 0 || y < 0 || x >= w || y >= h) return -1
      const r = region[y * w + x]
      return r >= 0 && keep[r] ? r : -1
    }
    for (let c = 0; c < cc.count; c++) {
      const P = px[c]
      if (P.length < minPx * 0.3) continue
      let touches = false
      for (const i of P) if (fgDist[i] <= 1.5) { touches = true; break }
      if (touches) continue
      let same = 0, diff = 0
      for (let k = 0; k < P.length; k += 2) {
        const i = P[k], x = i % w, y = (i - x) / w
        for (const [dx, dy] of dirs) {
          const l1 = labelAt(x + dx * d, y + dy * d), l2 = labelAt(x - dx * d, y - dy * d)
          if (l1 < 0 || l2 < 0) continue
          if (l1 === l2) same++; else diff++
        }
      }
      if (same + diff === 0 || diff / (same + diff) > 0.4) continue
      const rid = newRegion(2)
      for (const i of P) addPixel(rid, i)
      lineRegions.push(rid)
    }
  }
  const keepAll = new Uint8Array(regions.length)
  keepAll.set(keep)
  for (const r of lineRegions) keepAll[r] = 1

  // ---- E. absorb everything else into the nearest kept region
  for (let i = 0; i < n; i++) {
    if (!fg[i]) region[i] = NONE
    else if (region[i] < 0 || !keepAll[region[i]]) region[i] = UNASSIGNED
  }
  nearestFill(region, fg, w, h)
  for (let pass = 0; pass < 2; pass++) majorityFilter(region, fg, w, h, (r) => regions[r].kind === 2)

  // ---- F. felt colors
  const finalIds = [...new Set(region.filter((r) => r >= 0))]
  const palette: RGB[] = []
  const paletteLab: number[][] = []
  const paletteKind: number[] = []
  const toPalette = new Map<number, number>()
  // Big regions claim palette slots first so small ones snap to them.
  const area = new Map<number, number>()
  for (let i = 0; i < n; i++) if (region[i] >= 0) area.set(region[i], (area.get(region[i]) ?? 0) + 1)
  finalIds.sort((p, q) => (area.get(q) ?? 0) - (area.get(p) ?? 0))
  for (const r of finalIds) {
    const A = regions[r]
    const L = meanLab(A)
    const isInk = A.kind === 2
    let idx = paletteLab.findIndex((P, j) => (paletteKind[j] === 2) === isInk && Math.hypot(P[0] - L[0], P[1] - L[1], P[2] - L[2]) < 8)
    if (idx < 0) {
      idx = palette.length
      palette.push([A.r / A.area, A.g / A.area, A.bl / A.area])
      paletteLab.push(L)
      paletteKind.push(A.kind)
    }
    toPalette.set(r, idx)
  }
  const labels = new Int32Array(n).fill(-1)
  const kinds = new Uint8Array(n)
  for (let i = 0; i < n; i++) {
    const r = region[i]
    if (r < 0) continue
    labels[i] = toPalette.get(r)!
    kinds[i] = regions[r].kind
  }
  if (palette.length === 0) {
    palette.push([128, 128, 128])
    for (let i = 0; i < n; i++) if (fg[i]) labels[i] = 0
  }

  // Body fabric = the felt color running along the silhouette edge the most.
  const band = 2.5 * Math.max(1, sw)
  const edgeCount = new Float64Array(palette.length)
  for (let i = 0; i < n; i++) if (labels[i] >= 0 && kinds[i] !== 2 && fgDist[i] <= band) edgeCount[labels[i]]++
  let bodyLabel = 0
  for (let c = 1; c < palette.length; c++) if (edgeCount[c] > edgeCount[bodyLabel]) bodyLabel = c
  const inkLabel = paletteKind.indexOf(2)

  return { labels, kinds, palette, bodyLabel, inkLabel }
}

function bump(m: Map<number, number>, a: number, b: number, R: number) {
  const k = a < b ? a * R + b : b * R + a
  m.set(k, (m.get(k) ?? 0) + 1)
}

function subsample(idx: number[], max: number): number[] {
  if (idx.length <= max) return idx
  const step = idx.length / max
  const out: number[] = []
  for (let k = 0; k < max; k++) out.push(idx[Math.floor(k * step)])
  return out
}

/** Plain k-means++ in Lab. Returns centers packed [L,a,b,...]. */
function kmeans(lab: Float32Array, idx: number[], k: number, rng: () => number): Float32Array {
  const m = idx.length
  if (m === 0) return new Float32Array([50, 0, 0])
  k = Math.max(1, Math.min(k, m))
  const pts = new Float32Array(m * 3)
  idx.forEach((p, j) => { pts[j * 3] = lab[p * 3]; pts[j * 3 + 1] = lab[p * 3 + 1]; pts[j * 3 + 2] = lab[p * 3 + 2] })
  const centers: number[] = []
  const first = Math.floor(rng() * m)
  centers.push(pts[first * 3], pts[first * 3 + 1], pts[first * 3 + 2])
  const d2 = new Float64Array(m).fill(Infinity)
  while (centers.length / 3 < k) {
    const c = centers.length / 3 - 1
    let sum = 0
    for (let j = 0; j < m; j++) {
      d2[j] = Math.min(d2[j], deltaE(pts, j, centers, c) ** 2)
      sum += d2[j]
    }
    if (sum === 0) break
    let r = rng() * sum, j = 0
    while (j < m - 1 && (r -= d2[j]) > 0) j++
    centers.push(pts[j * 3], pts[j * 3 + 1], pts[j * 3 + 2])
  }
  const K = centers.length / 3
  const counts = new Int32Array(K)
  for (let iter = 0; iter < 15; iter++) {
    const acc = new Float64Array(K * 3)
    counts.fill(0)
    for (let j = 0; j < m; j++) {
      let best = 0, bestD = Infinity
      for (let c = 0; c < K; c++) {
        const d = deltaE(pts, j, centers, c)
        if (d < bestD) { bestD = d; best = c }
      }
      counts[best]++
      acc[best * 3] += pts[j * 3]; acc[best * 3 + 1] += pts[j * 3 + 1]; acc[best * 3 + 2] += pts[j * 3 + 2]
    }
    for (let c = 0; c < K; c++) {
      if (!counts[c]) continue
      centers[c * 3] = acc[c * 3] / counts[c]
      centers[c * 3 + 1] = acc[c * 3 + 1] / counts[c]
      centers[c * 3 + 2] = acc[c * 3 + 2] / counts[c]
    }
  }
  const out: number[] = []
  for (let c = 0; c < K; c++) if (counts[c]) out.push(centers[c * 3], centers[c * 3 + 1], centers[c * 3 + 2])
  return new Float32Array(out)
}

/**
 * Gives every UNASSIGNED foreground pixel the region of its nearest assigned
 * pixel (Euclidean, via two-pass seed propagation). Unlike a BFS flood this
 * splits an outline down its middle instead of in blocky steps.
 */
function nearestFill(region: Int32Array, fg: Uint8Array, w: number, h: number) {
  const n = w * h
  const seed = new Int32Array(n).fill(-1)
  for (let i = 0; i < n; i++) if (region[i] >= 0) seed[i] = i
  const d2 = (i: number, s: number) => {
    const xi = i % w, yi = (i - xi) / w, xs = s % w, ys = (s - xs) / w
    return (xi - xs) ** 2 + (yi - ys) ** 2
  }
  const relax = (i: number, j: number) => {
    const s = seed[j]
    if (s < 0) return
    if (seed[i] < 0 || d2(i, s) < d2(i, seed[i])) seed[i] = s
  }
  for (let round = 0; round < 2; round++) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x
        if (!fg[i] || region[i] >= 0) continue
        if (x > 0) relax(i, i - 1)
        if (y > 0) {
          relax(i, i - w)
          if (x > 0) relax(i, i - w - 1)
          if (x < w - 1) relax(i, i - w + 1)
        }
      }
      for (let x = w - 1; x >= 0; x--) {
        const i = y * w + x
        if (fg[i] && region[i] < 0 && x < w - 1) relax(i, i + 1)
      }
    }
    for (let y = h - 1; y >= 0; y--) {
      for (let x = w - 1; x >= 0; x--) {
        const i = y * w + x
        if (!fg[i] || region[i] >= 0) continue
        if (x < w - 1) relax(i, i + 1)
        if (y < h - 1) {
          relax(i, i + w)
          if (x < w - 1) relax(i, i + w + 1)
          if (x > 0) relax(i, i + w - 1)
        }
      }
      for (let x = 0; x < w; x++) {
        const i = y * w + x
        if (fg[i] && region[i] < 0 && x > 0) relax(i, i - 1)
      }
    }
  }
  for (let i = 0; i < n; i++) {
    if (!fg[i] || region[i] >= 0) continue
    region[i] = seed[i] >= 0 ? region[seed[i]] : 0
  }
}

/** One 5x5 majority pass, smoothing stair-steps between regions. Protected regions are left alone. */
function majorityFilter(region: Int32Array, fg: Uint8Array, w: number, h: number, isProtected: (r: number) => boolean) {
  const out = region.slice()
  const counts = new Map<number, number>()
  for (let y = 2; y < h - 2; y++) {
    for (let x = 2; x < w - 2; x++) {
      const i = y * w + x
      const cur = region[i]
      if (!fg[i] || cur < 0 || isProtected(cur)) continue
      // Skip interior pixels quickly.
      if (region[i - 2] === cur && region[i + 2] === cur && region[i - 2 * w] === cur && region[i + 2 * w] === cur &&
        region[i - 2 * w - 2] === cur && region[i + 2 * w + 2] === cur && region[i - 2 * w + 2] === cur && region[i + 2 * w - 2] === cur) continue
      counts.clear()
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const r = region[i + dy * w + dx]
          if (r < 0 || isProtected(r)) continue
          counts.set(r, (counts.get(r) ?? 0) + 1)
        }
      }
      let best = cur, bestC = counts.get(cur) ?? 0
      for (const [r, c] of counts) if (c > bestC) { best = r; bestC = c }
      out[i] = best
    }
  }
  region.set(out)
}

/** Sets enclosed unset areas smaller than maxArea (e.g. an eye's highlight). */
function fillSmallHoles(mask: Uint8Array, w: number, h: number, maxArea: number): Uint8Array {
  const inv = new Uint8Array(mask.length)
  for (let i = 0; i < mask.length; i++) inv[i] = mask[i] ? 0 : 1
  const cc = connectedComponents(inv, w, h, 0)
  const touches = new Uint8Array(cc.count)
  for (let x = 0; x < w; x++) { mark(x); mark((h - 1) * w + x) }
  for (let y = 0; y < h; y++) { mark(y * w); mark(y * w + w - 1) }
  function mark(i: number) { if (cc.ids[i] >= 0) touches[cc.ids[i]] = 1 }
  const out = mask.slice()
  for (let i = 0; i < out.length; i++) {
    const c = cc.ids[i]
    if (c >= 0 && !touches[c] && cc.areas[c] < maxArea) out[i] = 1
  }
  return out
}
