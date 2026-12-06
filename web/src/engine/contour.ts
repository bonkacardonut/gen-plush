// Contour tracing (marching squares) and polyline cleanup.

/** [x, y]. Pixel units inside analysis, millimetres inside a Pattern. */
export type Pt = [number, number]

export interface BBox {
  minX: number
  minY: number
  maxX: number
  maxY: number
  w: number
  h: number
}

/**
 * Traces every boundary of a binary mask and returns the loop enclosing the
 * largest area (the outer outline). Points sit on pixel-center coordinates
 * offset by +-0.5, so a mask's contour hugs its pixels.
 */
export function traceOuterContour(mask: Uint8Array, w: number, h: number): Pt[] {
  const W = w + 2, H = h + 2
  const P = new Uint8Array(W * H)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) P[(y + 1) * W + x + 1] = mask[y * w + x]

  const nKeys = W * H * 2
  const adjA = new Int32Array(nKeys).fill(-1)
  const adjB = new Int32Array(nKeys).fill(-1)
  const link = (a: number, b: number) => {
    if (adjA[a] === -1) adjA[a] = b; else adjB[a] = b
    if (adjA[b] === -1) adjA[b] = a; else adjB[b] = a
  }

  for (let y = 0; y < H - 1; y++) {
    for (let x = 0; x < W - 1; x++) {
      const tl = P[y * W + x], tr = P[y * W + x + 1]
      const br = P[(y + 1) * W + x + 1], bl = P[(y + 1) * W + x]
      const c = (tl << 3) | (tr << 2) | (br << 1) | bl
      if (c === 0 || c === 15) continue
      const top = (y * W + x) * 2
      const bottom = ((y + 1) * W + x) * 2
      const left = (y * W + x) * 2 + 1
      const right = (y * W + x + 1) * 2 + 1
      switch (c) {
        case 1: case 14: link(left, bottom); break
        case 2: case 13: link(bottom, right); break
        case 3: case 12: link(left, right); break
        case 4: case 11: link(top, right); break
        case 6: case 9: link(top, bottom); break
        case 7: case 8: link(top, left); break
        case 5: link(top, right); link(left, bottom); break
        case 10: link(top, left); link(bottom, right); break
      }
    }
  }

  const keyPt = (k: number): Pt => {
    const idx = k >> 1
    const x = idx % W, y = (idx - x) / W
    return k & 1 ? [x - 1, y + 0.5 - 1] : [x + 0.5 - 1, y - 1]
  }

  const visited = new Uint8Array(nKeys)
  let best: Pt[] = []
  let bestArea = 0
  for (let start = 0; start < nKeys; start++) {
    if (adjA[start] === -1 || visited[start]) continue
    const loop: Pt[] = []
    let prev = -1, cur = start
    do {
      visited[cur] = 1
      loop.push(keyPt(cur))
      const next = adjA[cur] !== prev ? adjA[cur] : adjB[cur]
      prev = cur
      cur = next
    } while (cur !== start && cur !== -1)
    const area = Math.abs(polygonArea(loop))
    if (area > bestArea) { bestArea = area; best = loop }
  }
  return best
}

/** Moving-average smoothing on a closed loop. */
export function smoothClosed(pts: Pt[], radius: number, passes = 2): Pt[] {
  const n = pts.length
  if (n < 5 || radius < 1) return pts
  let cur = pts
  for (let p = 0; p < passes; p++) {
    const next: Pt[] = new Array(n)
    for (let i = 0; i < n; i++) {
      let sx = 0, sy = 0
      for (let k = -radius; k <= radius; k++) {
        const q = cur[(i + k + n) % n]
        sx += q[0]
        sy += q[1]
      }
      const m = 2 * radius + 1
      next[i] = [sx / m, sy / m]
    }
    cur = next
  }
  return cur
}

function perpDist(p: Pt, a: Pt, b: Pt) {
  const dx = b[0] - a[0], dy = b[1] - a[1]
  const len = Math.hypot(dx, dy)
  if (len === 0) return Math.hypot(p[0] - a[0], p[1] - a[1])
  return Math.abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / len
}

function rdp(pts: Pt[], eps: number): Pt[] {
  if (pts.length < 3) return pts
  const keep = new Uint8Array(pts.length)
  keep[0] = keep[pts.length - 1] = 1
  const stack: [number, number][] = [[0, pts.length - 1]]
  while (stack.length) {
    const [s, e] = stack.pop()!
    let maxD = 0, idx = -1
    for (let i = s + 1; i < e; i++) {
      const d = perpDist(pts[i], pts[s], pts[e])
      if (d > maxD) { maxD = d; idx = i }
    }
    if (maxD > eps && idx !== -1) {
      keep[idx] = 1
      stack.push([s, idx], [idx, e])
    }
  }
  return pts.filter((_, i) => keep[i])
}

/** Ramer-Douglas-Peucker on a closed loop. */
export function simplifyClosed(pts: Pt[], eps: number): Pt[] {
  if (pts.length < 8) return pts
  let far = 0, farD = 0
  for (let i = 1; i < pts.length; i++) {
    const d = Math.hypot(pts[i][0] - pts[0][0], pts[i][1] - pts[0][1])
    if (d > farD) { farD = d; far = i }
  }
  const a = rdp(pts.slice(0, far + 1), eps)
  const b = rdp([...pts.slice(far), pts[0]], eps)
  return [...a.slice(0, -1), ...b.slice(0, -1)]
}

/** Signed shoelace area. */
export function polygonArea(pts: Pt[]): number {
  let s = 0
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    s += (pts[j][0] + pts[i][0]) * (pts[j][1] - pts[i][1])
  }
  return s / 2
}

export function bbox(pts: Pt[]): BBox {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity
  for (const [x, y] of pts) {
    if (x < minX) minX = x
    if (y < minY) minY = y
    if (x > maxX) maxX = x
    if (y > maxY) maxY = y
  }
  return { minX, minY, maxX, maxY, w: maxX - minX, h: maxY - minY }
}

export function centroid(pts: Pt[]): Pt {
  const A = polygonArea(pts)
  if (Math.abs(A) < 1e-9) {
    const b = bbox(pts)
    return [b.minX + b.w / 2, b.minY + b.h / 2]
  }
  let cx = 0, cy = 0
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const f = pts[j][0] * pts[i][1] - pts[i][0] * pts[j][1]
    cx += (pts[j][0] + pts[i][0]) * f
    cy += (pts[j][1] + pts[i][1]) * f
  }
  return [cx / (6 * A), cy / (6 * A)]
}

export function perimeter(pts: Pt[]): number {
  let s = 0
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) s += Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
  return s
}

/** Smooth then simplify: the standard cleanup for a traced pixel outline. */
export function cleanContour(pts: Pt[], smoothRadius: number, eps = 0.5, passes = 2): Pt[] {
  return simplifyClosed(smoothClosed(pts, smoothRadius, passes), eps)
}
