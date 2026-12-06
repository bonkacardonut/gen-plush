// Binary-mask utilities: connected components, Euclidean distance transform,
// hole filling, morphological opening. Masks are Uint8Array with 1 = set.

const INF = 1e20

function edt1d(f: Float64Array, n: number, d: Float64Array, v: Int32Array, z: Float64Array) {
  let k = 0
  v[0] = 0
  z[0] = -INF
  z[1] = INF
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])
    while (s <= z[k]) {
      k--
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])
    }
    k++
    v[k] = q
    z[k] = s
    z[k + 1] = INF
  }
  k = 0
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++
    d[q] = (q - v[k]) * (q - v[k]) + f[v[k]]
  }
}

/**
 * Euclidean distance from every set pixel to the nearest unset pixel
 * (Felzenszwalb & Huttenlocher). Pixels outside the image count as unset,
 * so a shape touching the border still gets finite distances. Pass
 * outsideSet = true to treat the outside as set instead.
 */
export function distanceTransform(mask: Uint8Array, w: number, h: number, outsideSet = false): Float32Array {
  // Pad by one unset pixel on every side.
  const W = w + 2, H = h + 2
  const g = new Float64Array(W * H)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const inImage = x > 0 && y > 0 && x <= w && y <= h
      const set = inImage ? mask[(y - 1) * w + (x - 1)] : outsideSet
      g[y * W + x] = set ? INF : 0
    }
  }
  const n = Math.max(W, H)
  const f = new Float64Array(n), d = new Float64Array(n), z = new Float64Array(n + 1)
  const v = new Int32Array(n)
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) f[y] = g[y * W + x]
    edt1d(f, H, d, v, z)
    for (let y = 0; y < H; y++) g[y * W + x] = d[y]
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) f[x] = g[y * W + x]
    edt1d(f, W, d, v, z)
    for (let x = 0; x < W; x++) g[y * W + x] = d[x]
  }
  const out = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) out[y * w + x] = Math.sqrt(g[(y + 1) * W + (x + 1)])
  }
  return out
}

export interface Components {
  /** Component id per pixel, -1 where skipped. */
  ids: Int32Array
  count: number
  areas: number[]
  /** The value (label) each component was made of. */
  values: number[]
}

/** 4-connected components of equal values. Pixels equal to `skip` are ignored. */
export function connectedComponents(values: ArrayLike<number>, w: number, h: number, skip = 0): Components {
  const n = w * h
  const ids = new Int32Array(n).fill(-1)
  const stack = new Int32Array(n)
  const areas: number[] = []
  const vals: number[] = []
  let count = 0
  for (let start = 0; start < n; start++) {
    if (ids[start] !== -1 || values[start] === skip) continue
    const val = values[start]
    let sp = 0, area = 0
    stack[sp++] = start
    ids[start] = count
    while (sp > 0) {
      const i = stack[--sp]
      area++
      const x = i % w, y = (i - x) / w
      if (x > 0 && ids[i - 1] === -1 && values[i - 1] === val) { ids[i - 1] = count; stack[sp++] = i - 1 }
      if (x < w - 1 && ids[i + 1] === -1 && values[i + 1] === val) { ids[i + 1] = count; stack[sp++] = i + 1 }
      if (y > 0 && ids[i - w] === -1 && values[i - w] === val) { ids[i - w] = count; stack[sp++] = i - w }
      if (y < h - 1 && ids[i + w] === -1 && values[i + w] === val) { ids[i + w] = count; stack[sp++] = i + w }
    }
    areas.push(area)
    vals.push(val)
    count++
  }
  return { ids, count, areas, values: vals }
}

export function keepLargest(mask: Uint8Array, w: number, h: number): Uint8Array {
  const cc = connectedComponents(mask, w, h, 0)
  if (cc.count === 0) return mask
  let best = 0
  for (let c = 1; c < cc.count; c++) if (cc.areas[c] > cc.areas[best]) best = c
  const out = new Uint8Array(w * h)
  for (let i = 0; i < out.length; i++) if (cc.ids[i] === best) out[i] = 1
  return out
}

/** Sets every unset pixel that can't reach the image border through unset pixels. */
export function fillHoles(mask: Uint8Array, w: number, h: number): Uint8Array {
  const n = w * h
  const outside = new Uint8Array(n)
  const stack = new Int32Array(n)
  let sp = 0
  const push = (i: number) => {
    if (!mask[i] && !outside[i]) { outside[i] = 1; stack[sp++] = i }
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
  const out = new Uint8Array(n)
  for (let i = 0; i < n; i++) out[i] = outside[i] ? 0 : 1
  return out
}

/** Morphological opening with a disk of radius r: removes parts thinner than ~2r. */
export function openMask(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  if (r < 0.5) return mask
  const d = distanceTransform(mask, w, h)
  const eroded = new Uint8Array(w * h)
  for (let i = 0; i < eroded.length; i++) eroded[i] = d[i] > r ? 1 : 0
  // Distance from each pixel to the nearest eroded pixel.
  const notEroded = new Uint8Array(w * h)
  for (let i = 0; i < eroded.length; i++) notEroded[i] = eroded[i] ? 0 : 1
  const d2 = distanceTransform(notEroded, w, h)
  const out = new Uint8Array(w * h)
  for (let i = 0; i < out.length; i++) out[i] = mask[i] && (eroded[i] || d2[i] <= r + 0.5) ? 1 : 0
  return out
}
