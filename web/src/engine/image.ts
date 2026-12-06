// Pixel-level helpers. Everything here works on a plain RGBA struct so the
// engine runs the same in the browser, a Web Worker, or Node.

export interface RawImage {
  width: number
  height: number
  /** RGBA, 4 bytes per pixel, row-major. Same layout as canvas ImageData. */
  data: Uint8ClampedArray | Uint8Array
}

export type RGB = [number, number, number]

/** Area-average downscale so the longest side is at most maxDim. Alpha-weighted. */
export function downscale(img: RawImage, maxDim: number): RawImage {
  const { width: w, height: h, data } = img
  const s = Math.min(1, maxDim / Math.max(w, h))
  if (s === 1) return img
  const W = Math.max(1, Math.round(w * s))
  const H = Math.max(1, Math.round(h * s))
  const out = new Uint8ClampedArray(W * H * 4)
  for (let y = 0; y < H; y++) {
    const y0 = Math.floor((y * h) / H)
    const y1 = Math.max(y0 + 1, Math.floor(((y + 1) * h) / H))
    for (let x = 0; x < W; x++) {
      const x0 = Math.floor((x * w) / W)
      const x1 = Math.max(x0 + 1, Math.floor(((x + 1) * w) / W))
      let r = 0, g = 0, b = 0, a = 0, n = 0
      for (let yy = y0; yy < y1; yy++) {
        for (let xx = x0; xx < x1; xx++) {
          const i = (yy * w + xx) * 4
          const al = data[i + 3]
          r += data[i] * al
          g += data[i + 1] * al
          b += data[i + 2] * al
          a += al
          n++
        }
      }
      const o = (y * W + x) * 4
      if (a > 0) {
        out[o] = r / a
        out[o + 1] = g / a
        out[o + 2] = b / a
      }
      out[o + 3] = a / n
    }
  }
  return { width: W, height: H, data: out }
}

const LIN = new Float32Array(256)
for (let i = 0; i < 256; i++) {
  const c = i / 255
  LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)
}

function labF(t: number) {
  return t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116
}

/** sRGB (0-255) to CIELAB (D65). */
export function rgbToLab(r: number, g: number, b: number): RGB {
  const R = LIN[r | 0], G = LIN[g | 0], B = LIN[b | 0]
  const X = (0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047
  const Y = 0.2126 * R + 0.7152 * G + 0.0722 * B
  const Z = (0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883
  const fx = labF(X), fy = labF(Y), fz = labF(Z)
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)]
}

/** Lab for every pixel, packed as [L,a,b, L,a,b, ...]. */
export function imageToLab(img: RawImage): Float32Array {
  const n = img.width * img.height
  const out = new Float32Array(n * 3)
  const d = img.data
  for (let i = 0; i < n; i++) {
    const [L, a, b] = rgbToLab(d[i * 4], d[i * 4 + 1], d[i * 4 + 2])
    out[i * 3] = L
    out[i * 3 + 1] = a
    out[i * 3 + 2] = b
  }
  return out
}

export function deltaE(lab: ArrayLike<number>, i: number, ref: ArrayLike<number>, j = 0): number {
  const dl = lab[i * 3] - ref[j * 3]
  const da = lab[i * 3 + 1] - ref[j * 3 + 1]
  const db = lab[i * 3 + 2] - ref[j * 3 + 2]
  return Math.sqrt(dl * dl + da * da + db * db)
}

export function toHex([r, g, b]: RGB): string {
  return '#' + [r, g, b].map((v) => Math.round(Math.max(0, Math.min(255, v))).toString(16).padStart(2, '0')).join('')
}

/** Deterministic PRNG so the same image always gives the same pieces. */
export function mulberry32(seed: number) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function median(values: number[]): number {
  if (values.length === 0) return 0
  const s = [...values].sort((a, b) => a - b)
  return s[s.length >> 1]
}

const COLOR_NAMES: [string, RGB][] = [
  ['black', [25, 25, 25]],
  ['white', [250, 250, 250]],
  ['gray', [128, 128, 128]],
  ['light gray', [200, 200, 200]],
  ['dark brown', [85, 50, 35]],
  ['brown', [150, 100, 70]],
  ['tan', [205, 170, 135]],
  ['cream', [242, 228, 210]],
  ['red', [205, 40, 45]],
  ['pink', [235, 150, 185]],
  ['light pink', [250, 205, 215]],
  ['orange', [240, 140, 50]],
  ['peach', [240, 180, 145]],
  ['yellow', [245, 215, 70]],
  ['light yellow', [252, 245, 165]],
  ['green', [70, 155, 70]],
  ['light green', [170, 215, 140]],
  ['teal', [90, 200, 190]],
  ['blue', [55, 120, 210]],
  ['light blue', [140, 195, 240]],
  ['navy', [30, 40, 100]],
  ['purple', [140, 80, 180]],
  ['lavender', [200, 180, 230]],
]
const COLOR_NAME_LABS = COLOR_NAMES.map(([, c]) => rgbToLab(...c))

/** Closest everyday color name, for labels like "pink felt". */
export function colorName(rgb: RGB): string {
  const lab = rgbToLab(...rgb)
  let best = 0, bestD = Infinity
  COLOR_NAME_LABS.forEach((ref, i) => {
    const d = deltaE(lab, 0, ref, 0)
    if (d < bestD) { bestD = d; best = i }
  })
  return COLOR_NAMES[best][0]
}
