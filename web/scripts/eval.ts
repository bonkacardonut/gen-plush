// Scores the engine against hand-marked points in eval/expectations.json.
//
//   npm run eval                      score with default options
//   npm run eval -- --opts '{"colors":10}'
//   npm run eval -- --save            also save as eval/baseline.json
//   npm run eval -- --sweep           grid-search a few options, best first
//
// Metrics per image:
//   points  required points covered by a piece of the right color (dE < 20)
//   opt     optional points passed
//   dE      mean color error of the assembled front vs the source pixels
//   pieces  felt pieces (fewer is simpler to sew)
// Overlays (reconstruction + green/red points) go to samples-out/eval_*.png.
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { PNG } from 'pngjs'
import jpeg from 'jpeg-js'
import { analyzeImage, buildPattern, type Analysis, type AnalyzeOptions, type RawImage } from '../src/engine/index.ts'
import { downscale, rgbToLab, type RGB } from '../src/engine/image.ts'
import type { Pt } from '../src/engine/contour.ts'

const here = dirname(fileURLToPath(import.meta.url))
const root = join(here, '..')
const dataDir = join(root, '../data/test_images/2d')
const outDir = join(root, 'samples-out')
mkdirSync(outDir, { recursive: true })

interface Expect { name: string; at: [number, number]; optional?: boolean }
const expectations: Record<string, Expect[]> = JSON.parse(readFileSync(join(root, 'eval/expectations.json'), 'utf8'))
delete (expectations as Record<string, unknown>)._doc

const args = process.argv.slice(2)
const flag = (f: string) => args.includes(f)
const optsArg = args.includes('--opts') ? JSON.parse(args[args.indexOf('--opts') + 1]) : {}
const only = args.includes('--only') ? args[args.indexOf('--only') + 1] : ''

function load(path: string): RawImage {
  const buf = readFileSync(path)
  if (/\.png$/i.test(path)) {
    const png = PNG.sync.read(buf)
    return { width: png.width, height: png.height, data: png.data }
  }
  const j = jpeg.decode(buf, { useTArray: true, formatAsRGBA: true })
  return { width: j.width, height: j.height, data: j.data }
}

const images = Object.keys(expectations).filter((k) => k.includes(only)).map((k) => ({ key: k, img: load(join(dataDir, k)) }))

function dE(a: RGB, b: RGB) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
}

function sampleLab(img: RawImage, nx: number, ny: number): RGB {
  const cx = Math.round(nx * img.width), cy = Math.round(ny * img.height)
  const r = Math.max(1, Math.round(img.width / 300))
  const ch: number[][] = [[], [], []]
  for (let y = cy - r; y <= cy + r; y++) {
    for (let x = cx - r; x <= cx + r; x++) {
      if (x < 0 || y < 0 || x >= img.width || y >= img.height) continue
      const i = (y * img.width + x) * 4
      const lab = rgbToLab(img.data[i], img.data[i + 1], img.data[i + 2])
      for (let c = 0; c < 3; c++) ch[c].push(lab[c])
    }
  }
  return ch.map((v) => v.sort((a, b) => a - b)[v.length >> 1]) as RGB
}

/** Even-odd scanline fill of a polygon into an index buffer. */
function fillPolygon(buf: Int32Array, w: number, h: number, pts: Pt[], value: number) {
  let minY = Infinity, maxY = -Infinity
  for (const p of pts) { minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]) }
  const xs: number[] = []
  for (let y = Math.max(0, Math.ceil(minY)); y <= Math.min(h - 1, Math.floor(maxY)); y++) {
    xs.length = 0
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const [x1, y1] = pts[j], [x2, y2] = pts[i]
      if ((y1 <= y && y2 > y) || (y2 <= y && y1 > y)) xs.push(x1 + ((y - y1) / (y2 - y1)) * (x2 - x1))
    }
    xs.sort((a, b) => a - b)
    for (let k = 0; k + 1 < xs.length; k += 2) {
      for (let x = Math.max(0, Math.ceil(xs[k])); x <= Math.min(w - 1, Math.floor(xs[k + 1])); x++) buf[y * w + x] = value
    }
  }
}

/** Raster of the assembled front: -1 = outside, 0 = body, i+1 = feature i. */
function reconstruct(a: Analysis, dropped: Set<string>) {
  const buf = new Int32Array(a.width * a.height).fill(-1)
  fillPolygon(buf, a.width, a.height, a.body.contour, 0)
  a.features.forEach((f, i) => { if (!dropped.has(f.id)) fillPolygon(buf, a.width, a.height, f.contour, i + 1) })
  const colors: RGB[] = [a.body.color, ...a.features.map((f) => f.color)]
  return { buf, labs: colors.map((c) => rgbToLab(...c)), rgbs: colors }
}

interface ImageResult { key: string; pass: number; req: number; optPass: number; opt: number; meanDE: number; pieces: number; ms: number; failed: string[] }

function evaluate(key: string, img: RawImage, opts: Partial<AnalyzeOptions>, overlay: boolean): ImageResult {
  const a = analyzeImage(img, opts)
  // Score what a sewer would actually get: the default 10 in pattern, after
  // tiny pieces are dropped. "pieces" = felt pieces to cut (repeats grouped).
  const pattern = buildPattern(a)
  const { buf, labs, rgbs } = reconstruct(a, new Set(pattern.droppedTiny))
  const work = downscale(img, opts.maxDim ?? 800)
  let sum = 0, n = 0
  for (let i = 0; i < buf.length; i++) {
    if (buf[i] < 0) continue
    const src = rgbToLab(work.data[i * 4], work.data[i * 4 + 1], work.data[i * 4 + 2])
    sum += dE(src, labs[buf[i]])
    n++
  }
  const res: ImageResult = { key, pass: 0, req: 0, optPass: 0, opt: 0, meanDE: n ? sum / n : 99, pieces: pattern.pieces.length - 2, ms: a.timingsMs.total, failed: [] }
  const marks: { x: number; y: number; ok: boolean; optional: boolean }[] = []
  for (const e of expectations[key]) {
    const want = sampleLab(img, e.at[0], e.at[1])
    const px = Math.round(e.at[0] * a.width), py = Math.round(e.at[1] * a.height)
    // Pass if the piece at the point (or within 2px, for thin lines) matches.
    let ok = false
    for (const [dx, dy] of [[0, 0], [2, 0], [-2, 0], [0, 2], [0, -2]]) {
      const x = px + dx, y = py + dy
      if (x < 0 || y < 0 || x >= a.width || y >= a.height) continue
      const l = buf[y * a.width + x]
      if (l >= 0 && dE(labs[l], want) < 20) { ok = true; break }
    }
    if (e.optional) { res.opt++; if (ok) res.optPass++ } else { res.req++; if (ok) res.pass++ }
    if (!ok) res.failed.push(e.name + (e.optional ? '?' : ''))
    marks.push({ x: px, y: py, ok, optional: !!e.optional })
  }
  if (overlay) {
    const png = new PNG({ width: a.width, height: a.height })
    for (let i = 0; i < buf.length; i++) {
      const c = buf[i] >= 0 ? rgbs[buf[i]] : [255, 255, 255]
      png.data[i * 4] = c[0]; png.data[i * 4 + 1] = c[1]; png.data[i * 4 + 2] = c[2]; png.data[i * 4 + 3] = 255
    }
    for (const m of marks) {
      const col = m.ok ? [0, 200, 0] : m.optional ? [255, 170, 0] : [255, 0, 0]
      for (let dy = -5; dy <= 5; dy++) for (let dx = -5; dx <= 5; dx++) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) < 3) continue
        const x = m.x + dx, y = m.y + dy
        if (x < 0 || y < 0 || x >= a.width || y >= a.height) continue
        const i = (y * a.width + x) * 4
        png.data[i] = col[0]; png.data[i + 1] = col[1]; png.data[i + 2] = col[2]
      }
    }
    writeFileSync(join(outDir, `eval_${key.replace(/[/.]/g, '_')}.png`), PNG.sync.write(png))
  }
  return res
}

function summarize(results: ImageResult[]) {
  const req = results.reduce((s, r) => s + r.req, 0)
  const pass = results.reduce((s, r) => s + r.pass, 0)
  const opt = results.reduce((s, r) => s + r.opt, 0)
  const optPass = results.reduce((s, r) => s + r.optPass, 0)
  const meanDE = results.reduce((s, r) => s + r.meanDE, 0) / results.length
  const pieces = results.reduce((s, r) => s + r.pieces, 0)
  // Single number for sweeps: required points dominate, color error breaks ties.
  const score = pass / req + 0.25 * (optPass / Math.max(1, opt)) - meanDE / 200
  return { pass, req, optPass, opt, meanDE, pieces, score }
}

if (flag('--sweep')) {
  const grid: Partial<AnalyzeOptions>[] = []
  for (const colors of [8, 10, 12, 14]) for (const colorMerge of [8, 10, 12, 15]) for (const inkTolerance of [0.35, 0.45]) {
    grid.push({ ...optsArg, colors, colorMerge, inkTolerance })
  }
  const rows = grid.map((o) => ({ o, s: summarize(images.map((im) => evaluate(im.key, im.img, o, false))) }))
  rows.sort((a, b) => b.s.score - a.s.score)
  for (const { o, s } of rows.slice(0, 12)) {
    console.log(s.score.toFixed(3), `${s.pass}/${s.req}`, `opt ${s.optPass}/${s.opt}`, `dE ${s.meanDE.toFixed(1)}`, `pieces ${s.pieces}`, JSON.stringify(o))
  }
} else {
  const results = images.map((im) => evaluate(im.key, im.img, optsArg, true))
  const basePath = join(root, 'eval/baseline.json')
  const base: Record<string, ImageResult> = existsSync(basePath)
    ? Object.fromEntries((JSON.parse(readFileSync(basePath, 'utf8')).results as ImageResult[]).map((r) => [r.key, r]))
    : {}
  console.log('image'.padEnd(16), 'points', ' opt', '   dE', 'pieces', '   ms', ' failed')
  for (const r of results) {
    const b = base[r.key]
    const delta = b ? (r.pass - b.pass === 0 ? '' : ` (${r.pass - b.pass > 0 ? '+' : ''}${r.pass - b.pass})`) : ''
    console.log(
      r.key.padEnd(16), `${r.pass}/${r.req}${delta}`.padStart(6), `${r.optPass}/${r.opt}`.padStart(4),
      r.meanDE.toFixed(1).padStart(5), String(r.pieces).padStart(6), String(r.ms).padStart(5), ' ' + r.failed.join(', '),
    )
  }
  const s = summarize(results)
  const bs = Object.keys(base).length ? summarize(Object.values(base)) : null
  console.log(`\nrequired ${s.pass}/${s.req} (${((100 * s.pass) / s.req).toFixed(0)}%)  optional ${s.optPass}/${s.opt}  mean dE ${s.meanDE.toFixed(1)}  pieces ${s.pieces}  score ${s.score.toFixed(3)}`)
  if (bs) console.log(`baseline ${bs.pass}/${bs.req}  optional ${bs.optPass}/${bs.opt}  mean dE ${bs.meanDE.toFixed(1)}  pieces ${bs.pieces}  score ${bs.score.toFixed(3)}`)
  if (flag('--save')) {
    writeFileSync(basePath, JSON.stringify({ opts: optsArg, results }, null, 1))
    console.log('saved baseline')
  }
}
