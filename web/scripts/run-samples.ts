// Runs the engine over every image in ../data and writes SVGs, PDFs, debug
// label maps and an index.html gallery to samples-out/.
//   npm run samples            (all images)
//   npm run samples -- hard    (only paths containing "hard")
import { readFileSync, writeFileSync, mkdirSync, readdirSync, statSync } from 'node:fs'
import { join, relative, basename, extname, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { PNG } from 'pngjs'
import jpeg from 'jpeg-js'
import {
  analyzeImage, buildPattern, patternSheetSVG, assembledSVG, renderLabels,
  type RawImage, type PatternOptions,
} from '../src/engine/index.ts'
import { bbox } from '../src/engine/contour.ts'
import { patternPDF } from '../src/engine/pdf.ts'

const here = dirname(fileURLToPath(import.meta.url))
const dataDir = join(here, '../../data')
const outDir = join(here, '../samples-out')
mkdirSync(outDir, { recursive: true })
const filter = process.argv[2] ?? ''

function walk(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const p = join(dir, name)
    return statSync(p).isDirectory() ? walk(p) : /\.(png|jpe?g)$/i.test(name) ? [p] : []
  })
}

function load(path: string): RawImage {
  const buf = readFileSync(path)
  if (/\.png$/i.test(path)) {
    const png = PNG.sync.read(buf)
    return { width: png.width, height: png.height, data: png.data }
  }
  const j = jpeg.decode(buf, { useTArray: true, formatAsRGBA: true })
  return { width: j.width, height: j.height, data: j.data }
}

function assertScale(label: string, stitchW: number, stitchH: number, opts: PatternOptions) {
  const target = opts.size * (opts.unit === 'in' ? 25.4 : 10)
  const got = opts.dimension === 'height' ? stitchH : stitchW
  if (Math.abs(got - target) > target * 0.002) throw new Error(`${label}: scale wrong, wanted ${target}mm got ${got}mm`)
}

const files = walk(dataDir).filter((p) => p.includes(filter)).sort()
const rows: string[] = []
let failures = 0
console.log('image'.padEnd(34), 'ms'.padStart(5), 'stroke', 'feat', 'pieces', 'warnings')
for (const file of files) {
  const rel = relative(dataDir, file)
  const slug = rel.replace(/[\\/]/g, '_').replace(extname(rel), '')
  try {
    const img = load(file)
    const a = analyzeImage(img)

    // Scale check in both unit systems and both dimensions.
    const checks: PatternOptions[] = [
      { size: 10, unit: 'in', dimension: 'height', seamAllowance: 0.25, excluded: [], groupRepeats: true, minFeltWidthMm: 3 },
      { size: 30, unit: 'cm', dimension: 'width', seamAllowance: 1, excluded: [], groupRepeats: true, minFeltWidthMm: 3 },
    ]
    for (const opts of checks) {
      const p = buildPattern(a, opts)
      const b = bbox(p.pieces[0].stitch)
      assertScale(rel, b.w, b.h, opts)
      const back = bbox(p.pieces[1].stitch)
      assertScale(rel + ' back', back.w, back.h, opts)
    }

    const pattern = buildPattern(a, checks[0])
    writeFileSync(join(outDir, `${slug}.sheet.svg`), patternSheetSVG(pattern))
    writeFileSync(join(outDir, `${slug}.front.svg`), assembledSVG(pattern, 'front'))
    writeFileSync(join(outDir, `${slug}.pdf`), Buffer.from(patternPDF(pattern, 'letter')))
    const dbg = renderLabels(a)
    const png = new PNG({ width: dbg.width, height: dbg.height })
    png.data = Buffer.from(dbg.data)
    writeFileSync(join(outDir, `${slug}.labels.png`), PNG.sync.write(png))

    const warnings = pattern.pieces.flatMap((p) => p.warnings).length
    const feats = pattern.pieces.filter((p) => p.kind === 'feature')
    console.log(
      rel.padEnd(34), String(a.timingsMs.total).padStart(5), a.strokeWidthPx.toFixed(1).padStart(6),
      String(a.features.length).padStart(4), String(pattern.pieces.length).padStart(6), String(warnings).padStart(8),
      feats.map((p) => `${p.number}:${p.colorName}x${p.cutCount}`).join(' '),
    )
    rows.push(`<tr><td>${rel}<br><small>${a.timingsMs.total} ms, stroke ${a.strokeWidthPx.toFixed(1)}px, ${pattern.pieces.length} pieces</small></td>
<td><img src="../../data/${rel}"></td><td><img src="${slug}.labels.png"></td><td><img src="${slug}.front.svg"></td><td><img class="sheet" src="${slug}.sheet.svg"></td></tr>`)
  } catch (e) {
    failures++
    console.error('FAIL', rel, e)
  }
}
writeFileSync(join(outDir, 'index.html'), `<!doctype html><meta charset="utf-8"><title>GenPlush samples</title>
<style>body{font-family:sans-serif}td{vertical-align:top;border-bottom:1px solid #ccc;padding:6px}img{width:220px;background:#eee}img.sheet{width:420px;background:#fff}</style>
<table><tr><th>file</th><th>input</th><th>labels</th><th>assembled</th><th>sheet</th></tr>${rows.join('\n')}</table>`)
console.log(`\n${files.length - failures}/${files.length} ok. Gallery: ${join(outDir, 'index.html')} (${basename(outDir)})`)
if (failures) process.exit(1)
