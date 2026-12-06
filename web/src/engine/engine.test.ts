import { describe, expect, it } from 'vitest'
import { analyzeImage, buildPattern, offsetPolygon, patternSheetSVG, type RawImage } from './index'
import { bbox, polygonArea, type Pt } from './contour'
import { patternPDF } from './pdf'

/** White canvas with a colored disk, a dark outline ring and two dark eyes. */
function drawing(size = 400): RawImage {
  const data = new Uint8ClampedArray(size * size * 4).fill(255)
  const c = size / 2, R = size * 0.4
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4
      const d = Math.hypot(x - c, y - c)
      const eye = Math.hypot(x - (c - 50), y - (c - 30)) < 14 || Math.hypot(x - (c + 50), y - (c - 30)) < 14
      let rgb: number[] | null = null
      if (d < R - 6) rgb = eye ? [30, 20, 20] : y > c + R * 0.55 ? [120, 180, 230] : [240, 180, 200]
      else if (d < R) rgb = [30, 20, 20]
      if (rgb) { data[i] = rgb[0]; data[i + 1] = rgb[1]; data[i + 2] = rgb[2] }
    }
  }
  return { width: size, height: size, data }
}

describe('engine', () => {
  const a = analyzeImage(drawing())

  it('finds the silhouette', () => {
    const area = Math.abs(polygonArea(a.body.contour))
    expect(area).toBeGreaterThan(Math.PI * 160 * 160 * 0.95)
    expect(area).toBeLessThan(Math.PI * 160 * 160 * 1.05)
    expect(a.strokeWidthPx).toBeGreaterThan(3)
  })

  it('pulls the eyes out as one repeated felt piece', () => {
    const p = buildPattern(a)
    const eyes = p.pieces.filter((x) => x.featureKind === 'ink-blob')
    expect(eyes).toHaveLength(1)
    expect(eyes[0].cutCount).toBe(2)
    expect(eyes[0].instances).toHaveLength(2)
  })

  it('extends felt that touches the outline into the seam allowance', () => {
    const p = buildPattern(a, { size: 20, unit: 'cm', seamAllowance: 1, extendIntoSeam: true })
    const patch = p.pieces.find((x) => x.featureKind === 'region')!
    expect(patch.notes).toContain('extends into seam allowance')
    expect(bbox(patch.cut).maxY).toBeGreaterThan(bbox(patch.stitch).maxY + 0.5)
    const eye = p.pieces.find((x) => x.featureKind === 'ink-blob')!
    expect(eye.cut).toBe(eye.stitch)
  })

  it('widens thin felt and drops tiny pieces but never eyes', () => {
    const wide = buildPattern(a, { minFeltWidthMm: 60 })
    const eye = wide.pieces.find((x) => x.featureKind === 'ink-blob')!
    expect(eye.notes.some((n) => n.startsWith('widened'))).toBe(true)
    const tiny = buildPattern(a, { minPieceAreaMm2: 1e6 })
    expect(tiny.pieces.some((x) => x.featureKind === 'region')).toBe(false)
    expect(tiny.pieces.some((x) => x.featureKind === 'ink-blob')).toBe(true)
    expect(tiny.droppedTiny.length).toBeGreaterThan(0)
  })

  it('scales to the requested size in both units', () => {
    for (const [size, unit, mm] of [[10, 'in', 254], [30, 'cm', 300]] as const) {
      const p = buildPattern(a, { size, unit, dimension: 'height' })
      expect(bbox(p.pieces[0].stitch).h).toBeCloseTo(mm, 3)
    }
  })

  it('mirrors the back and adds seam allowance to body pieces', () => {
    const p = buildPattern(a, { size: 10, unit: 'cm', seamAllowance: 1 })
    const [front, back] = p.pieces
    expect(bbox(front.cut).w).toBeCloseTo(bbox(front.stitch).w + 20, 0)
    expect(bbox(back.stitch).w).toBeCloseTo(bbox(front.stitch).w, 5)
  })

  it('excludes pieces by id', () => {
    const p = buildPattern(a, { excluded: a.features.map((f) => f.id) })
    expect(p.pieces).toHaveLength(2)
  })

  it('exports SVG in real millimetres and a PDF', () => {
    const p = buildPattern(a)
    expect(patternSheetSVG(p)).toMatch(/width="[\d.]+mm"/)
    expect(patternPDF(p, 'a4').byteLength).toBeGreaterThan(1000)
  })
})

describe('offsetPolygon', () => {
  it('grows a square by the seam allowance', () => {
    const sq: Pt[] = [[0, 0], [100, 0], [100, 100], [0, 100]]
    const b = bbox(offsetPolygon(sq, 6))
    expect(b.w).toBeCloseTo(112, 1)
    expect(b.minX).toBeCloseTo(-6, 1)
  })
})
