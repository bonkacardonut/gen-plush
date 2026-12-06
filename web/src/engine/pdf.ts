// Printable PDF: the pattern sheet tiled across Letter/A4 pages at true scale.
// Each page shows one tile; borders meet exactly, so trim one side and tape.

import { jsPDF } from 'jspdf'
import { centroid, type Pt } from './contour'
import { headerText, layoutSheet, pieceLabelLines, widestPieceMm, SHEET_MARGIN } from './layout'
import type { Pattern } from './pattern'

export type Paper = 'letter' | 'a4'
export const PAPER_MM: Record<Paper, [number, number]> = { letter: [215.9, 279.4], a4: [210, 297] }
const PAGE_MARGIN = 10
const PT_PER_MM = 72 / 25.4

export interface TileInfo { cols: number; rows: number; pages: number }

function tiling(pattern: Pattern, paper: Paper) {
  const [pw, ph] = PAPER_MM[paper]
  const tw = pw - 2 * PAGE_MARGIN
  const th = ph - 2 * PAGE_MARGIN
  const cols0 = Math.max(1, Math.ceil((widestPieceMm(pattern) + 2 * SHEET_MARGIN) / tw))
  const layout = layoutSheet(pattern, cols0 * tw)
  const cols = Math.ceil(layout.widthMm / tw - 1e-6)
  const rows = Math.ceil(layout.heightMm / th - 1e-6)
  return { pw, ph, tw, th, layout, cols, rows }
}

export function pdfTileInfo(pattern: Pattern, paper: Paper): TileInfo {
  const t = tiling(pattern, paper)
  return { cols: t.cols, rows: t.rows, pages: t.cols * t.rows }
}

const pageName = (r: number, c: number) => `${String.fromCharCode(65 + r)}${c + 1}`

/** Returns the PDF bytes. In the browser wrap in a Blob to download. */
export function patternPDF(pattern: Pattern, paper: Paper = 'letter'): ArrayBuffer {
  const { pw, ph, tw, th, layout, cols, rows } = tiling(pattern, paper)
  const doc = new jsPDF({ unit: 'mm', format: paper })
  const m = PAGE_MARGIN

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (r > 0 || c > 0) doc.addPage()
      doc.saveGraphicsState()
      doc.rect(m, m, tw, th, null)
      doc.clip()
      doc.discardPath()
      drawSheet(doc, pattern, layout, m - c * tw, m - r * th)
      doc.restoreGraphicsState()

      // Tile border + alignment info, outside the clip.
      doc.setLineDashPattern([], 0)
      doc.setDrawColor(170)
      doc.setLineWidth(0.2)
      doc.rect(m, m, tw, th, 'S')
      doc.setTextColor(100)
      doc.setFont('helvetica', 'normal')
      doc.setFontSize(8)
      doc.text(`Page ${pageName(r, c)}  (${r * cols + c + 1} of ${rows * cols}, ${rows} row${rows > 1 ? 's' : ''} x ${cols} col${cols > 1 ? 's' : ''})  - print at 100%`, m, ph - 4)
      if (c > 0) doc.text(`< ${pageName(r, c - 1)}`, 2, ph / 2)
      if (c < cols - 1) doc.text(`${pageName(r, c + 1)} >`, pw - 2, ph / 2, { align: 'right' })
      if (r > 0) doc.text(`^ ${pageName(r - 1, c)}`, pw / 2, 6, { align: 'center' })
      if (r < rows - 1) doc.text(`v ${pageName(r + 1, c)}`, pw / 2, ph - 4, { align: 'center' })
      doc.setTextColor(0)
    }
  }
  return doc.output('arraybuffer')
}

function poly(doc: jsPDF, pts: Pt[], ox: number, oy: number, style: 'S' | 'FD' | 'F') {
  if (pts.length < 2) return
  const [x0, y0] = pts[0]
  const deltas: number[][] = []
  for (let i = 1; i < pts.length; i++) deltas.push([pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]])
  doc.lines(deltas, x0 + ox, y0 + oy, [1, 1], style, true)
}

const hexRgb = (hex: string): [number, number, number] => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as [number, number, number]
const tint = (hex: string, t: number) => hexRgb(hex).map((v) => Math.round(v + (255 - v) * t)) as [number, number, number]

function drawSheet(doc: jsPDF, pattern: Pattern, layout: ReturnType<typeof layoutSheet>, ox: number, oy: number) {
  const font = (mm: number, bold = false) => {
    doc.setFont('helvetica', bold ? 'bold' : 'normal')
    doc.setFontSize(mm * PT_PER_MM)
  }
  // Header + check squares (same positions as the SVG sheet).
  doc.setTextColor(0)
  font(5, true)
  doc.text(headerText(pattern), 10 + ox, 16 + oy)
  font(3)
  doc.text('Print at 100% (no "fit to page"). Check the squares before cutting.', 10 + ox, 22 + oy)
  doc.setDrawColor(0)
  doc.setLineWidth(0.3)
  doc.setLineDashPattern([], 0)
  doc.rect(10 + ox, 26 + oy, 25.4, 25.4, 'S')
  doc.rect(42 + ox, 26 + oy, 20, 20, 'S')
  font(3.5)
  doc.text('1 in', 22.7 + ox, 40 + oy, { align: 'center' })
  doc.text('2 cm', 52 + ox, 37 + oy, { align: 'center' })
  font(3)
  doc.text('Solid line: cut. Dashed line: sew. Dotted: felt placement.', 70 + ox, 31 + oy)

  for (const pl of layout.placed) {
    const p = pl.piece
    const px = ox + pl.dx, py = oy + pl.dy
    doc.setDrawColor(0)
    doc.setLineDashPattern([], 0)
    if (p.kind === 'feature') {
      doc.setFillColor(...tint(p.hex, 0.6))
      doc.setLineWidth(0.35)
      poly(doc, p.cut, px, py, 'FD')
      if (p.cut !== p.stitch) {
        doc.setLineWidth(0.25)
        doc.setLineDashPattern([1.5, 1], 0)
        poly(doc, p.stitch, px, py, 'S')
        doc.setLineDashPattern([], 0)
      }
    } else {
      doc.setFillColor(...tint(p.hex, 0.85))
      doc.setLineWidth(0.4)
      poly(doc, p.cut, px, py, 'FD')
      if (pattern.seamAllowanceMm > 0) {
        doc.setLineWidth(0.3)
        doc.setLineDashPattern([2, 1.5], 0)
        poly(doc, p.stitch, px, py, 'S')
      }
      if (p.kind === 'body-front') {
        doc.setDrawColor(110)
        doc.setLineWidth(0.25)
        doc.setLineDashPattern([0.4, 0.9], 0)
        doc.setTextColor(110)
        font(2.8)
        for (const fp of pattern.pieces) {
          if (fp.kind !== 'feature') continue
          for (const inst of fp.instances) {
            poly(doc, inst, px, py, 'S')
            const [cx, cy] = centroid(inst)
            doc.text(String(fp.number), cx + px, cy + py + 1, { align: 'center' })
          }
        }
        doc.setTextColor(0)
      }
    }
    doc.setLineDashPattern([], 0)
    const lines = pieceLabelLines(p, pattern)
    const [lx, ly] = [pl.label[0] + ox, pl.label[1] + oy]
    if (pl.labelInside) {
      font(10, true)
      doc.text(lines[0], lx, ly - 4, { align: 'center' })
      lines.slice(1).forEach((l, i) => {
        font(i === 0 ? 4 : 3.2)
        doc.text(l, lx, ly + 3 + i * 4.5, { align: 'center' })
      })
    } else {
      lines.forEach((l, i) => {
        font(i === 0 ? 3.2 : 2.8, i === 0)
        if (l.startsWith('!')) doc.setTextColor(200, 0, 0)
        doc.text(l, lx, ly + i * 3.6, { align: 'center' })
        doc.setTextColor(0)
      })
    }
  }
}
