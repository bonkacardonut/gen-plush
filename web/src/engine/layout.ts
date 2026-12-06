// Arranges pieces on a sheet (shelf packing). Shared by SVG and PDF export.

import { bbox, centroid, type Pt } from './contour'
import type { Pattern, PatternPiece } from './pattern'

export interface PlacedPiece {
  piece: PatternPiece
  /** Add to piece coordinates to get sheet coordinates (mm). */
  dx: number
  dy: number
  /** Where the label goes, sheet mm. */
  label: Pt
  labelInside: boolean
}

export interface SheetLayout {
  widthMm: number
  heightMm: number
  /** Space reserved at the top for the title and scale check squares. */
  headerMm: number
  placed: PlacedPiece[]
}

export const SHEET_MARGIN = 10
const GAP = 8
const HEADER = 40
const FEATURE_LABEL_H = 15
const FEATURE_LABEL_W = 38

/** Width of the widest piece box, so callers can pick a sheet width that fits. */
export function widestPieceMm(pattern: Pattern): number {
  return Math.max(...pattern.pieces.map((p) => boxOf(p).w))
}

function boxOf(p: PatternPiece) {
  const b = bbox(p.cut)
  const isFeature = p.kind === 'feature'
  return {
    b,
    w: isFeature ? Math.max(b.w, FEATURE_LABEL_W) : b.w,
    h: b.h + (isFeature ? FEATURE_LABEL_H : 0),
  }
}

export function layoutSheet(pattern: Pattern, sheetWidthMm?: number): SheetLayout {
  const inner = Math.max(sheetWidthMm ?? 0, widestPieceMm(pattern) + 2 * SHEET_MARGIN, 120) - 2 * SHEET_MARGIN
  const items = pattern.pieces.map((p) => ({ p, ...boxOf(p) })).sort((a, b) => b.h - a.h)
  const placed: PlacedPiece[] = []
  let x = 0, y = 0, rowH = 0
  for (const it of items) {
    if (x > 0 && x + it.w > inner) {
      x = 0
      y += rowH + GAP
      rowH = 0
    }
    const ox = SHEET_MARGIN + x + (it.w - it.b.w) / 2
    const oy = SHEET_MARGIN + HEADER + y
    const dx = ox - it.b.minX
    const dy = oy - it.b.minY
    const inside = it.p.kind !== 'feature'
    const c = centroid(it.p.stitch)
    placed.push({
      piece: it.p,
      dx,
      dy,
      label: inside ? [c[0] + dx, c[1] + dy] : [SHEET_MARGIN + x + it.w / 2, oy + it.b.h + 4],
      labelInside: inside,
    })
    x += it.w + GAP
    rowH = Math.max(rowH, it.h)
  }
  return {
    widthMm: inner + 2 * SHEET_MARGIN,
    heightMm: SHEET_MARGIN + HEADER + y + rowH + SHEET_MARGIN,
    headerMm: HEADER,
    placed,
  }
}

/** Text lines printed on each piece. */
export function pieceLabelLines(p: PatternPiece, pattern: Pattern): string[] {
  if (p.kind === 'feature') {
    const lines = [`${p.number}. ${p.name}`, `Cut ${p.cutCount} - ${p.colorName} felt`]
    if (p.notes.some((n) => n.startsWith('widened'))) lines.push('widened to cut')
    if (p.notes.includes('extends into seam allowance')) lines.push('dashed = body edge')
    if (p.warnings.length) lines.push('! see notes')
    return lines
  }
  const sa = pattern.seamAllowanceMm
  return [
    `${p.number}`,
    p.name,
    `Cut ${p.cutCount} - ${p.colorName} ${p.material}`,
    sa > 0 ? `${formatLength(sa, pattern.unit)} seam allowance included` : 'No seam allowance',
  ]
}

export function formatLength(mm: number, unit: 'in' | 'cm'): string {
  if (unit === 'in') return `${+(mm / 25.4).toFixed(2)} in`
  return `${+(mm / 10).toFixed(1)} cm`
}

export function headerText(pattern: Pattern): string {
  const { widthMm, heightMm } = pattern.finished
  return `GenPlush pattern - finished size ${formatLength(widthMm, pattern.unit)} wide x ${formatLength(heightMm, pattern.unit)} tall`
}
