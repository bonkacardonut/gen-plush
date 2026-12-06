// SVG output: a true-scale pattern sheet and an assembled preview.

import { centroid, type Pt } from './contour'
import { headerText, layoutSheet, pieceLabelLines } from './layout'
import type { Pattern } from './pattern'

const f = (n: number) => +n.toFixed(2)

export function pathD(pts: Pt[], dx = 0, dy = 0): string {
  if (pts.length === 0) return ''
  return 'M' + pts.map(([x, y]) => `${f(x + dx)} ${f(y + dy)}`).join('L') + 'Z'
}

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

/**
 * Printable pattern sheet. Units are real millimetres (width="...mm"), so
 * printing at 100% gives true size. Includes 1 in and 2 cm check squares.
 */
export function patternSheetSVG(pattern: Pattern, sheetWidthMm?: number): string {
  const L = layoutSheet(pattern, sheetWidthMm)
  const out: string[] = []
  out.push(`<svg xmlns="http://www.w3.org/2000/svg" width="${f(L.widthMm)}mm" height="${f(L.heightMm)}mm" viewBox="0 0 ${f(L.widthMm)} ${f(L.heightMm)}" font-family="Helvetica, Arial, sans-serif">`)
  out.push(`<rect width="100%" height="100%" fill="#fff"/>`)

  // Header + scale check squares
  out.push(`<text x="10" y="16" font-size="5" font-weight="bold">${esc(headerText(pattern))}</text>`)
  out.push(`<text x="10" y="22" font-size="3">Print at 100% (no "fit to page"). Check the squares before cutting.</text>`)
  out.push(`<rect x="10" y="26" width="25.4" height="25.4" fill="none" stroke="#000" stroke-width="0.3"/>`)
  out.push(`<text x="22.7" y="40" font-size="3.5" text-anchor="middle">1 in</text>`)
  out.push(`<rect x="42" y="26" width="20" height="20" fill="none" stroke="#000" stroke-width="0.3"/>`)
  out.push(`<text x="52" y="37" font-size="3.5" text-anchor="middle">2 cm</text>`)
  out.push(`<text x="70" y="31" font-size="3">Solid line: cut. Dashed line: sew. Dotted: felt placement.</text>`)

  for (const pl of L.placed) {
    const p = pl.piece
    const isBody = p.kind !== 'feature'
    out.push(`<g data-piece="${p.id}">`)
    if (isBody) {
      out.push(`<path d="${pathD(p.cut, pl.dx, pl.dy)}" fill="${p.hex}" fill-opacity="0.15" stroke="#000" stroke-width="0.4"/>`)
      if (pattern.seamAllowanceMm > 0) {
        out.push(`<path d="${pathD(p.stitch, pl.dx, pl.dy)}" fill="none" stroke="#000" stroke-width="0.3" stroke-dasharray="2 1.5"/>`)
      }
      if (p.kind === 'body-front') {
        for (const fp of pattern.pieces) {
          if (fp.kind !== 'feature') continue
          for (const inst of fp.instances) {
            out.push(`<path d="${pathD(inst, pl.dx, pl.dy)}" fill="none" stroke="#666" stroke-width="0.25" stroke-dasharray="0.4 0.9" stroke-linecap="round"/>`)
            const [cx, cy] = centroid(inst)
            out.push(`<text x="${f(cx + pl.dx)}" y="${f(cy + pl.dy + 1)}" font-size="2.8" fill="#666" text-anchor="middle">${fp.number}</text>`)
          }
        }
      }
    } else {
      out.push(`<path d="${pathD(p.cut, pl.dx, pl.dy)}" fill="${p.hex}" fill-opacity="0.35" stroke="#000" stroke-width="0.35"/>`)
      // Felt that tucks into the seam: show where the body edge will be.
      if (p.cut !== p.stitch) out.push(`<path d="${pathD(p.stitch, pl.dx, pl.dy)}" fill="none" stroke="#000" stroke-width="0.25" stroke-dasharray="1.5 1"/>`)
    }
    out.push(labelSVG(pieceLabelLines(p, pattern), pl.label, pl.labelInside))
    out.push(`</g>`)
  }
  out.push(`</svg>`)
  return out.join('\n')
}

function labelSVG(lines: string[], [x, y]: Pt, inside: boolean): string {
  const parts: string[] = []
  if (inside) {
    // Big number then smaller lines, centered on the piece.
    parts.push(`<text x="${f(x)}" y="${f(y - 4)}" font-size="10" font-weight="bold" text-anchor="middle">${esc(lines[0])}</text>`)
    lines.slice(1).forEach((l, i) => {
      parts.push(`<text x="${f(x)}" y="${f(y + 3 + i * 4.5)}" font-size="${i === 0 ? 4 : 3.2}" text-anchor="middle">${esc(l)}</text>`)
    })
  } else {
    lines.forEach((l, i) => {
      const warn = l.startsWith('!')
      parts.push(`<text x="${f(x)}" y="${f(y + i * 3.6)}" font-size="${i === 0 ? 3.2 : 2.8}"${i === 0 ? ' font-weight="bold"' : ''}${warn ? ' fill="#c00"' : ''} text-anchor="middle">${esc(l)}</text>`)
    })
  }
  return parts.join('')
}

/** What the finished plushie looks like: body filled, felt pieces stacked on top. */
export function assembledSVG(pattern: Pattern, side: 'front' | 'back' = 'front', showNumbers = true): string {
  const body = pattern.pieces.find((p) => p.kind === (side === 'front' ? 'body-front' : 'body-back'))!
  const { widthMm: w, heightMm: h } = pattern.finished
  const pad = Math.max(w, h) * 0.05
  const fs = Math.max(w, h) * 0.035
  const out: string[] = []
  out.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="${f(-pad)} ${f(-pad)} ${f(w + 2 * pad)} ${f(h + 2 * pad)}" font-family="Helvetica, Arial, sans-serif">`)
  out.push(`<path d="${pathD(body.stitch)}" fill="${body.hex}" stroke="#222" stroke-width="1.5" vector-effect="non-scaling-stroke"/>`)
  if (side === 'front') {
    const feats = pattern.pieces.filter((p) => p.kind === 'feature')
    for (const p of feats) {
      for (const inst of p.instances) {
        out.push(`<path d="${pathD(inst)}" fill="${p.hex}" stroke="#222" stroke-width="0.75" vector-effect="non-scaling-stroke"/>`)
      }
    }
    if (showNumbers) {
      for (const p of feats) {
        for (const inst of p.instances) {
          const [cx, cy] = centroid(inst)
          out.push(`<text x="${f(cx)}" y="${f(cy + fs * 0.35)}" font-size="${f(fs)}" text-anchor="middle" fill="#000" stroke="#fff" stroke-width="${f(fs * 0.15)}" paint-order="stroke">${p.number}</text>`)
        }
      }
    }
  }
  out.push(`</svg>`)
  return out.join('\n')
}
