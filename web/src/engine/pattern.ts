// Step 2 of the engine: regions in px -> sewing pattern pieces in millimetres.
// Cheap to rerun, so call it whenever size/unit/seam/excluded change.

import ClipperLib from 'clipper-lib'
import { bbox, centroid, polygonArea, type BBox, type Pt } from './contour'
import { colorName, type RGB } from './image'
import type { Analysis, FeatureKind, FeatureRegion } from './analyze'

export type Unit = 'in' | 'cm'

export interface PatternOptions {
  /** Finished size along `dimension`, in `unit`. */
  size: number
  unit: Unit
  dimension: 'height' | 'width'
  /** Seam allowance added around body pieces, in `unit`. */
  seamAllowance: number
  /** Feature ids (from Analysis.features) to leave out. */
  excluded: string[]
  /** Merge identical features (two eyes) into one piece with "cut 2". */
  groupRepeats: boolean
  /** Felt narrower than this (lines, slivers) is widened to it. */
  minFeltWidthMm: number
  /** Felt pieces smaller than this area are dropped (the piece underneath shows instead). Dot-shaped ink (eyes) is never dropped. */
  minPieceAreaMm2: number
  /** Felt pieces touching the outline extend into the seam allowance so the seam catches them. */
  extendIntoSeam: boolean
}

export const DEFAULT_PATTERN_OPTIONS: PatternOptions = {
  size: 10,
  unit: 'in',
  dimension: 'height',
  seamAllowance: 0.25,
  excluded: [],
  groupRepeats: true,
  minFeltWidthMm: 3,
  minPieceAreaMm2: 30,
  extendIntoSeam: false,
}

export const MM_PER: Record<Unit, number> = { in: 25.4, cm: 10 }
export const toMm = (v: number, unit: Unit) => v * MM_PER[unit]
export const fromMm = (mm: number, unit: Unit) => mm / MM_PER[unit]

export type PieceKind = 'body-front' | 'body-back' | 'feature'

export interface PatternPiece {
  id: string
  /** 1-based, printed on the pattern. */
  number: number
  name: string
  kind: PieceKind
  featureKind?: FeatureKind
  cutCount: number
  material: 'fabric' | 'felt'
  color: RGB
  hex: string
  colorName: string
  /** Visible outline / sewing line, mm, in "front body" coordinates (origin = top-left of the body). */
  stitch: Pt[]
  /** Cutting line, mm. Bigger than `stitch` for body pieces (seam allowance) and felt that tucks into the seam. */
  cut: Pt[]
  /** For grouped features: every instance's visible outline on the front body, mm. */
  instances: Pt[][]
  /** Analysis feature ids this piece came from. */
  sourceIds: string[]
  /** Notes worth printing (widened, extends into seam). */
  notes: string[]
  warnings: string[]
}

export interface Pattern {
  unit: Unit
  mmPerPx: number
  finished: { widthMm: number; heightMm: number }
  seamAllowanceMm: number
  /** Body front, body back, then features in stacking order (bottom first). */
  pieces: PatternPiece[]
  /** Feature ids dropped automatically for being too small to cut. */
  droppedTiny: string[]
}

interface Instance {
  f: FeatureRegion
  /** Visible shape (after widening), mm. */
  mm: Pt[]
  /** Cut shape (after seam extension), mm. */
  cut: Pt[]
  areaMm2: number
  notes: string[]
}

export function buildPattern(a: Analysis, options: Partial<PatternOptions> = {}): Pattern {
  const o = { ...DEFAULT_PATTERN_OPTIONS, ...options }
  const bb = bbox(a.body.contour)
  const dimPx = o.dimension === 'height' ? bb.h : bb.w
  const mmPerPx = toMm(o.size, o.unit) / dimPx
  const toMmPt = ([x, y]: Pt): Pt => [(x - bb.minX) * mmPerPx, (y - bb.minY) * mmPerPx]
  const saMm = toMm(o.seamAllowance, o.unit)

  const front = ensureClockwise(a.body.contour.map(toMmPt))
  const bodyW = bb.w * mmPerPx
  const back = ensureClockwise(front.map(([x, y]) => [bodyW - x, y] as Pt))
  const frontCut = offsetPolygon(front, saMm)
  const bodyName = colorName(a.body.color)
  const body = (id: 'body-front' | 'body-back', number: number, name: string, stitch: Pt[], cut: Pt[]): PatternPiece => ({
    id, number, name, kind: id, cutCount: 1, material: 'fabric',
    color: a.body.color, hex: a.body.hex, colorName: bodyName,
    stitch, cut, instances: [], sourceIds: [], notes: [], warnings: [],
  })
  const pieces: PatternPiece[] = [
    body('body-front', 1, 'Body front', front, frontCut),
    body('body-back', 2, 'Body back (mirrored)', back, offsetPolygon(back, saMm)),
  ]

  const droppedTiny: string[] = []
  const insts: Instance[] = []
  for (const f of a.features) {
    if (o.excluded.includes(f.id)) continue
    let mm = ensureClockwise(f.contour.map(toMmPt))
    const notes: string[] = []
    const widthMm = f.maxWidthPx * mmPerPx
    // Thin felt (lines, slivers): thicken to something you can cut.
    if (widthMm < o.minFeltWidthMm) {
      mm = offsetPolygon(mm, (o.minFeltWidthMm - widthMm) / 2)
      notes.push(`widened to ${o.minFeltWidthMm} mm (drawn ~${widthMm.toFixed(1)} mm)`)
    }
    const areaMm2 = Math.abs(polygonArea(mm))
    // Dots of outline color are eyes and stay however small. Tiny color
    // patches and tiny squiggles (sketch strokes) get dropped.
    const dot = f.kind !== 'region' && f.areaPx <= 2 * Math.PI * (f.maxWidthPx / 2) ** 2
    if (!dot && areaMm2 < o.minPieceAreaMm2) {
      droppedTiny.push(f.id)
      continue
    }
    // Felt touching the outline: let it run into the seam allowance.
    let cut = mm
    if (o.extendIntoSeam && saMm > 0) {
      // Seam band plus a 1.5 mm strip inside the stitch line, so felt that
      // stops a hair short of the outline (smoothing) still connects.
      const band = clip('difference', [frontCut], [shrinkPolygon(front, 1.5)])
      const ext = clip('intersection', [offsetPolygon(mm, saMm * 1.5)], band)
      if (ext.length) {
        const merged = clip('union', [mm], ext)
        const c = centroid(mm)
        const home = merged.find((p) => pointInPolygon(c, p)) ?? largest(merged)
        if (home && Math.abs(polygonArea(home)) > areaMm2 * 1.01) {
          cut = ensureClockwise(home)
          notes.push('extends into seam allowance')
        }
      }
    }
    insts.push({ f, mm, cut, areaMm2, notes })
  }

  // Group repeats: same color, near-identical size and bounding box.
  const groups: Instance[][] = []
  for (const item of insts) {
    const g = o.groupRepeats ? groups.find((g) => sameShape(g[0], item)) : undefined
    if (g) g.push(item)
    else groups.push([item])
  }

  for (const g of groups) {
    const { f, mm, cut } = g[0]
    const name = `${capitalize(colorName(f.color))} ${f.kind === 'ink-line' ? 'line' : 'felt'}`
    pieces.push({
      id: `feature-${g.map((x) => x.f.id).join('-')}`,
      number: pieces.length + 1,
      name,
      kind: 'feature',
      featureKind: f.kind,
      cutCount: g.length,
      material: 'felt',
      color: f.color,
      hex: f.hex,
      colorName: colorName(f.color),
      stitch: mm,
      cut,
      instances: g.map((x) => x.mm),
      sourceIds: g.map((x) => x.f.id),
      notes: [...new Set(g.flatMap((x) => x.notes))],
      warnings: [],
    })
  }

  return {
    unit: o.unit,
    mmPerPx,
    finished: { widthMm: bb.w * mmPerPx, heightMm: bb.h * mmPerPx },
    seamAllowanceMm: saMm,
    pieces,
    droppedTiny,
  }
}

function sameShape(a: Instance, b: Instance) {
  if (a.f.label !== b.f.label) return false
  // A piece that tucks into the seam is cut differently from one that doesn't.
  if ((a.cut !== a.mm) !== (b.cut !== b.mm)) return false
  const close = (x: number, y: number, tol: number) => Math.abs(x - y) <= tol * Math.max(x, y)
  const ba = bbox(a.mm), bb = bbox(b.mm)
  return close(a.areaMm2, b.areaMm2, 0.15) && close(ba.w, bb.w, 0.2) && close(ba.h, bb.h, 0.2)
}

const capitalize = (s: string) => s[0].toUpperCase() + s.slice(1)

/** Screen coords have y down, so "clockwise" here is positive shoelace area. */
function ensureClockwise(pts: Pt[]): Pt[] {
  return polygonArea(pts) < 0 ? [...pts].reverse() : pts
}

function largest(polys: Pt[][]): Pt[] | undefined {
  let best: Pt[] | undefined, bestA = -1
  for (const p of polys) {
    const a = Math.abs(polygonArea(p))
    if (a > bestA) { bestA = a; best = p }
  }
  return best
}

export function pointInPolygon([x, y]: Pt, pts: Pt[]): boolean {
  let inside = false
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j]
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

const CLIPPER_SCALE = 1000
type IntPath = { X: number; Y: number }[]
const toInt = (pts: Pt[]): IntPath => pts.map(([x, y]) => ({ X: Math.round(x * CLIPPER_SCALE), Y: Math.round(y * CLIPPER_SCALE) }))
const fromInt = (p: IntPath): Pt[] => p.map((q) => [q.X / CLIPPER_SCALE, q.Y / CLIPPER_SCALE] as Pt)

/** Grows a polygon outward by `distMm` with rounded corners (seam allowance). */
export function offsetPolygon(pts: Pt[], distMm: number): Pt[] {
  if (distMm <= 0) return pts
  const co = new ClipperLib.ClipperOffset(2, 0.05 * CLIPPER_SCALE)
  co.AddPath(toInt(pts), ClipperLib.JoinType.jtRound, ClipperLib.EndType.etClosedPolygon)
  const solution: IntPath[] = []
  co.Execute(solution, distMm * CLIPPER_SCALE)
  if (solution.length === 0) return pts
  return ensureClockwise(largest(solution.map(fromInt))!)
}

/** Shrinks a polygon inward by `distMm`. */
function shrinkPolygon(pts: Pt[], distMm: number): Pt[] {
  const co = new ClipperLib.ClipperOffset(2, 0.05 * CLIPPER_SCALE)
  co.AddPath(toInt(pts), ClipperLib.JoinType.jtRound, ClipperLib.EndType.etClosedPolygon)
  const solution: IntPath[] = []
  co.Execute(solution, -distMm * CLIPPER_SCALE)
  return solution.length ? ensureClockwise(largest(solution.map(fromInt))!) : pts
}

/** Boolean ops on polygon sets (mm). */
function clip(op: 'union' | 'intersection' | 'difference', subj: Pt[][], clipPolys: Pt[][]): Pt[][] {
  const c = new ClipperLib.Clipper()
  c.AddPaths(subj.map(toInt), ClipperLib.PolyType.ptSubject, true)
  c.AddPaths(clipPolys.map(toInt), ClipperLib.PolyType.ptClip, true)
  const type = { union: ClipperLib.ClipType.ctUnion, intersection: ClipperLib.ClipType.ctIntersection, difference: ClipperLib.ClipType.ctDifference }[op]
  const sol: IntPath[] = []
  c.Execute(type, sol, ClipperLib.PolyFillType.pftNonZero, ClipperLib.PolyFillType.pftNonZero)
  return sol.map(fromInt)
}

/** Bounding box of everything that gets cut, for layout. */
export function pieceBounds(p: PatternPiece): BBox {
  return bbox(p.cut)
}

export function pieceCenter(p: PatternPiece): Pt {
  return centroid(p.stitch)
}
