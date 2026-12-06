// Public API of the GenPlush engine. UI code should only import from here.
export { analyzeImage, renderLabels, DEFAULT_ANALYZE_OPTIONS } from './analyze'
export type { Analysis, AnalyzeOptions, FeatureRegion, FeatureKind } from './analyze'
export { buildPattern, DEFAULT_PATTERN_OPTIONS, toMm, fromMm, offsetPolygon } from './pattern'
export type { Pattern, PatternPiece, PatternOptions, PieceKind, Unit } from './pattern'
export { patternSheetSVG, assembledSVG } from './svg'
export { layoutSheet, formatLength } from './layout'
export type { RawImage, RGB } from './image'
export type { Pt, BBox } from './contour'
