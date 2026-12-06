# GenPlush engine

Image in, sewing pattern out. Pure TypeScript with no React or DOM. Import everything from `src/engine` (`index.ts`). PDF export lives in `src/engine/pdf.ts`.

## Pipeline

```
RawImage ──analyzeImage()──▶ Analysis (px) ──buildPattern()──▶ Pattern (mm) ──▶ SVG / PDF
           slow, ~50-350 ms                  instant, rerun freely
```

Run `analyzeImage` only when the image or the analysis options change. Run `buildPattern` on every size, unit, seam or checkbox change. It's cheap.

### What `analyzeImage` does

1. **Silhouette:** uses the PNG alpha, or flood-fills the background in from the image border.
2. **Outline ("ink"):** takes the darkest quarter of a ~20 px band along the edge as the outline color, then estimates the stroke width.
3. **Broken outlines:** seals gaps up to about 2 stroke widths and re-floods. Large areas that leaked out get added back (`analyze.ts`, `closeOutlineGaps`).
4. **Thin parts:** an opening drops whiskers and stray lines from the silhouette.
5. **Segmentation** (`segment.ts`):
   - Ink is split by shape. Thick ink (hair, big pupils) is a fill. A compact blob not welded into line junctions is a feature (eye, nose). Everything else is line work.
   - Non-ink pixels are over-segmented with k-means, then neighboring regions merge only when their colors are close. Gradients collapse; lime next to yellow stays apart.
   - Lines with the same region on both sides (mouths, `^ ^` eyes) become line pieces. Lines between two different regions are outlines.
   - Outlines and slivers are absorbed by the nearest region (Euclidean). Two 5x5 majority passes then clean up the edges.
   - Body fabric = the color along the silhouette edge. A body-colored area enclosed by other pieces still gets its own piece.
6. **Contours:** traced, then smoothed in proportion to piece size. Pieces are stacked by outline area, so a ring goes under what it surrounds.

## API

### `analyzeImage(image: RawImage, options?: Partial<AnalyzeOptions>): Analysis`

`RawImage` is `{ width, height, data }` with RGBA bytes, the same layout as canvas `ImageData`. In the browser:

```ts
const bmp = await createImageBitmap(file)
// draw to a canvas, then ctx.getImageData(...) is a valid RawImage
```

| option | default | what it does |
|---|---|---|
| `maxDim` | 800 | Working resolution (longest side). Bigger means more detail but slower. |
| `bgTolerance` | 18 | How far a pixel's color can be from the border color and still count as background. Raise it for noisy photos. |
| `colors` | 12 | k-means clusters for the initial over-segmentation. |
| `colorMerge` | 10 | Neighboring regions closer than this (Lab deltaE) merge into one piece. |
| `inkTolerance` | 0.4 | How strictly pixels must match the outline color to count as "ink". |
| `thinPartRemoval` | `'auto'` | Removes parts thinner than about 2x this radius from the silhouette (whiskers). `'auto'` = 0.75 x outline width. `0` = off. |
| `minFeatureArea` | 0.0005 | Smallest felt piece, as a fraction of the silhouette area. |
| `smoothing` | 2 | Contour smoothing strength (scaled by piece size, capped at 4x). |
| `seed` | 1 | k-means seed. The same image and seed always give the same result. |

`Analysis` holds everything in **working-resolution pixels**:
- `body`: silhouette contour, plus the body fabric color (the color running along the outside edge).
- `features[]`: one entry per felt region, largest first. Each has an `id` (use it for `excluded`), a `kind` (`region` = a color fill, `ink-blob` = a solid dark shape like an eye, `ink-line` = a thin dark line like a mouth), `hex`, `contour` and `maxWidthPx`.
- `labels` + `palette`: the per-pixel color map. Pass it to `renderLabels(analysis)` to get a debug image.
- `strokeWidthPx`, `usedAlpha` and `timingsMs` are diagnostics.

### `buildPattern(analysis, options?: Partial<PatternOptions>): Pattern`

| option | default | |
|---|---|---|
| `size` | 10 | Finished size along `dimension`, in `unit`. |
| `unit` | `'in'` | `'in'` or `'cm'`. Also the unit used for `seamAllowance` and for printed labels. |
| `dimension` | `'height'` | `'height'` or `'width'`: which side `size` refers to. |
| `seamAllowance` | 0.25 | Added around body pieces only. |
| `excluded` | `[]` | Feature ids to drop (your piece checkboxes). |
| `groupRepeats` | true | Two matching eyes become one piece marked "cut 2". |
| `minFeltWidthMm` | 3 | Felt thinner than this (mouth lines, slivers) is widened to it so it can be cut. |
| `minPieceAreaMm2` | 30 | Felt smaller than this is dropped, and the piece underneath shows instead. Dot-shaped ink (eyes) is never dropped. The dropped ids are in `pattern.droppedTiny`. |
| `extendIntoSeam` | false | Off by default: felt touching the outline is simply sewn into the body seam as is. When on, that felt runs into the seam allowance. Its `cut` is then bigger than its `stitch`; the sheet shows the body edge as a dashed line. |

`Pattern` holds everything in **millimetres**, with origin at the top-left of the front body:
- `pieces[0]` = body front, `pieces[1]` = body back (mirrored), then felt pieces in stacking order (bottom first).
- Each piece has `number`, `name`, `cutCount`, `material`, `colorName`, `hex`, `stitch` (sewing line, or the visible edge for felt), `cut` (cutting line), `instances` (where each copy sits on the front body, used for placement guides and the assembled preview), `notes[]` (e.g. "widened to 3 mm", "extends into seam allowance") and `warnings[]`.
- `droppedTiny` lists the feature ids dropped for being too small.
- `finished.widthMm` / `finished.heightMm` give the finished size of the stitched outline.

### Output

- `patternSheetSVG(pattern, sheetWidthMm?)`: a true-scale SVG (`width="...mm"`) with 1 in / 2 cm check squares, numbered labels, dashed stitch lines and dotted felt placement guides.
- `assembledSVG(pattern, 'front' | 'back', showNumbers?)`: a preview of the finished plush. It has no fixed size, so set the width with CSS.
- `patternPDF(pattern, 'letter' | 'a4')`: returns an `ArrayBuffer`. The sheet is tiled across pages with page names (A1, A2, B1...) and neighbor hints. Wrap it in a `Blob` to download.
- `pdfTileInfo(pattern, paper)`: returns `{ cols, rows, pages }`, so you can show "6 pages" before export.
- `toMm`, `fromMm` and `formatLength` are unit helpers.

## Known limits

- Background removal is a flood fill from the image border. It works on plain backgrounds and transparent PNGs, but busy photo backgrounds need preprocessing (for example rembg, like the `data/2d-cleaned` set).
- Soft gradients (blush) sometimes merge into the body color.
- Sketchy, inconsistent outlines (5m) can leave dark outline strips as pieces.
- Appliqué pieces butt up against each other with no overlap.

## Testing and eval

- `npm run eval`: scores the default 10 in pattern against hand-marked points in `eval/expectations.json` (each point should be covered by a piece of the right color, after tiny pieces are dropped). `pieces` is the number of felt pieces to cut. Prints per-image results compared with `eval/baseline.json`. Overlays go to `samples-out/eval_*.png` (green = pass, red = fail).
- `npm run eval -- --save`: makes the current results the new baseline.
- `npm run eval -- --sweep`: grid-searches `colors`, `colorMerge` and `inkTolerance`, best first.
- `npm run eval -- --only 5h`: runs a single image.
- To add an image, put it in `data/test_images/2d/<level>/` and add its points to `expectations.json` as normalized `[x, y]` positions.

- `npm test`: unit tests on a synthetic drawing (scale, mirroring, seam allowance, grouping, export).
- `npm run samples [filter]`: runs every image in `../data`, checks the scale in both units, and writes SVG, PDF, debug PNG and an `index.html` gallery to `samples-out/`.
