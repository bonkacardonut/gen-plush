// Throwaway test harness for the engine. Not the real UI: replace it with
// your own Figma-designed screens. Deliberately unstyled.
import { useEffect, useMemo, useRef, useState } from 'react'
import {
  analyzeImage, assembledSVG, buildPattern, patternSheetSVG, renderLabels,
  DEFAULT_ANALYZE_OPTIONS, DEFAULT_PATTERN_OPTIONS,
  formatLength,
  type Analysis, type AnalyzeOptions, type PatternOptions, type RawImage, type Unit,
} from '../engine'
import { patternPDF, pdfTileInfo, type Paper } from '../engine/pdf'

const SAMPLES = import.meta.glob(['../../../data/test_images/2d/**/*.{jpg,png}', '../../../data/2d-cleaned/**/*.png'], {
  eager: true, query: '?url', import: 'default',
}) as Record<string, string>

// Friendly presets for the analysis options. Middle step = engine defaults.
const COLOR_LEVELS = [
  { colors: 8, colorMerge: 16 },
  { colors: 10, colorMerge: 13 },
  { colors: 12, colorMerge: 10 },
  { colors: 14, colorMerge: 7 },
  { colors: 16, colorMerge: 5 },
]
const BG_LEVELS = [8, 12, 18, 26, 35]
const SPECK_LEVELS = [0.0001, 0.0002, 0.0005, 0.0012, 0.003]
const QUALITY_LEVELS = [500, 800, 1200]

// Pattern presets.
const SEAM_LEVELS: Record<Unit, number[]> = { in: [0, 0.125, 0.25, 0.375, 0.5], cm: [0, 0.3, 0.6, 1, 1.5] }
const SEAM_NAMES: Record<Unit, string[]> = {
  in: ['None', '1/8 in (small plush)', '1/4 in (standard)', '3/8 in', '1/2 in (large plush)'],
  cm: ['None', '0.3 cm (small plush)', '0.6 cm (standard)', '1 cm', '1.5 cm (large plush)'],
}
const FELT_WIDTHS = [2, 3, 4, 5]
const TINY_LEVELS = [
  { name: 'Off', mm2: 0 },
  { name: 'Under ~4 mm', mm2: 15 },
  { name: 'Under ~5 mm', mm2: 30 },
  { name: 'Under ~8 mm', mm2: 60 },
  { name: 'Under ~11 mm', mm2: 120 },
]

/** Index of the level closest to value. */
function nearest(levels: number[], value: number): number {
  let best = 0
  levels.forEach((l, i) => { if (Math.abs(l - value) < Math.abs(levels[best] - value)) best = i })
  return best
}

function Stepper(props: {
  label: string; hint: string; left: string; right: string; names: string[]
  index: number; onChange: (i: number) => void
}) {
  return (
    <div style={{ margin: '6px 0' }}>
      <label>
        <b>{props.label}</b>: {props.names[props.index]}
        <br />
        <small>{props.left}</small>{' '}
        <input type="range" min={0} max={props.names.length - 1} step={1} value={props.index}
          onChange={(e) => props.onChange(Number(e.target.value))} />{' '}
        <small>{props.right}</small>
      </label>
      <div><small style={{ color: '#666' }}>{props.hint}</small></div>
    </div>
  )
}

async function loadRaw(src: Blob): Promise<{ raw: RawImage; url: string }> {
  const bmp = await createImageBitmap(src)
  const canvas = document.createElement('canvas')
  canvas.width = bmp.width
  canvas.height = bmp.height
  const ctx = canvas.getContext('2d')!
  ctx.drawImage(bmp, 0, 0)
  const d = ctx.getImageData(0, 0, bmp.width, bmp.height)
  return { raw: { width: d.width, height: d.height, data: d.data }, url: URL.createObjectURL(src) }
}

function download(data: BlobPart, name: string, type: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([data], { type }))
  a.download = name
  a.click()
}

export default function EngineTester() {
  const [image, setImage] = useState<{ raw: RawImage; url: string; name: string } | null>(null)
  const [aOpts, setAOpts] = useState<AnalyzeOptions>(DEFAULT_ANALYZE_OPTIONS)
  const [pOpts, setPOpts] = useState<PatternOptions>(DEFAULT_PATTERN_OPTIONS)
  const [paper, setPaper] = useState<Paper>('letter')
  const [analysis, setAnalysis] = useState<Analysis | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const labelsCanvas = useRef<HTMLCanvasElement>(null)

  async function pick(blob: Blob, name: string) {
    try {
      const { raw, url } = await loadRaw(blob)
      setImage({ raw, url, name })
      setPOpts((o) => ({ ...o, excluded: [] }))
    } catch (e) {
      setError(String(e))
    }
  }

  // Re-run the (slow) pixel analysis only when the image or its options change.
  useEffect(() => {
    if (!image) return
    setBusy(true)
    const t = setTimeout(() => {
      try {
        setAnalysis(analyzeImage(image.raw, aOpts))
        setError('')
      } catch (e) {
        setError(String(e))
      }
      setBusy(false)
    }, 10)
    return () => clearTimeout(t)
  }, [image, aOpts])

  const pattern = useMemo(() => (analysis ? buildPattern(analysis, pOpts) : null), [analysis, pOpts])

  useEffect(() => {
    const c = labelsCanvas.current
    if (!c || !analysis) return
    const img = renderLabels(analysis)
    c.width = img.width
    c.height = img.height
    c.getContext('2d')!.putImageData(new ImageData(new Uint8ClampedArray(img.data), img.width, img.height), 0, 0)
  }, [analysis])

  const setUnit = (unit: Unit) => {
    if (unit === pOpts.unit) return
    const k = unit === 'cm' ? 2.54 : 1 / 2.54
    // Keep the same seam preset (1/4 in <-> 0.6 cm) rather than an odd converted number.
    const seamIdx = nearest(SEAM_LEVELS[pOpts.unit], pOpts.seamAllowance)
    setPOpts({ ...pOpts, unit, size: +(pOpts.size * k).toFixed(1), seamAllowance: SEAM_LEVELS[unit][seamIdx] })
  }
  const toggle = (id: string) =>
    setPOpts((o) => ({ ...o, excluded: o.excluded.includes(id) ? o.excluded.filter((x) => x !== id) : [...o.excluded, id] }))

  const baseName = image?.name.replace(/\.\w+$/, '') ?? 'pattern'
  const num = (v: string) => (v === '' ? 0 : Number(v))

  return (
    <div style={{ fontFamily: 'sans-serif', padding: 12 }}>
      <h3>GenPlush engine tester</h3>

      <fieldset>
        <legend>Input</legend>
        <input type="file" accept="image/*" onChange={(e) => e.target.files?.[0] && pick(e.target.files[0], e.target.files[0].name)} />
        {' or sample: '}
        <select defaultValue="" onChange={async (e) => {
          const url = e.target.value
          if (url) pick(await (await fetch(url)).blob(), url.split('/').pop()!)
        }}>
          <option value="">pick one</option>
          {Object.entries(SAMPLES).map(([path, url]) => (
            <option key={path} value={url}>{path.split('/data/')[1]}</option>
          ))}
        </select>
        {busy && ' analyzing...'}
        {error && <div style={{ color: 'red' }}>{error}</div>}
      </fieldset>

      <fieldset>
        <legend>Analysis</legend>
        <Stepper
          label="Color detail" left="fewer pieces" right="more pieces"
          hint="How different two touching colors must be to become separate felt pieces."
          names={['Fewest', 'Fewer', 'Normal', 'More', 'Most']}
          index={nearest(COLOR_LEVELS.map((l) => l.colorMerge), aOpts.colorMerge)}
          onChange={(i) => setAOpts({ ...aOpts, ...COLOR_LEVELS[i] })}
        />
        <Stepper
          label="Background removal" left="strict" right="loose"
          hint="Raise it if bits of background stay attached; lower it if parts of the plush disappear."
          names={['Strict', 'Careful', 'Normal', 'Loose', 'Loosest']}
          index={nearest(BG_LEVELS, aOpts.bgTolerance)}
          onChange={(i) => setAOpts({ ...aOpts, bgTolerance: BG_LEVELS[i] })}
        />
        <Stepper
          label="Ignore small specks" left="keep tiny bits" right="only big parts"
          hint="Parts smaller than this are merged into whatever surrounds them."
          names={['Keep all', 'Keep most', 'Normal', 'Ignore more', 'Big parts only']}
          index={nearest(SPECK_LEVELS, aOpts.minFeatureArea)}
          onChange={(i) => setAOpts({ ...aOpts, minFeatureArea: SPECK_LEVELS[i] })}
        />
        <Stepper
          label="Image quality" left="faster" right="finer detail"
          hint="Higher catches small details but takes longer."
          names={['Fast', 'Normal', 'Fine']}
          index={nearest(QUALITY_LEVELS, aOpts.maxDim)}
          onChange={(i) => setAOpts({ ...aOpts, maxDim: QUALITY_LEVELS[i] })}
        />
        <div>
          <label>
            <input type="checkbox" checked={aOpts.thinPartRemoval !== 0}
              onChange={(e) => setAOpts({ ...aOpts, thinPartRemoval: e.target.checked ? 'auto' : 0 })} />
            Remove whiskers and thin bits from the outline
          </label>
        </div>
        <details>
          <summary><small>Advanced (raw values)</small></summary>
          <label>colors <input type="number" min={1} max={20} value={aOpts.colors} onChange={(e) => setAOpts({ ...aOpts, colors: num(e.target.value) })} /></label>{' '}
          <label>color merge <input type="number" value={aOpts.colorMerge} onChange={(e) => setAOpts({ ...aOpts, colorMerge: num(e.target.value) })} /></label>{' '}
          <label>bg tolerance <input type="number" value={aOpts.bgTolerance} onChange={(e) => setAOpts({ ...aOpts, bgTolerance: num(e.target.value) })} /></label>{' '}
          <label>thin-part px (blank = auto) <input type="number" min={0}
            value={aOpts.thinPartRemoval === 'auto' ? '' : aOpts.thinPartRemoval}
            onChange={(e) => setAOpts({ ...aOpts, thinPartRemoval: e.target.value === '' ? 'auto' : num(e.target.value) })} /></label>{' '}
          <label>min feature area <input type="number" step={0.0001} value={aOpts.minFeatureArea} onChange={(e) => setAOpts({ ...aOpts, minFeatureArea: num(e.target.value) })} /></label>{' '}
          <label>max dim <input type="number" step={100} value={aOpts.maxDim} onChange={(e) => setAOpts({ ...aOpts, maxDim: num(e.target.value) })} /></label>
        </details>
        {analysis && (
          <div><small>
            {analysis.width}x{analysis.height}px, stroke {analysis.strokeWidthPx.toFixed(1)}px, thin-part radius {analysis.thinPartRadiusPx.toFixed(1)}px,
            {' '}{analysis.usedAlpha ? 'alpha mask' : 'border flood fill'}, {JSON.stringify(analysis.timingsMs)}
          </small></div>
        )}
      </fieldset>

      <fieldset>
        <legend>Pattern</legend>

        <div style={{ margin: '6px 0' }}>
          <b>Finished size</b>: make it{' '}
          <input type="number" min={1} step={0.5} style={{ width: 60 }} value={pOpts.size}
            onChange={(e) => setPOpts({ ...pOpts, size: num(e.target.value) })} />{' '}
          <select value={pOpts.unit} onChange={(e) => setUnit(e.target.value as Unit)}>
            <option value="in">inches</option>
            <option value="cm">cm</option>
          </select>{' '}
          <select value={pOpts.dimension} onChange={(e) => setPOpts({ ...pOpts, dimension: e.target.value as 'height' | 'width' })}>
            <option value="height">tall</option>
            <option value="width">wide</option>
          </select>
          {pattern && (
            <small style={{ color: '#666' }}>
              {' '}= {formatLength(pattern.finished.widthMm, pOpts.unit)} wide x {formatLength(pattern.finished.heightMm, pOpts.unit)} tall
            </small>
          )}
          <div><small style={{ color: '#666' }}>Size of the sewn plush before stuffing. Stuffing makes it look a little smaller.</small></div>
        </div>

        <div style={{ margin: '6px 0' }}>
          <b>Seam allowance</b>:{' '}
          <select value={nearest(SEAM_LEVELS[pOpts.unit], pOpts.seamAllowance)}
            onChange={(e) => setPOpts({ ...pOpts, seamAllowance: SEAM_LEVELS[pOpts.unit][Number(e.target.value)] })}>
            {SEAM_NAMES[pOpts.unit].map((name, i) => <option key={name} value={i}>{name}</option>)}
          </select>
          <div><small style={{ color: '#666' }}>Extra fabric added around the body pieces for sewing them together. Felt features don't need any.</small></div>
        </div>

        <Stepper
          label="Thinnest felt" left="thinner" right="thicker"
          hint="Thin drawn lines (mouths, whiskers) are thickened to at least this so you can cut them."
          names={FELT_WIDTHS.map((mm) => `${mm} mm`)}
          index={nearest(FELT_WIDTHS, pOpts.minFeltWidthMm)}
          onChange={(i) => setPOpts({ ...pOpts, minFeltWidthMm: FELT_WIDTHS[i] })}
        />
        <Stepper
          label="Skip tiny pieces" left="keep everything" right="skip more"
          hint="Felt pieces smaller than this are left out (eyes are always kept)."
          names={TINY_LEVELS.map((t) => t.name)}
          index={nearest(TINY_LEVELS.map((t) => t.mm2), pOpts.minPieceAreaMm2)}
          onChange={(i) => setPOpts({ ...pOpts, minPieceAreaMm2: TINY_LEVELS[i].mm2 })}
        />

        <div>
          <label>
            <input type="checkbox" checked={pOpts.groupRepeats} onChange={(e) => setPOpts({ ...pOpts, groupRepeats: e.target.checked })} />
            Combine matching pieces (two identical eyes print once, marked "cut 2")
          </label>
        </div>
        <div>
          <label>
            <input type="checkbox" checked={pOpts.extendIntoSeam} onChange={(e) => setPOpts({ ...pOpts, extendIntoSeam: e.target.checked })} />
            Let felt that touches the edge run into the seam (usually not needed)
          </label>
        </div>

        <div style={{ margin: '10px 0 4px' }}>
          <b>Print</b> on{' '}
          <select value={paper} onChange={(e) => setPaper(e.target.value as Paper)}>
            <option value="letter">US Letter</option>
            <option value="a4">A4</option>
          </select>{' '}
          {pattern && (
            <>
              <button onClick={() => download(patternPDF(pattern, paper), `${baseName}-pattern.pdf`, 'application/pdf')}>
                Download printable PDF ({pdfTileInfo(pattern, paper).pages} pages)
              </button>{' '}
              <button onClick={() => download(patternSheetSVG(pattern), `${baseName}-pattern.svg`, 'image/svg+xml')}>
                Download SVG (one big sheet)
              </button>
            </>
          )}
          <div><small style={{ color: '#666' }}>Print at 100% (not "fit to page"), then check the 1 in / 2 cm squares before cutting.</small></div>
        </div>
      </fieldset>

      {analysis && pattern && (
        <>
          <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginTop: 12 }}>
            <figure><img src={image!.url} width={260} /><figcaption>input</figcaption></figure>
            <figure><canvas ref={labelsCanvas} style={{ width: 260, background: '#ddd' }} /><figcaption>labels (debug)</figcaption></figure>
            <figure><div style={{ width: 260 }} dangerouslySetInnerHTML={{ __html: assembledSVG(pattern, 'front') }} /><figcaption>assembled front</figcaption></figure>
            <figure><div style={{ width: 260 }} dangerouslySetInnerHTML={{ __html: assembledSVG(pattern, 'back') }} /><figcaption>back</figcaption></figure>
          </div>

          <h4>Detected features (uncheck to drop)</h4>
          <ul>
            {analysis.features.map((f) => (
              <li key={f.id}>
                <label>
                  <input type="checkbox" checked={!pOpts.excluded.includes(f.id)} onChange={() => toggle(f.id)} />
                  <span style={{ display: 'inline-block', width: 12, height: 12, background: f.hex, border: '1px solid #000' }} />
                  {' '}{f.id} {f.kind}, {f.areaPx}px{pattern.droppedTiny.includes(f.id) ? ' (too small, dropped)' : ''}
                </label>
              </li>
            ))}
          </ul>

          <h4>Pattern pieces</h4>
          {pattern.droppedTiny.length > 0 && <p><small>Dropped as too small to cut: {pattern.droppedTiny.join(', ')}</small></p>}
          <ol>
            {pattern.pieces.map((p) => (
              <li key={p.id}>
                {p.name}: cut {p.cutCount} {p.colorName} {p.material}
                {p.notes.length > 0 && <small> ({p.notes.join('; ')})</small>}
                {p.warnings.map((w) => <div key={w} style={{ color: '#c00' }}>{w}</div>)}
              </li>
            ))}
          </ol>

          <h4>Sheet</h4>
          <div style={{ maxWidth: 900, border: '1px solid #ccc' }} dangerouslySetInnerHTML={{ __html: patternSheetSVG(pattern).replace(/width="[\d.]+mm" height="[\d.]+mm"/, 'width="100%"') }} />
        </>
      )}
    </div>
  )
}
