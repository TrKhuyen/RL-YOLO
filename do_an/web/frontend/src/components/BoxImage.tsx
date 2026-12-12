import { useRef, useState, type PointerEvent, type RefObject } from 'react'
import type { Box } from '../api'

export const STATUS_COLOR: Record<string, string> = { TP: '#7fd1a0', FP_WRONG_CLASS: '#f08a80', FP_BACKGROUND: '#f08a80', FN: '#e6c36a' }
export const classColor = (cls: number) => `hsl(${Math.round(((cls * 0.61803) % 1) * 360)} 70% 62%)`

export interface DrawBox { x1: number; y1: number; x2: number; y2: number; color: string; label?: string; dashed?: boolean; labelInk?: string }

export const toDraw = (b: Box, color: string, label?: string, dashed = false): DrawBox => ({ x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2, color, label, dashed })

interface Props {
  src: string; width: number; height: number; boxes: DrawBox[]; alt: string
  onDraw?: (r: { x1: number; y1: number; x2: number; y2: number }) => void   // bật chế độ kéo khung
  imgRef?: RefObject<HTMLImageElement | null>; svgRef?: RefObject<SVGSVGElement | null>
}

/** Ảnh + lớp SVG vẽ hộp theo toạ độ ảnh gốc (viewBox = kích thước ảnh), nên co giãn đúng ở mọi cỡ màn hình. */
export default function BoxImage({ src, width, height, boxes, alt, onDraw, imgRef, svgRef }: Props) {
  const inner = useRef<SVGSVGElement | null>(null)
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null)
  const scale = Math.max(width, height) / 640
  const sw = Math.max(2, 3 * scale), fs = Math.max(11, 12 * scale)

  const point = (e: PointerEvent) => {
    const r = (svgRef?.current ?? inner.current)!.getBoundingClientRect()
    return { x: Math.min(Math.max(((e.clientX - r.left) / r.width) * width, 0), width), y: Math.min(Math.max(((e.clientY - r.top) / r.height) * height, 0), height) }
  }
  const down = (e: PointerEvent) => { if (!onDraw) return; (e.target as Element).setPointerCapture(e.pointerId); const p = point(e); setDrag({ x0: p.x, y0: p.y, x1: p.x, y1: p.y }) }
  const move = (e: PointerEvent) => { if (drag) { const p = point(e); setDrag({ ...drag, x1: p.x, y1: p.y }) } }
  const up = () => {
    if (drag && onDraw) onDraw({ x1: Math.min(drag.x0, drag.x1), y1: Math.min(drag.y0, drag.y1), x2: Math.max(drag.x0, drag.x1), y2: Math.max(drag.y0, drag.y1) })
    setDrag(null)
  }

  return (
    <div className={`boximg ${onDraw ? 'boximg--draw' : ''}`}>
      <img ref={imgRef} src={src} alt={alt} crossOrigin="anonymous" />
      <svg ref={(el) => { inner.current = el; if (svgRef) svgRef.current = el }} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${alt}: ${boxes.length} hộp`}
        onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={() => setDrag(null)}>
        {onDraw && <rect width={width} height={height} fill="transparent" />}
        {boxes.map((b, i) => {
          const tw = (b.label?.length ?? 0) * fs * 0.58 + 10
          const ly = b.y1 - fs - 8 >= 0 ? b.y1 - fs - 8 : b.y1
          return (
            <g key={i}>
              <rect x={b.x1} y={b.y1} width={b.x2 - b.x1} height={b.y2 - b.y1} fill="none" stroke={b.color} strokeWidth={sw} strokeDasharray={b.dashed ? `${sw * 3} ${sw * 2}` : undefined} />
              {b.label && <>
                <rect x={b.x1} y={ly} width={tw} height={fs + 8} fill={b.color} />
                <text x={b.x1 + 5} y={ly + fs + 1} fontSize={fs} fill={b.labelInk ?? '#161c1a'} fontFamily="'Mona Sans Variable', system-ui, sans-serif" fontWeight={600}>{b.label}</text>
              </>}
            </g>
          )
        })}
        {drag && <rect x={Math.min(drag.x0, drag.x1)} y={Math.min(drag.y0, drag.y1)} width={Math.abs(drag.x1 - drag.x0)} height={Math.abs(drag.y1 - drag.y0)} fill="rgba(230,195,106,.18)" stroke="#e6c36a" strokeWidth={sw} strokeDasharray={`${sw * 3} ${sw * 2}`} />}
      </svg>
    </div>
  )
}

/** Xuất ảnh + hộp thành PNG ở kích thước gốc (ghép <img> và <svg> trên canvas). */
export async function downloadPng(img: HTMLImageElement, svg: SVGSVGElement, w: number, h: number, filename: string) {
  const canvas = document.createElement('canvas')
  canvas.width = w; canvas.height = h
  const ctx = canvas.getContext('2d')!
  ctx.drawImage(img, 0, 0, w, h)
  const xml = new XMLSerializer().serializeToString(svg).replace('<svg', `<svg width="${w}" height="${h}"`)
  const layer = new Image()
  await new Promise<void>((ok, bad) => { layer.onload = () => ok(); layer.onerror = () => bad(new Error('Không xuất được ảnh')); layer.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(xml)}` })
  ctx.drawImage(layer, 0, 0, w, h)
  const a = document.createElement('a')
  a.href = canvas.toDataURL('image/png'); a.download = filename; a.click()
}

export function saveText(text: string, filename: string, type: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([text], { type })); a.download = filename; a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}
