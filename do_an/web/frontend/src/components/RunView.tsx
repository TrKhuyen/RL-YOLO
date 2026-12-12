import { useRef, useState } from 'react'
import { Switch, Table } from 'antd'
import { DownloadOutlined } from '@ant-design/icons'
import { num, pct, type Run } from '../api'
import BoxImage, { classColor, downloadPng, saveText, STATUS_COLOR, toDraw } from './BoxImage'
import { Stat } from './bits'

const STATUS_VI: Record<string, string> = { TP: 'Đúng (TP)', FP_WRONG_CLASS: 'Báo nhầm – sai lớp', FP_BACKGROUND: 'Báo nhầm – nền / trùng', FN: 'Bỏ sót (FN)' }

/** Kết quả một lần nhận diện: ảnh có hộp, số liệu, bảng chi tiết, nút tải. Dùng ở trang Nhận diện và Lịch sử. */
export default function RunView({ run, src }: { run: Run; src: string }) {
  const [colored, setColored] = useState(true)
  const img = useRef<HTMLImageElement>(null)
  const svg = useRef<SVGSVGElement>(null)
  const m = run.metrics
  const byStatus = run.has_ground_truth && colored
  const draws = [
    ...run.boxes.map((b) => toDraw(b, byStatus ? (STATUS_COLOR[b.status ?? ''] ?? '#f08a80') : classColor(b.cls), `${b.name} ${num(b.conf)}`)),
    ...(byStatus ? run.gt_boxes.filter((g) => g.status === 'FN').map((g) => toDraw(g, STATUS_COLOR.FN, `Bỏ sót: ${g.name}`, true)) : []),
  ]
  const rows = [
    ...run.boxes.map((b, k) => ({ key: `b${k}`, n: k + 1, name: b.name_vi, conf: num(b.conf), status: STATUS_VI[b.status ?? ''] ?? '—', iou: b.iou != null ? num(b.iou) : '—', xyxy: `${b.x1.toFixed(0)}, ${b.y1.toFixed(0)}, ${b.x2.toFixed(0)}, ${b.y2.toFixed(0)}` })),
    ...run.gt_boxes.filter((g) => g.status === 'FN').map((g, k) => ({ key: `f${k}`, n: '—', name: g.name_vi, conf: '—', status: STATUS_VI.FN, iou: '—', xyxy: `${g.x1.toFixed(0)}, ${g.y1.toFixed(0)}, ${g.x2.toFixed(0)}, ${g.y2.toFixed(0)}` })),
  ]
  const counts = run.boxes.reduce<Record<string, number>>((m, b) => ({ ...m, [b.name_vi]: (m[b.name_vi] ?? 0) + 1 }), {})
  const classes = Object.entries(counts).sort((x, y) => y[1] - x[1]).map(([n, c]) => `${n}: ${c}`)

  return (
    <div className="split">
      <div style={{ display: 'grid', gap: 16 }}>
        <BoxImage src={src} width={run.image.width} height={run.image.height} boxes={draws} alt={`Kết quả nhận diện ${run.image.name}`} imgRef={img} svgRef={svg} />
        {byStatus && <div className="legend"><span><i style={{ background: STATUS_COLOR.TP }} />Đúng (TP)</span><span><i style={{ background: STATUS_COLOR.FP_BACKGROUND }} />Báo nhầm (FP)</span><span><i style={{ background: STATUS_COLOR.FN }} />Nét đứt: bỏ sót (FN)</span></div>}
      </div>
      <div style={{ display: 'grid', gap: 24 }}>
        {run.has_ground_truth && <label style={{ display: 'flex', gap: 12, alignItems: 'center' }}><Switch checked={colored} onChange={setColored} /> Tô màu theo nhãn thật</label>}
        <div className="grid grid--2">
          <Stat value={run.boxes.length} label="hộp phát hiện" />
          <Stat value={`${Math.round(run.inference_ms)} ms`} label="thời gian chạy" />
        </div>
        {m && (
          <>
            <div className="grid grid--3" style={{ gridTemplateColumns: 'repeat(3, 1fr)' }}>
              <Stat value={m.tp} label="Đúng (TP)" /><Stat value={m.fp} label="Báo nhầm (FP)" /><Stat value={m.fn} label="Bỏ sót (FN)" />
            </div>
            <p className="muted" style={{ fontSize: 14 }}>Precision {pct(m.precision, 1)} · Recall {pct(m.recall, 1)} · F1 {pct(m.f1, 1)} (khớp cùng lớp, IoU ≥ 0,5)</p>
          </>
        )}
        <p><b>Số lá theo lớp: </b>{classes.length ? classes.join(' · ') : 'không có hộp nào'}</p>
        <div className="btn-row">
          <button className="btn btn--secondary" onClick={() => downloadPng(img.current!, svg.current!, run.image.width, run.image.height, 'ket_qua.png')}><DownloadOutlined /> Tải ảnh</button>
          {run.export_json && <button className="btn btn--secondary" onClick={() => saveText(run.export_json!, 'ket_qua.json', 'application/json')}><DownloadOutlined /> Tải JSON</button>}
        </div>
      </div>
      <div style={{ gridColumn: '1 / -1' }}>
        <h3 style={{ marginBottom: 12 }}>Chi tiết từng hộp</h3>
        <Table size="small" pagination={false} dataSource={rows} scroll={{ x: 640 }} columns={[
          { title: '#', dataIndex: 'n', width: 56 }, { title: 'Lớp', dataIndex: 'name' }, { title: 'Độ tin cậy', dataIndex: 'conf' },
          { title: 'Kết quả', dataIndex: 'status' }, { title: 'IoU với nhãn', dataIndex: 'iou' }, { title: 'Hộp (x1, y1, x2, y2)', dataIndex: 'xyxy' },
        ]} />
      </div>
    </div>
  )
}
