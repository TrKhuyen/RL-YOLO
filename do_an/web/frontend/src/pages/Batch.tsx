import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Alert, Progress, Slider, Table, Input } from 'antd'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, errText, num, pct } from '../api'
import BoxImage, { classColor, toDraw } from '../components/BoxImage'
import { PageHead, Stat } from '../components/bits'
import GardenPicker from '../components/GardenPicker'
import { useMe, useMeta } from '../hooks'
import { useColors } from '../theme'
import { SavedLine } from './Detect'

/** UC13 Nhận diện hàng loạt: nhiều ảnh hoặc một file zip, bảng tổng hợp, xuất CSV. */
export default function Batch() {
  const { user } = useMe()
  const meta = useMeta().data
  const c = useColors()
  const gardens = useQuery({ queryKey: ['gardens'], queryFn: api.gardens, enabled: !!user })
  const [files, setFiles] = useState<File[]>([])
  const [conf, setConf] = useState(0.25)
  const [iou, setIou] = useState(0.6)
  const [garden, setGarden] = useState<number | undefined>()
  const [name, setName] = useState('')
  const [job, setJob] = useState<string | null>(null)
  const [jobGarden, setJobGarden] = useState<number | undefined>()
  const [sel, setSel] = useState(0)

  const start = useMutation({
    mutationFn: () => {
      const f = new FormData()
      files.forEach((x) => f.append('files', x))
      f.set('conf', String(conf)); f.set('iou', String(iou))
      if (user && garden != null) f.set('garden_id', String(garden))
      if (user && name) f.set('name', name)
      return api.startBatch(f)
    },
    onSuccess: (r) => { setJob(r.job_id); setJobGarden(user ? garden : undefined); setSel(0) },
  })
  const status = useQuery({ queryKey: ['batch', job], queryFn: () => api.batch(job!), enabled: !!job, refetchInterval: (q) => (q.state.data?.status === 'running' || !q.state.data ? 1000 : false) })
  const st = status.data
  const qc = useQueryClient()
  useEffect(() => {   // lô đã lưu: làm mới vườn và lịch sử
    if (st?.saved_batch_id) for (const k of ['gardens', 'timeline', 'garden-images', 'sessions']) qc.invalidateQueries({ queryKey: [k] })
  }, [st?.saved_batch_id, qc])
  const running = start.isPending || st?.status === 'running'
  const s = st?.summary
  const items = st?.items ?? []
  const pick = items[sel]?.ok ? items[sel] : items.find((i) => i.ok)

  return (
    <div className="page wrap">
      <PageHead title="Nhận diện hàng loạt" lead={`Tải cả loạt ảnh của một vườn (tối đa ${meta?.max_batch ?? 100} ảnh, hoặc một file .zip) để biết nhanh bao nhiêu lá bị bệnh và bệnh nào gặp nhiều nhất.`} />
      <div className="split">
        <div style={{ display: 'grid', gap: 16 }}>
          <div className="field"><label htmlFor="files">Ảnh lá (JPG, PNG) hoặc file ZIP chứa ảnh</label>
            <input id="files" type="file" multiple accept=".jpg,.jpeg,.png,.zip" onChange={(e) => setFiles([...(e.target.files ?? [])])} /></div>
          <p className="muted" style={{ fontSize: 14 }}>Mỗi ảnh tối đa {meta?.max_upload_mb ?? 10} MB. Ảnh lớn được thu về cạnh dài {meta?.batch_max_side ?? 1280} px trước khi nhận diện (model vẫn chạy ở {meta?.imgsz ?? 640} px). {files.length > 0 && `Đã chọn ${files.length} file.`}</p>
        </div>
        <div style={{ display: 'grid', gap: 16 }}>
          <div><div className="label">Ngưỡng tin cậy: {num(conf)}</div><Slider min={0.01} max={0.95} step={0.01} value={conf} onChange={setConf} aria-label="Ngưỡng tin cậy" /></div>
          <div><div className="label">NMS IoU: {num(iou)}</div><Slider min={0.3} max={0.9} step={0.05} value={iou} onChange={setIou} aria-label="NMS IoU" /></div>
          {user ? (
            <>
              <GardenPicker label="Lưu cả lô vào vườn (không bắt buộc)" value={garden} onChange={setGarden} />
              <div className="field"><label htmlFor="bn">Tên đợt kiểm tra</label><Input id="bn" value={name} onChange={(e) => setName(e.target.value)} placeholder="Ví dụ: Kiểm tra sáng 02/12" /></div>
            </>
          ) : <p className="muted" style={{ fontSize: 14 }}>Bạn đang là khách: kết quả không được lưu. <Link className="link" to="/tai-khoan">Đăng nhập</Link> để lưu lô vào lịch sử và vườn.</p>}
          <button className="btn btn--primary" disabled={!files.length || running} onClick={() => start.mutate()}>{running ? 'Đang chạy…' : 'Chạy nhận diện hàng loạt'}</button>
          {start.error && <Alert type="error" showIcon message={errText(start.error)} />}
        </div>
      </div>

      {job && st && (
        <section style={{ marginTop: 64, borderTop: '1px solid var(--line)', paddingTop: 48, display: 'grid', gap: 32 }} aria-live="polite">
          {st.status === 'running' && <div><Progress percent={Math.round(st.progress * 100)} strokeColor={c.accent} /><span className="muted">{st.message}</span></div>}
          {st.status === 'error' && <Alert type="error" showIcon message={st.message} />}
          {st.notes.map((n) => <Alert key={n} type="warning" showIcon message={n} />)}
          {s && (
            <>
              <div className="stats">
                <Stat value={s.n_images - s.n_failed} label={`ảnh đã nhận diện${s.n_failed ? ` · ${s.n_failed} lỗi` : ''}`} />
                <Stat value={s.n_boxes} label="lá phát hiện" />
                <Stat value={s.n_diseased} label="lá bệnh" />
                <Stat value={pct(s.ratio)} label={`tỉ lệ lá bệnh · ${(s.total_ms / 1000).toFixed(1).replace('.', ',')} giây xử lý`} />
              </div>
              {st.saved_batch_id && <Alert type="success" showIcon message={<SavedLine what={`Đã lưu lô #${st.saved_batch_id} vào lịch sử`} garden={gardens.data?.find((g) => g.id === jobGarden)} />} />}
              <p className="muted" style={{ fontSize: 14 }}>Số liệu theo dự đoán của model ở ngưỡng đã chọn, không phải nhãn của chuyên gia.</p>
              <div className="split" style={{ gridTemplateColumns: '1fr 1.4fr' }}>
                <div>
                  <h2 style={{ fontSize: 24, marginBottom: 16 }}>Bệnh gặp nhiều nhất</h2>
                  {s.by_class.length ? (
                    <div style={{ width: '100%', height: 36 * s.by_class.length + 40 }} role="img" aria-label="Biểu đồ số lá theo bệnh">
                      <ResponsiveContainer>
                        <BarChart data={s.by_class.map(([n, c]) => ({ n, c }))} layout="vertical" margin={{ left: 0, right: 16 }}>
                          <CartesianGrid horizontal={false} stroke={c.line} />
                          <XAxis type="number" allowDecimals={false} stroke={c.muted} /><YAxis type="category" dataKey="n" width={170} stroke={c.muted} tick={{ fill: c.ink, fontSize: 13 }} />
                          <Tooltip cursor={{ fill: c.hover }} contentStyle={{ background: c.surface, border: `1px solid ${c.lineStrong}`, borderRadius: 8, color: c.ink }} />
                          <Bar dataKey="c" name="Số lá" fill={c.accent} radius={[0, 4, 4, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  ) : <Alert type="success" showIcon message="Không phát hiện lá bệnh nào trong lô này." />}
                </div>
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
                    <h2 style={{ fontSize: 24 }}>Từng ảnh</h2>
                    <a className="btn btn--secondary" href={`/api/batches/jobs/${job}/csv`}>Tải bảng CSV</a>
                  </div>
                  <Table size="small" rowKey="index" dataSource={items} pagination={{ pageSize: 8, hideOnSinglePage: true }} scroll={{ x: 560 }}
                    onRow={(r) => ({ onClick: () => setSel(r.index), style: { cursor: 'pointer' } })} rowClassName={(r) => (r.index === sel ? 'row-active' : '')}
                    columns={[{ title: 'Ảnh', dataIndex: 'name', ellipsis: true }, { title: 'Số lá', dataIndex: 'n_boxes', width: 80 }, { title: 'Lá bệnh', dataIndex: 'n_diseased', width: 90 },
                      { title: 'Tỉ lệ', width: 80, render: (_, r) => (r.ok && r.n_boxes ? pct(r.n_diseased / r.n_boxes) : '—') },
                      { title: 'Bệnh chính', dataIndex: 'main_disease', render: (v, r) => v ?? (r.ok ? '—' : <span style={{ color: 'var(--bad)' }}>{r.error}</span>) },
                      { title: 'ms', width: 70, render: (_, r) => (r.ms != null ? Math.round(r.ms) : '') }]} />
                </div>
              </div>
              {pick && (
                <div style={{ display: 'grid', gap: 12 }}>
                  <h2 style={{ fontSize: 24 }}>{pick.name} · {pick.n_boxes} lá, {pick.n_diseased} lá bệnh</h2>
                  <div style={{ maxWidth: 820 }}><BoxImage src={`/api/batches/jobs/${job}/items/${pick.index}/image`} width={pick.width!} height={pick.height!} alt={pick.name}
                    boxes={pick.boxes.map((b) => toDraw(b, classColor(b.cls), `${b.name} ${num(b.conf)}`))} /></div>
                </div>
              )}
              <div>
                <h2 style={{ fontSize: 24, marginBottom: 16 }}>Toàn bộ ảnh</h2>
                <div className="grid grid--4" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))' }}>
                  {items.filter((i) => i.ok).slice(0, 24).map((i) => (
                    <button key={i.index} className="thumb" aria-pressed={i.index === pick?.index} onClick={() => setSel(i.index)}>
                      <BoxImage src={`/api/batches/jobs/${job}/items/${i.index}/image`} width={i.width!} height={i.height!} alt={i.name} boxes={i.boxes.map((b) => toDraw(b, classColor(b.cls)))} />
                      <span>{i.name} · {i.n_diseased}/{i.n_boxes}</span>
                    </button>
                  ))}
                </div>
                {items.filter((i) => i.ok).length > 24 && <p className="muted" style={{ marginTop: 12 }}>Hiện 24 / {items.filter((i) => i.ok).length} ảnh. Xem từng ảnh bằng cách chọn dòng trong bảng.</p>}
              </div>
            </>
          )}
        </section>
      )}
    </div>
  )
}
