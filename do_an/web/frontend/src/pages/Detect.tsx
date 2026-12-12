import { useEffect, useMemo, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Alert, Checkbox, Collapse, Slider } from 'antd'
import { Link, useSearchParams } from 'react-router-dom'
import { api, errText, type Run } from '../api'
import { PageHead } from '../components/bits'
import Camera from '../components/Camera'
import GardenPicker from '../components/GardenPicker'
import RunView from '../components/RunView'
import { useMe, useMeta } from '../hooks'

type Source = 'sample' | 'upload' | 'camera'

/** UC02 nhận diện · UC03 đối chiếu nhãn · UC04 tải kết quả · UC14 camera. Phản hồi (UC15) làm ở trang Lịch sử. */
export default function Detect() {
  const { user } = useMe()
  const meta = useMeta().data
  const qc = useQueryClient()
  const samples = useQuery({ queryKey: ['samples'], queryFn: api.samples })
  const gardens = useQuery({ queryKey: ['gardens'], queryFn: api.gardens, enabled: !!user })
  const [params] = useSearchParams()
  const [source, setSource] = useState<Source>('sample')
  const [sample, setSample] = useState<string | undefined>(params.get('mau') ?? undefined)
  const [useLabel, setUseLabel] = useState(true)
  const [file, setFile] = useState<File | null>(null)
  const [label, setLabel] = useState<File | null>(null)
  const [conf, setConf] = useState(0.25)
  const [iou, setIou] = useState(0.6)
  const [garden, setGarden] = useState<number | undefined>()
  const [done, setDone] = useState<{ run: Run; src: string; conf: number; iou: number; garden?: number } | null>(null)

  useEffect(() => { if (meta) { setConf(meta.default_conf); setIou(meta.default_iou) } }, [meta])
  useEffect(() => { if (!sample && samples.data?.length) setSample(samples.data[0].name) }, [samples.data, sample])

  const fileUrl = useMemo(() => (file ? URL.createObjectURL(file) : null), [file])
  useEffect(() => () => { if (fileUrl) URL.revokeObjectURL(fileUrl) }, [fileUrl])
  const picked = source === 'sample' ? samples.data?.find((s) => s.name === sample) : null
  const previewSrc = source === 'sample' ? picked?.url : fileUrl
  const ready = source === 'sample' ? !!picked : !!file

  const detect = useMutation({
    mutationFn: () => {
      const f = new FormData()
      if (source === 'sample') { f.set('sample', sample!); f.set('use_sample_label', String(useLabel)) }
      else { f.set('image', file!); if (label && source === 'upload') f.set('label', label) }
      f.set('conf', String(conf)); f.set('iou', String(iou))
      if (garden != null && user) f.set('garden_id', String(garden))
      return api.detect(f)
    },
    onSuccess: (run) => {
      setDone({ run, src: previewSrc!, conf, iou, garden: user ? garden : undefined })
      if (run.session_id) for (const k of ['gardens', 'timeline', 'garden-images', 'sessions']) qc.invalidateQueries({ queryKey: [k] })
    },
  })

  const saved = done?.run.session_id ?? null
  const changed = done && (done.conf !== conf || done.iou !== iou)

  return (
    <div className="page wrap">
      <PageHead title="Nhận diện bệnh lá" lead={meta ? `Model: ${meta.model_name} · mAP50–95 validation ${meta.model_val_map.toFixed(2).replace('.', ',')}%` : undefined} />
      {meta && !meta.model_ready && <Alert type="error" showIcon style={{ marginBottom: 24 }} message="Chưa có file model" description="Đặt best.pt (Hybrid) ở thư mục gốc repo hoặc D:\DoAn\weights\yolov8n\hybrid_best.pt rồi khởi động lại server (xem README)." />}

      <div className="split">
        <section aria-labelledby="s1" style={{ display: 'grid', gap: 16 }}>
          <h2 id="s1" style={{ fontSize: 24 }}>1. Chọn ảnh</h2>
          <div className="seg" role="group" aria-label="Nguồn ảnh">
            {([['sample', 'Ảnh mẫu'], ['upload', 'Tải ảnh lên'], ['camera', 'Chụp ảnh']] as const).map(([k, t]) =>
              <button key={k} aria-pressed={source === k} onClick={() => { setSource(k); setFile(null); setLabel(null) }}>{t}</button>)}
          </div>
          {source === 'sample' && (
            <>
              <div className="thumbs">
                {samples.data?.map((s) => (
                  <button key={s.name} className="thumb" aria-pressed={s.name === sample} onClick={() => setSample(s.name)}>
                    <img src={s.url} alt={s.name} loading="lazy" /><span>{s.name}</span>
                  </button>
                ))}
              </div>
              {picked?.has_label && <Checkbox checked={useLabel} onChange={(e) => setUseLabel(e.target.checked)}>Dùng nhãn thật đi kèm ảnh mẫu (đối chiếu đúng / sai)</Checkbox>}
              <p className="muted" style={{ fontSize: 14 }}>Ảnh mẫu lấy từ tập test của đề tài.</p>
            </>
          )}
          {source === 'upload' && (
            <div style={{ display: 'grid', gap: 16 }}>
              <div className="field"><label htmlFor="img">Ảnh lá (JPG/PNG, tối đa {meta?.max_upload_mb ?? 10} MB)</label>
                <input id="img" type="file" accept=".jpg,.jpeg,.png" onChange={(e) => setFile(e.target.files?.[0] ?? null)} /></div>
              <div className="field"><label htmlFor="lab">Nhãn YOLO .txt (không bắt buộc, để đối chiếu đúng / sai)</label>
                <input id="lab" type="file" accept=".txt" onChange={(e) => setLabel(e.target.files?.[0] ?? null)} /></div>
            </div>
          )}
          {source === 'camera' && (file ? <p className="muted">Đã chụp {file.name}. Bấm Chạy nhận diện, hoặc <button className="link" style={{ background: 'none', border: 0, color: 'inherit', cursor: 'pointer', padding: 0 }} onClick={() => setFile(null)}>chụp lại</button>.</p> : <Camera onCapture={setFile} />)}
          {source !== 'sample' && fileUrl && <img src={fileUrl} alt="Ảnh đã chọn" style={{ maxWidth: '100%', borderRadius: 12 }} />}
        </section>

        <section aria-labelledby="s2" style={{ display: 'grid', gap: 16 }}>
          <h2 id="s2" style={{ fontSize: 24 }}>2. Ngưỡng</h2>
          <div><div className="label">Ngưỡng tin cậy (confidence): {conf.toFixed(2).replace('.', ',')}</div>
            <Slider min={0.01} max={0.95} step={0.01} value={conf} onChange={setConf} aria-label="Ngưỡng tin cậy" /></div>
          <div><div className="label">NMS IoU: {iou.toFixed(2).replace('.', ',')}</div>
            <Slider min={0.3} max={0.9} step={0.05} value={iou} onChange={setIou} aria-label="NMS IoU" /></div>
          <Collapse ghost items={[{ key: 'h', label: 'Hai ngưỡng này là gì?', children: (
            <div className="muted" style={{ display: 'grid', gap: 12 }}>
              <p><b style={{ color: 'var(--p-ink)' }}>Ngưỡng tin cậy.</b> Với mỗi hộp, model cho một điểm 0–1: chắc bao nhiêu rằng trong hộp có lá thuộc lớp đó. Hộp thấp hơn ngưỡng bị bỏ. Ngưỡng cao (0,5): ít báo nhầm nhưng dễ bỏ sót lá. Ngưỡng thấp (0,1): ít bỏ sót nhưng nhiều báo nhầm.</p>
              <p><b style={{ color: 'var(--p-ink)' }}>NMS IoU.</b> Model thường báo nhiều hộp gần trùng nhau cho một lá. NMS giữ hộp điểm cao nhất rồi xóa các hộp cùng lớp chồng lên nó nhiều hơn mức này. IoU thấp (0,3): ít hộp trùng nhưng hai lá sát nhau có thể bị gộp. IoU cao (0,9): dễ có nhiều hộp cho một lá.</p>
              <p>Mặc định 0,25 và 0,60 là tham số lúc chấm điểm model trong báo cáo.</p>
            </div>) }]} />
          {user && <GardenPicker label="Lưu vào vườn (không bắt buộc)" value={garden} onChange={setGarden} />}
          <button className="btn btn--primary" disabled={!ready || detect.isPending || meta?.model_ready === false} onClick={() => detect.mutate()}>
            {detect.isPending ? 'Đang chạy model…' : 'Chạy nhận diện'}
          </button>
          {detect.isPending && <span className="muted" style={{ fontSize: 14 }}>Lần đầu mất vài giây để nạp model.</span>}
          {!user && <p className="muted" style={{ fontSize: 14 }}>Bạn đang là khách: kết quả không được lưu. <Link className="link" to="/tai-khoan">Đăng nhập</Link> để lưu vào lịch sử.</p>}
          {detect.error && <Alert type="error" showIcon message={errText(detect.error)} />}
        </section>
      </div>

      {done && (
        <section aria-labelledby="kq" style={{ marginTop: 64, borderTop: '1px solid var(--line)', paddingTop: 48 }}>
          <h2 id="kq" style={{ marginBottom: 24 }}>Kết quả</h2>
          {changed && <Alert type="info" showIcon style={{ marginBottom: 16 }} message="Bạn đã đổi ngưỡng. Bấm Chạy nhận diện để cập nhật." />}
          {saved && user && <Alert type="success" showIcon style={{ marginBottom: 16 }} message={<SavedLine garden={gardens.data?.find((g) => g.id === done.garden)} />} />}
          {done.run.label_error && <Alert type="warning" showIcon style={{ marginBottom: 16 }} message={`File nhãn sai định dạng — ${done.run.label_error}. Chỉ hiển thị dự đoán.`} />}
          <RunView run={done.run} src={done.src} />
          {saved && user && (
            <div className="card" style={{ marginTop: 32, display: 'flex', gap: 16, alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap' }}>
              <span>Mô hình khoanh đúng hay sai? Đánh giá từng hộp, khoanh thêm lá bị bỏ sót để giúp cải thiện mô hình (không bắt buộc).</span>
              <Link className="btn btn--secondary" to={`/lich-su/${saved}/phan-hoi`}>Phản hồi kết quả</Link>
            </div>
          )}
          {!user && <p className="muted" style={{ marginTop: 24 }}>Đăng nhập để lưu kết quả và gửi phản hồi Đúng / Sai cho từng hộp.</p>}
        </section>
      )}
    </div>
  )
}

/** Dòng xác nhận đã lưu, kèm liên kết tới vườn (mở thẳng lưới ảnh của vườn). */
export function SavedLine({ garden, what = 'Đã lưu vào lịch sử' }: { garden?: { id: number; name: string }; what?: string }) {
  return garden
    ? <span>{what} và vườn <b>{garden.name}</b>. <Link className="link" to={`/vuon?id=${garden.id}`}>Xem ảnh trong vườn</Link></span>
    : <span>{what}. <Link className="link" to="/lich-su">Xem lịch sử</Link></span>
}
