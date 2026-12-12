import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Input, Modal, Select, Spin } from 'antd'
import { api, type DiseaseClass } from '../api'
import { Chip, PageHead } from '../components/bits'

/** UC06 Tra cứu lớp bệnh. */
export default function Classes() {
  const { data, isLoading } = useQuery({ queryKey: ['classes'], queryFn: api.classes })
  const [plant, setPlant] = useState('all')
  const [state, setState] = useState('all')
  const [q, setQ] = useState('')
  const [open, setOpen] = useState<DiseaseClass | null>(null)
  if (isLoading || !data) return <div className="page wrap"><Spin /></div>

  const plants = [...new Set(data.map((c) => c.plant))].sort()
  const shown = data.filter((c) => (plant === 'all' || c.plant === plant) && (state === 'all' || c.is_healthy === (state === 'healthy'))
    && (!q || c.name_vi.toLowerCase().includes(q.toLowerCase())))

  return (
    <div className="page wrap">
      <PageHead title="Lớp bệnh" lead="28 lớp mà model nhận diện được. Chỉ số lớp trùng với đầu ra của model." />
      <div className="grid grid--3" style={{ marginBottom: 16 }}>
        <div className="field"><label htmlFor="pl">Loại cây</label><Select id="pl" value={plant} onChange={setPlant} options={[{ value: 'all', label: 'Tất cả' }, ...plants.map((p) => ({ value: p, label: p }))]} /></div>
        <div className="field"><label htmlFor="st">Tình trạng</label><Select id="st" value={state} onChange={setState} options={[{ value: 'all', label: 'Tất cả' }, { value: 'healthy', label: 'Khỏe' }, { value: 'sick', label: 'Bệnh' }]} /></div>
        <div className="field"><label htmlFor="qq">Tìm theo tên</label><Input id="qq" allowClear value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ví dụ: cà chua, gỉ sắt, mốc sương" /></div>
      </div>
      <p className="muted" style={{ marginBottom: 24 }}>{shown.length} / {data.length} lớp</p>
      <div className="grid grid--4">
        {shown.map((c) => (
          <button key={c.id} className="card card--link" style={{ textAlign: 'left', color: 'inherit', cursor: 'pointer', padding: 0, font: 'inherit' }} onClick={() => setOpen(c)} aria-label={`Chi tiết ${c.name_vi}`}>
            <div className="frame" style={{ borderRadius: '20px 20px 0 0' }}><img src={c.image} alt="" loading="lazy" style={{ aspectRatio: '4/3', objectFit: 'cover' }} /></div>
            <div style={{ padding: 16, display: 'grid', gap: 8 }}>
              <b>{c.name_vi}</b>
              <span className="muted mono" style={{ fontSize: 13 }}>#{c.id}</span>
              <span style={{ display: 'flex', gap: 8 }}><Chip kind="info">{c.plant}</Chip><Chip kind={c.is_healthy ? 'ok' : 'bad'}>{c.is_healthy ? 'Khỏe' : 'Bệnh'}</Chip></span>
            </div>
          </button>
        ))}
      </div>
      <Modal open={!!open} onCancel={() => setOpen(null)} footer={null} title={open ? `${open.name_vi}` : ''} width={640}>
        {open && (
          <div style={{ display: 'grid', gap: 16 }}>
            <img src={open.image} alt={`Ảnh ví dụ ${open.name_vi}`} style={{ width: '100%', borderRadius: 12 }} />
            <p>{open.description ?? 'Chưa có mô tả.'}</p>
            <div><h3 style={{ fontSize: 16, marginBottom: 4 }}>Gợi ý xử lý</h3><p>{open.treatment ?? 'Chưa có (quản trị viên bổ sung).'}</p></div>
          </div>
        )}
      </Modal>
    </div>
  )
}
