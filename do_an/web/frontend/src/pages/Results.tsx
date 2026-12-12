import { useQuery } from '@tanstack/react-query'
import { Spin } from 'antd'
import { api } from '../api'
import { PageHead, Stat } from '../components/bits'

/** UC05 Kết quả thực nghiệm: các hình do nhóm vẽ từ log. */
export default function Results() {
  const { data, isLoading } = useQuery({ queryKey: ['results'], queryFn: api.results })
  if (isLoading || !data) return <div className="page wrap"><Spin /></div>
  return (
    <div className="page wrap">
      <PageHead title="Kết quả thực nghiệm" lead="Các hình do nhóm vẽ từ log thực nghiệm." />
      <div className="grid grid--3" style={{ marginBottom: 8 }}>{data.headline.map((h) => <Stat key={h.value} value={h.value} label={h.label} />)}</div>
      <p className="muted" style={{ marginBottom: 48 }}>{data.note}</p>
      {data.figures.length === 0 && <p className="muted">Chưa có hình. Chép file PNG/JPG/SVG vào do_an/web/figures/ (xem README).</p>}
      <div style={{ display: 'grid', gap: 24 }}>
        {data.figures.map((f) => (
          <figure key={f.name} className="card" style={{ margin: 0, display: 'grid', gap: 12 }}>
            <h2 style={{ fontSize: 24 }}>{f.title}</h2>
            {f.text && <p className="muted measure">{f.text}</p>}
            <div className="frame" style={{ background: '#fff' }}><img src={f.url} alt={f.title} loading="lazy" /></div>
          </figure>
        ))}
      </div>
    </div>
  )
}
