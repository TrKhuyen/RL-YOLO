import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Select, Spin, Table } from 'antd'
import { Link, useNavigate } from 'react-router-dom'
import { api, num } from '../api'
import { PageHead, Stat } from '../components/bits'

/** UC10 Lịch sử nhận diện · lọc theo vườn (UC17) · UC15 phản hồi. */
export default function History() {
  const navigate = useNavigate()
  const [page, setPage] = useState(0)
  const [garden, setGarden] = useState<number | undefined>()
  const gardens = useQuery({ queryKey: ['gardens'], queryFn: api.gardens })
  const list = useQuery({ queryKey: ['sessions', page, garden], queryFn: () => api.sessions(page, garden) })
  const total = list.data?.total ?? 0
  return (
    <div className="page wrap">
      <PageHead title="Lịch sử nhận diện" lead="Các lần bạn đã chạy nhận diện. Xem lại không chạy lại model." />
      <div className="grid grid--2" style={{ alignItems: 'end', marginBottom: 24, gridTemplateColumns: '200px 1fr' }}>
        <Stat value={total} label="tổng số lần" />
        {!!gardens.data?.length && <div className="field" style={{ maxWidth: 320, marginBottom: 0 }}><label htmlFor="gf">Lọc theo vườn</label>
          <Select id="gf" allowClear placeholder="Tất cả" value={garden} onChange={(v) => { setGarden(v); setPage(0) }} options={gardens.data.map((g) => ({ value: g.id, label: g.name }))} /></div>}
      </div>
      {list.isLoading ? <Spin /> : total === 0 ? (
        <div className="card"><p>Bạn chưa có lịch sử nhận diện. Hãy vào trang Nhận diện và bấm Chạy.</p><p style={{ marginTop: 12 }}><Link className="btn btn--primary" to="/nhan-dien">Nhận diện lá bệnh</Link></p></div>
      ) : (
        <Table size="middle" rowKey="id" dataSource={list.data?.items} scroll={{ x: 900 }}
          pagination={{ current: page + 1, pageSize: list.data?.page_size ?? 10, total, showSizeChanger: false, onChange: (p) => setPage(p - 1) }}
          onRow={(r) => ({ onClick: () => navigate(`/lich-su/${r.id}`), style: { cursor: 'pointer' } })}
          columns={[
            { title: 'ID', dataIndex: 'id', width: 70 },
            { title: 'Thời gian', dataIndex: 'created_at', render: (v: string) => new Date(v).toLocaleString('vi-VN') },
            { title: 'Ảnh', dataIndex: 'image_name', ellipsis: true },
            { title: 'Vườn', dataIndex: 'garden', render: (v) => v ?? '—' },
            { title: 'Số hộp', dataIndex: 'num_boxes', width: 90 },
            { title: 'Lá bệnh', dataIndex: 'num_diseased', width: 90, render: (v) => v ?? '—' },
            { title: 'Nhãn thật', dataIndex: 'has_ground_truth', width: 100, render: (v) => (v ? 'Có' : 'Không') },
            { title: 'TP / FP / FN', width: 120, render: (_, r) => (r.tp != null ? `${r.tp} / ${r.fp} / ${r.fn}` : '—') },
            { title: 'Conf / NMS', width: 120, render: (_, r) => `${num(r.conf)} / ${num(r.iou)}` },
            { title: 'Phản hồi', dataIndex: 'feedback_count', width: 100 },
            { title: 'Lô', dataIndex: 'batch_id', width: 70, render: (v) => (v ? `#${v}` : '') },
          ]} />
      )}
      {total > 0 && <p className="muted" style={{ marginTop: 16 }}>Bấm một dòng để xem chi tiết.</p>}
    </div>
  )
}
