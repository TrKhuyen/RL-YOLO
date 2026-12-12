import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { App, Alert, Form, Input, Modal, Pagination, Spin, Table } from 'antd'
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, errText, pct, type Garden, type GardenCard, type Timeline } from '../api'
import { Chip, PageHead, Stat } from '../components/bits'
import { useColors } from '../theme'

type Point = Timeline['points'][number]
const PAGE = 24
const CARDS = 9
// so khớp không dấu, không phân biệt hoa thường: "ca chua" tìm ra "Cà chua"
const fold = (t: string | null) => (t ?? '').normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/đ/gi, 'd').toLowerCase()

/** UC17 Quản lý vườn: diễn biến tỉ lệ lá bệnh theo thời gian (BR12, BR13) và các ảnh đã nhận diện của vườn. */
export default function Gardens() {
  const { modal, message } = App.useApp()
  const qc = useQueryClient()
  const c = useColors()
  const [params, setParams] = useSearchParams()
  const sel = params.get('id') ? Number(params.get('id')) : null           // vườn đang mở, lấy từ đường dẫn /vuon?id=
  const [edit, setEdit] = useState<Garden | 'new' | null>(null)
  // đợt đang lọc nằm trên đường dẫn (/vuon?id=1&dot=4) để từ trang chi tiết ảnh bấm Quay lại vẫn giữ bộ lọc
  const dot = params.get('dot') ? Number(params.get('dot')) : null
  const [page, setPage] = useState(1)
  const [q, setQ] = useState('')
  const [cardPage, setCardPage] = useState(1)
  const navigate = useNavigate()
  const [form] = Form.useForm()
  const galleryRef = useRef<HTMLElement>(null)

  const cards = useQuery({ queryKey: ['gardens'], queryFn: api.gardens, staleTime: 0 })
  const tl = useQuery({ queryKey: ['timeline', sel], queryFn: () => api.timeline(sel!), enabled: sel != null, staleTime: 0 })
  const images = useQuery({
    queryKey: ['garden-images', sel, dot, page],
    queryFn: () => api.sessions(page - 1, sel!, { batchId: dot ?? undefined, size: PAGE }),
    enabled: sel != null, staleTime: 0,
  })

  // Đổi vườn thì bỏ bộ lọc, về trang 1.
  useEffect(() => { setPage(1) }, [sel])

  const select = (id: number | null) => setParams(id == null ? {} : { id: String(id) })
  const openImage = (id: number) => navigate(`/lich-su/${id}`)
  const setDot = (b: number | null) => { setParams(b == null ? { id: String(sel) } : { id: String(sel), dot: String(b) }); setPage(1) }
  const save = useMutation({
    mutationFn: (v: { name: string; location?: string; note?: string }) => api.saveGarden(v, edit && edit !== 'new' ? edit.id : undefined),
    onSuccess: (r) => { setEdit(null); select(r.id); qc.invalidateQueries({ queryKey: ['gardens'] }); qc.invalidateQueries({ queryKey: ['timeline'] }) },
  })
  const del = useMutation({ mutationFn: (id: number) => api.deleteGarden(id), onSuccess: () => { select(null); qc.invalidateQueries({ queryKey: ['gardens'] }); message.success('Đã xóa vườn') }, onError: (e) => message.error(errText(e)) })
  const open = (g: Garden | 'new') => { setEdit(g); form.setFieldsValue(g === 'new' ? { name: '', location: '', note: '' } : g) }

  const g = cards.data?.find((x) => x.id === sel)
  // shortcut: lọc và chia trang ở trình duyệt vì API trả hết vườn một lần; khi mỗi người có hàng trăm vườn thì chuyển sang tìm/phân trang ở API
  const found = (cards.data ?? []).filter((x) => [x.name, x.plants.join(' '), x.location].some((t) => fold(t).includes(fold(q.trim()))))
  const shown = found.slice((cardPage - 1) * CARDS, cardPage * CARDS)
  const pts = tl.data?.points ?? []
  const rated = pts.filter((p) => p.ratio != null)
  const batchLabel = new Map(pts.filter((p) => p.batch_id).map((p) => [p.batch_id!, p.label]))
  const filter = dot != null ? { batchId: dot, label: batchLabel.get(dot) ?? `Lô #${dot}` } : null
  const toGallery = () => setTimeout(() => galleryRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 50)

  /** Bấm một lần kiểm tra (trên biểu đồ hoặc trong bảng): lô thì lọc lưới ảnh, ảnh lẻ thì mở luôn ảnh đó. */
  const pickPoint = (p: Point) => {
    if (p.batch_id) { setDot(p.batch_id); toGallery() }
    else if (p.session_id) openImage(p.session_id)
  }

  return (
    <div className="page wrap">
      {sel == null ? (<>
      <PageHead title="Vườn của tôi" lead="Lưu các lần nhận diện vào từng vườn để xem bệnh lan rộng hay giảm đi sau khi xử lý, và xem lại mọi ảnh đã chụp trong vườn.">
        <div><button className="btn btn--primary" onClick={() => open('new')}>Thêm vườn</button></div>
      </PageHead>
      {cards.isLoading && <Spin />}
      {cards.data?.length === 0 && <div className="card">Chưa có vườn nào. Bấm Thêm vườn, hoặc tạo vườn ngay khi chạy nhận diện (trang Nhận diện hoặc Hàng loạt, nút “Vườn mới”).</div>}
      {!!cards.data?.length && (
        <Input.Search allowClear placeholder="Tìm theo tên vườn, loại cây hoặc vị trí" style={{ maxWidth: 420, marginBottom: 24 }}
          value={q} onChange={(e) => { setQ(e.target.value); setCardPage(1) }} aria-label="Tìm vườn" />
      )}
      {!!cards.data?.length && found.length === 0 && <p className="muted">Không có vườn nào khớp “{q}”.</p>}
      <div className="grid grid--3">
        {shown.map((x: GardenCard) => (
          <button key={x.id} className="card card--link garden-card" onClick={() => { select(x.id); window.scrollTo(0, 0) }}>
            <div><b>{x.name}</b>{x.plants.length > 0 && <span className="muted"> · {x.plants.join(', ')}</span>}</div>
            <div className="muted" style={{ fontSize: 14 }}>{x.location || 'Chưa ghi vị trí'} · {x.n_images} ảnh, {x.n_points} lần kiểm tra</div>
            <Stat value={pct(x.last_ratio)} label={`lá bệnh ở lần gần nhất${x.last_when ? ` · ${new Date(x.last_when).toLocaleDateString('vi-VN')}` : ''}`} />
            {x.alert && <div><Chip kind="bad">Cảnh báo: {x.alert}</Chip></div>}
            {x.main && <span className="muted" style={{ fontSize: 14 }}>Bệnh gặp nhiều nhất: {x.main}</span>}
            <span className="link" style={{ justifySelf: 'start' }}>Xem ảnh và diễn biến</span>
          </button>
        ))}
      </div>
      {found.length > CARDS && <Pagination style={{ marginTop: 24 }} current={cardPage} pageSize={CARDS} total={found.length} onChange={(p) => { setCardPage(p); window.scrollTo(0, 0) }} showSizeChanger={false} />}
      </>) : (<>
      <div style={{ marginBottom: 16 }}><Link className="link" to="/vuon">← Tất cả vườn</Link></div>
      {cards.isLoading && <Spin />}
      {cards.data && !g && <div className="card">Không có vườn này (có thể đã bị xóa).</div>}
      </>)}

      {g && (
        <section style={{ display: 'grid', gap: 24 }}>
          <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap', justifyContent: 'space-between' }}>
            <h1 style={{ fontSize: 'clamp(28px, 4vw, 40px)' }}>{g.name}{g.plants.length > 0 && <span className="muted"> · {g.plants.join(', ')}</span>}{g.location && <span className="muted" style={{ fontSize: '0.5em', display: 'block', fontWeight: 400 }}>{g.location}</span>}</h1>
            <div className="btn-row">
              <Link className="btn btn--primary" to={`/nhan-dien?vuon=${g.id}`}>Nhận diện ảnh vào vườn này</Link>
              <Link className="btn btn--secondary" to={`/hang-loat?vuon=${g.id}`}>Nhận diện hàng loạt</Link>
              <button className="btn btn--secondary" onClick={() => open(g)}>Sửa</button>
              <button className="btn btn--secondary" onClick={() => modal.confirm({ title: 'Xóa vườn?', content: `Xóa vườn ${g.name}. Các lần nhận diện đã gắn vẫn còn trong Lịch sử, chỉ bỏ gắn vườn.`, okText: 'Xóa', cancelText: 'Hủy', okButtonProps: { danger: true }, onOk: () => del.mutateAsync(g.id) })}>Xóa</button>
            </div>
          </div>
          {g.note && <p className="muted">{g.note}</p>}
          {tl.data?.alert && <Alert type="error" showIcon message={`Cảnh báo: ${tl.data.alert}. Nên kiểm tra lại vườn và xử lý sớm.`} />}
          {tl.isLoading && <Spin />}
          {tl.data && pts.length === 0 && <div className="card">Vườn chưa có lần nhận diện nào. Bấm “Nhận diện ảnh vào vườn này” ở trên, hoặc chọn vườn này ở mục “Lưu vào vườn” khi chạy nhận diện.</div>}
          {pts.length > 0 && (
            <div className="split" style={{ gridTemplateColumns: '1.6fr 1fr' }}>
              <div>
                <div style={{ width: '100%', height: 320 }} role="img" aria-label="Biểu đồ tỉ lệ lá bệnh theo thời gian">
                  <ResponsiveContainer>
                    <LineChart data={rated.map((p) => ({ t: new Date(p.when).getTime(), ratio: +(p.ratio! * 100).toFixed(1), p }))} margin={{ left: 0, right: 16, top: 8 }}>
                      <CartesianGrid stroke={c.line} vertical={false} />
                      <XAxis dataKey="t" type="number" scale="time" domain={['dataMin', 'dataMax']} stroke={c.muted} tickFormatter={(t) => new Date(t).toLocaleDateString('vi-VN')} padding={{ left: 24, right: 24 }} />
                      <YAxis domain={[0, 100]} stroke={c.muted} unit="%" width={48} />
                      <ReferenceLine y={0} stroke={c.lineStrong} />
                      <Tooltip contentStyle={{ background: c.surface, border: `1px solid ${c.lineStrong}`, borderRadius: 8, color: c.ink }} labelFormatter={(t) => new Date(t as number).toLocaleString('vi-VN')}
                        formatter={(v, _n, item) => [`${v}% (${item.payload.p.n_diseased}/${item.payload.p.n_boxes} lá) · bấm để xem ảnh`, item.payload.p.label]} />
                      <Line type="monotone" dataKey="ratio" stroke={c.accent} strokeWidth={2.5} isAnimationActive={false}
                        dot={(d: { cx?: number; cy?: number; index?: number; payload?: { p: Point } }) => (
                          <circle key={d.index} cx={d.cx} cy={d.cy} r={6} fill={c.accent} stroke={c.bg} strokeWidth={2} style={{ cursor: 'pointer' }} onClick={() => d.payload && pickPoint(d.payload.p)} />
                        )} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <p className="muted" style={{ fontSize: 14 }}>Mỗi điểm là một lần kiểm tra (một ảnh lẻ hoặc cả một lô); bấm vào điểm để xem ảnh của lần đó. Cảnh báo khi tỉ lệ tăng từ {((tl.data?.alert_rise ?? 0.1) * 100).toFixed(0)} điểm % trở lên so với lần trước.</p>
              </div>
              <div style={{ display: 'grid', gap: 24, alignContent: 'start' }}>
                <div><h3 style={{ marginBottom: 8 }}>Bệnh gặp nhiều nhất trong vườn</h3>
                  {tl.data?.top_diseases.length ? <ul style={{ margin: 0, paddingLeft: 20 }}>{tl.data.top_diseases.map((d) => <li key={d.name}>{d.name}: <b>{d.count}</b> lá</li>)}</ul> : <p className="muted">Chưa phát hiện lá bệnh.</p>}</div>
                <div><h3 style={{ marginBottom: 8 }}>Các lần kiểm tra</h3>
                  <Table size="small" rowKey={(p) => `${p.batch_id ?? ''}-${p.session_id ?? ''}`} pagination={{ pageSize: 6, hideOnSinglePage: true }} dataSource={[...pts].reverse()}
                    onRow={(p) => ({ onClick: () => pickPoint(p), style: { cursor: 'pointer' } })}
                    rowClassName={(p) => p.batch_id && p.batch_id === dot ? 'row-active' : ''}
                    columns={[
                      { title: 'Thời điểm', dataIndex: 'when', render: (v: string) => new Date(v).toLocaleString('vi-VN', { dateStyle: 'short', timeStyle: 'short' }) },
                      { title: 'Lần', dataIndex: 'label', ellipsis: true }, { title: 'Ảnh', dataIndex: 'n_images', width: 56 }, { title: 'Lá', dataIndex: 'n_boxes', width: 56 },
                      { title: 'Bệnh', dataIndex: 'n_diseased', width: 64 }, { title: 'Tỉ lệ', width: 64, render: (_, p) => pct(p.ratio) }]} /></div>
              </div>
            </div>
          )}

          <section ref={galleryRef} aria-labelledby="anh" style={{ scrollMarginTop: 96, display: 'grid', gap: 16 }}>
            <>
                <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
                  <h3 id="anh" style={{ fontSize: 24 }}>Ảnh đã nhận diện{images.data ? ` (${images.data.total})` : ''}</h3>
                  {filter && <span className="chip chip--info">Lần kiểm tra: {filter.label}
                    <button onClick={() => setDot(null)} aria-label="Bỏ lọc" style={{ marginLeft: 6, border: 0, background: 'none', color: 'inherit', cursor: 'pointer', padding: 0 }}>✕</button></span>}
                </div>
                {images.isLoading && <Spin />}
                {images.data?.total === 0 && <p className="muted">Chưa có ảnh nào.</p>}
                <div className="gallery">
                  {images.data?.items.map((s) => (
                    <button key={s.id} className="thumb" onClick={() => openImage(s.id)}>
                      <img src={`/api/sessions/${s.id}/image`} alt={s.image_name ?? `Lần ${s.id}`} loading="lazy" />
                      <span>
                        <b style={{ color: 'var(--p-ink)' }}>{s.image_name ?? `Lần #${s.id}`}</b><br />
                        {s.num_diseased ?? 0}/{s.num_boxes} lá bệnh · {s.batch_id ? batchLabel.get(s.batch_id) ?? `Lô #${s.batch_id}` : 'Ảnh lẻ'}
                      </span>
                    </button>
                  ))}
                </div>
                {(images.data?.total ?? 0) > PAGE && <Pagination current={page} pageSize={PAGE} total={images.data!.total} onChange={setPage} showSizeChanger={false} />}
            </>
          </section>
        </section>
      )}

      <Modal open={!!edit} title="Thông tin vườn" okText="Lưu" cancelText="Hủy" onCancel={() => setEdit(null)} onOk={() => form.submit()} confirmLoading={save.isPending} forceRender>
        <Form form={form} layout="vertical" onFinish={(v) => save.mutate(v)} requiredMark={false}>
          <Form.Item label="Tên vườn" name="name" rules={[{ required: true, message: 'Nhập tên vườn' }]}><Input maxLength={100} /></Form.Item>
          <Form.Item label="Vị trí" name="location"><Input placeholder="Ví dụ: Đơn Dương, Lâm Đồng" /></Form.Item>
          <Form.Item label="Ghi chú" name="note"><Input.TextArea rows={3} /></Form.Item>
          {save.error && <Alert type="error" showIcon message={errText(save.error)} />}
        </Form>
      </Modal>
    </div>
  )
}
