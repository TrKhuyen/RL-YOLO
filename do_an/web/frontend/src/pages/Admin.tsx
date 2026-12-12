import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { App, Drawer, Form, Input, Modal, Spin, Table, Tabs } from 'antd'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, errText, pct, type AdminUser, type DiseaseClass } from '../api'
import { Chip, PageHead, Stat } from '../components/bits'
import { useColors } from '../theme'

/** UC11 Quản lí tài khoản + thống kê nhận diện theo tài khoản · UC12 Quản lí lớp bệnh · UC16 Xuất dữ liệu phản hồi.
 *  Hệ thống chỉ có một quản trị viên; mọi tài khoản khác là người dùng. */
export default function Admin() {
  return (
    <div className="page wrap">
      <PageHead title="Quản trị" lead="Quản lí tài khoản người dùng, xem thống kê nhận diện của từng tài khoản, lớp bệnh và dữ liệu phản hồi." />
      <Tabs items={[
        { key: 'o', label: 'Tổng quan', children: <Overview /> },
        { key: 'u', label: 'Tài khoản', children: <Users /> },
        { key: 'c', label: 'Lớp bệnh', children: <Classes /> },
        { key: 'f', label: 'Dữ liệu phản hồi', children: <FeedbackData /> },
      ]} />
    </div>
  )
}

function Overview() {
  const o = useQuery({ queryKey: ['admin-overview'], queryFn: api.admin.overview, staleTime: 0 })
  const users = useQuery({ queryKey: ['admin-users'], queryFn: api.admin.users, staleTime: 0 })
  const c = useColors()
  if (!o.data) return <Spin />
  const d = o.data
  const top = (users.data ?? []).filter((u) => u.role === 'user').sort((a, b) => b.n_sessions - a.n_sessions).slice(0, 8)
  return (
    <div style={{ display: 'grid', gap: 32 }}>
      <div className="stats">
        <Stat value={d.n_users} label={`tài khoản người dùng · ${d.n_active} đang hoạt động`} />
        <Stat value={d.n_sessions} label={`lần nhận diện · ${d.n_batches} lô`} />
        <Stat value={d.n_boxes} label={`lá phát hiện · ${d.n_diseased} lá bệnh`} />
        <Stat value={d.n_feedbacks} label="phản hồi của người dùng" />
      </div>
      <div>
        <h3 style={{ marginBottom: 12 }}>Tài khoản nhận diện nhiều nhất</h3>
        {top.length === 0 ? <p className="muted">Chưa có người dùng nào.</p> : (
          <div style={{ width: '100%', height: 36 * top.length + 40 }} role="img" aria-label="Số lần nhận diện theo tài khoản">
            <ResponsiveContainer>
              <BarChart data={top.map((u) => ({ n: u.username, v: u.n_sessions }))} layout="vertical" margin={{ left: 0, right: 16 }}>
                <CartesianGrid horizontal={false} stroke={c.line} />
                <XAxis type="number" allowDecimals={false} stroke={c.muted} />
                <YAxis type="category" dataKey="n" width={140} stroke={c.muted} tick={{ fill: c.ink, fontSize: 13 }} />
                <Tooltip cursor={{ fill: c.hover }} contentStyle={{ background: c.surface, border: `1px solid ${c.lineStrong}`, borderRadius: 8, color: c.ink }} />
                <Bar dataKey="v" name="Lần nhận diện" fill={c.accent} radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </div>
  )
}

const dt = (v: string | null) => (v ? new Date(v).toLocaleString('vi-VN', { dateStyle: 'short', timeStyle: 'short' }) : '—')

function Users() {
  const { message, modal } = App.useApp()
  const qc = useQueryClient()
  const users = useQuery({ queryKey: ['admin-users'], queryFn: api.admin.users, staleTime: 0 })
  const [q, setQ] = useState('')
  const [view, setView] = useState<number | null>(null)
  const [pw, setPw] = useState<AdminUser | null>(null)
  const [pwForm] = Form.useForm()
  const refresh = () => { qc.invalidateQueries({ queryKey: ['admin-users'] }); qc.invalidateQueries({ queryKey: ['admin-overview'] }); qc.invalidateQueries({ queryKey: ['admin-user'] }) }
  const onError = (e: unknown) => message.error(errText(e))
  const active = useMutation({ mutationFn: (u: AdminUser) => api.admin.setActive(u.id, !u.is_active), onSuccess: refresh, onError })
  const reset = useMutation({ mutationFn: (v: { password: string }) => api.admin.resetPassword(pw!.id, v.password),
    onSuccess: () => { message.success(`Đã đặt mật khẩu mới cho ${pw!.username}`); setPw(null); pwForm.resetFields() }, onError })
  const del = useMutation({ mutationFn: (u: AdminUser) => api.admin.deleteUser(u.id),
    onSuccess: (r) => { message.success(`Đã xóa tài khoản và ${r.deleted_images} ảnh`); setView(null); refresh() }, onError })

  const rows = (users.data ?? []).filter((u) => !q || `${u.username} ${u.email} ${u.full_name ?? ''}`.toLowerCase().includes(q.toLowerCase()))
  const btn = { height: 36, padding: '0 12px' }
  return (
    <div style={{ display: 'grid', gap: 16 }}>
      <Input allowClear placeholder="Tìm theo tên đăng nhập, email, họ tên" value={q} onChange={(e) => setQ(e.target.value)} style={{ maxWidth: 420 }} aria-label="Tìm tài khoản" />
      <Table rowKey="id" loading={users.isLoading} dataSource={rows} pagination={{ pageSize: 10, hideOnSinglePage: true }} scroll={{ x: 1200 }}
        onRow={(u) => ({ onClick: () => setView(u.id), style: { cursor: 'pointer' } })} rowClassName={(u) => (u.id === view ? 'row-active' : '')}
        columns={[
          { title: 'Tài khoản', render: (_, u) => <div><b>{u.username}</b>{u.role === 'admin' && <> <Chip kind="warn">Quản trị viên</Chip></>}<div className="muted" style={{ fontSize: 13 }}>{u.full_name ?? '—'} · {u.email}</div></div> },
          { title: 'Trạng thái', dataIndex: 'is_active', width: 120, render: (v) => <Chip kind={v ? 'ok' : 'bad'}>{v ? 'Hoạt động' : 'Bị khóa'}</Chip> },
          { title: 'Lần nhận diện', dataIndex: 'n_sessions', width: 120, sorter: (a, b) => a.n_sessions - b.n_sessions },
          { title: 'Lô', dataIndex: 'n_batches', width: 70 },
          { title: 'Vườn', dataIndex: 'n_gardens', width: 70 },
          { title: 'Lá / lá bệnh', width: 120, render: (_, u) => `${u.n_boxes} / ${u.n_diseased}` },
          { title: 'Tỉ lệ bệnh', width: 100, render: (_, u) => pct(u.ratio) },
          { title: 'Phản hồi', dataIndex: 'n_feedbacks', width: 90 },
          { title: 'Nhận diện gần nhất', dataIndex: 'last_detect_at', width: 150, render: dt, sorter: (a, b) => (a.last_detect_at ?? '').localeCompare(b.last_detect_at ?? '') },
          { title: 'Thao tác', width: 290, render: (_, u) => u.role === 'admin' ? <span className="muted">—</span> : (
            <span style={{ display: 'flex', gap: 8 }} onClick={(e) => e.stopPropagation()}>
              <button className="btn btn--secondary" style={btn} onClick={() => active.mutate(u)}>{u.is_active ? 'Khóa' : 'Mở khóa'}</button>
              <button className="btn btn--secondary" style={btn} onClick={() => setPw(u)}>Đặt lại mật khẩu</button>
              <button className="btn btn--secondary" style={{ ...btn, color: 'var(--bad)' }} onClick={() => modal.confirm({
                title: `Xóa tài khoản ${u.username}?`, okText: 'Xóa', cancelText: 'Hủy', okButtonProps: { danger: true },
                content: `Xóa luôn ${u.n_sessions} lần nhận diện, ${u.n_batches} lô, ${u.n_gardens} vườn, ${u.n_feedbacks} phản hồi và các ảnh đã lưu. Không khôi phục được.`,
                onOk: () => del.mutateAsync(u) })}>Xóa</button>
            </span>) },
        ]} />
      <p className="muted" style={{ fontSize: 14 }}>Hệ thống chỉ có một quản trị viên; tài khoản quản trị viên không khóa, xóa hay đặt lại mật khẩu từ đây. Bấm một dòng để xem thống kê nhận diện của tài khoản.</p>

      <UserDrawer id={view} onClose={() => setView(null)} />
      <Modal open={!!pw} title={`Đặt lại mật khẩu · ${pw?.username ?? ''}`} okText="Lưu mật khẩu" cancelText="Hủy" onCancel={() => setPw(null)} onOk={() => pwForm.submit()} confirmLoading={reset.isPending} forceRender>
        <Form form={pwForm} layout="vertical" requiredMark={false} onFinish={(v) => reset.mutate(v)}>
          <Form.Item label="Mật khẩu mới" name="password" rules={[{ required: true, min: 8, message: 'Mật khẩu tối thiểu 8 ký tự' }]}><Input.Password autoComplete="new-password" /></Form.Item>
          <p className="muted" style={{ fontSize: 14 }}>Báo mật khẩu mới cho người dùng; họ nên đổi lại sau khi đăng nhập.</p>
        </Form>
      </Modal>
    </div>
  )
}

/** Thống kê nhận diện của một tài khoản. */
function UserDrawer({ id, onClose }: { id: number | null; onClose: () => void }) {
  const c = useColors()
  const d = useQuery({ queryKey: ['admin-user', id], queryFn: () => api.admin.user(id!), enabled: id != null, staleTime: 0 })
  const u = d.data?.user
  return (
    <Drawer open={id != null} onClose={onClose} width={720} title={u ? `${u.username}${u.full_name ? ` · ${u.full_name}` : ''}` : 'Đang tải…'}>
      {d.isLoading && <Spin />}
      {d.data && u && (
        <div style={{ display: 'grid', gap: 28 }}>
          <div className="muted" style={{ fontSize: 14 }}>{u.email} · tạo {dt(u.created_at)} · <Chip kind={u.is_active ? 'ok' : 'bad'}>{u.is_active ? 'Hoạt động' : 'Bị khóa'}</Chip></div>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(3, 1fr)' }}>
            <Stat value={u.n_sessions} label={`lần nhận diện · ${u.n_batches} lô`} />
            <Stat value={`${u.n_diseased}/${u.n_boxes}`} label={`lá bệnh / lá · ${pct(u.ratio)}`} />
            <Stat value={u.n_feedbacks} label={`phản hồi · ${u.n_gardens} vườn`} />
          </div>
          <div>
            <h3 style={{ marginBottom: 8 }}>Số lần nhận diện 30 ngày gần đây</h3>
            <div style={{ width: '100%', height: 180 }} role="img" aria-label="Số lần nhận diện theo ngày">
              <ResponsiveContainer>
                <BarChart data={d.data.per_day.map((x) => ({ ...x, t: x.day.slice(8, 10) + '/' + x.day.slice(5, 7) }))} margin={{ left: 0, right: 8 }}>
                  <CartesianGrid vertical={false} stroke={c.line} />
                  <XAxis dataKey="t" stroke={c.muted} interval={4} tick={{ fontSize: 12 }} />
                  <YAxis allowDecimals={false} stroke={c.muted} width={32} />
                  <Tooltip cursor={{ fill: c.hover }} contentStyle={{ background: c.surface, border: `1px solid ${c.lineStrong}`, borderRadius: 8, color: c.ink }} />
                  <Bar dataKey="n" name="Lần nhận diện" fill={c.accent} radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="grid grid--2">
            <div><h3 style={{ marginBottom: 8 }}>Bệnh gặp nhiều nhất</h3>
              {d.data.top_diseases.length ? <ul style={{ margin: 0, paddingLeft: 20 }}>{d.data.top_diseases.map((x) => <li key={x.name}>{x.name}: <b>{x.count}</b> lá</li>)}</ul> : <p className="muted">Chưa có lá bệnh.</p>}</div>
            <div><h3 style={{ marginBottom: 8 }}>Vườn</h3>
              {d.data.gardens.length ? <ul style={{ margin: 0, paddingLeft: 20 }}>{d.data.gardens.map((g) => <li key={g.id}>{g.name}: <b>{g.n_sessions}</b> ảnh</li>)}</ul> : <p className="muted">Chưa có vườn.</p>}</div>
          </div>
          <div><h3 style={{ marginBottom: 8 }}>10 lần nhận diện gần nhất</h3>
            <Table size="small" rowKey="id" pagination={false} dataSource={d.data.recent} columns={[
              { title: 'Thời gian', dataIndex: 'created_at', render: dt },
              { title: 'Ảnh', dataIndex: 'image_name', ellipsis: true },
              { title: 'Lá', dataIndex: 'num_boxes', width: 56 },
              { title: 'Bệnh', dataIndex: 'num_diseased', width: 64, render: (v) => v ?? '—' },
              { title: 'Lô', dataIndex: 'batch_id', width: 64, render: (v) => (v ? `#${v}` : '') },
            ]} /></div>
        </div>
      )}
    </Drawer>
  )
}

function Classes() {
  const { message } = App.useApp()
  const qc = useQueryClient()
  const classes = useQuery({ queryKey: ['admin-classes'], queryFn: api.admin.classes })
  const [draft, setDraft] = useState<Record<number, DiseaseClass>>({})
  const save = useMutation({
    mutationFn: async () => { for (const c of Object.values(draft)) await api.admin.saveClass(c.id, { name_vi: c.name_vi, plant: c.plant, description: c.description, treatment: c.treatment }) },
    onSuccess: () => { setDraft({}); qc.invalidateQueries({ queryKey: ['admin-classes'] }); qc.invalidateQueries({ queryKey: ['classes'] }); message.success('Đã lưu') },
    onError: (e) => message.error(errText(e)),
  })
  const val = (c: DiseaseClass) => draft[c.id] ?? c
  const set = (c: DiseaseClass, k: keyof DiseaseClass, v: string) => setDraft({ ...draft, [c.id]: { ...val(c), [k]: v } })
  const cell = (k: 'name_vi' | 'plant' | 'description' | 'treatment', rows = 1) => (_: unknown, c: DiseaseClass) =>
    <Input.TextArea autoSize={{ minRows: rows, maxRows: 4 }} value={(val(c)[k] as string | null) ?? ''} onChange={(e) => set(c, k, e.target.value)} aria-label={`${k} lớp ${c.id}`} />
  return (
    <div style={{ display: 'grid', gap: 16 }}>
      <Table rowKey="id" size="small" loading={classes.isLoading} dataSource={classes.data} pagination={false} scroll={{ x: 1100, y: 520 }} columns={[
        { title: 'ID', dataIndex: 'id', width: 56 },
        { title: 'Tên tiếng Việt', width: 220, render: cell('name_vi') }, { title: 'Loại cây', width: 140, render: cell('plant') },
        { title: 'Mô tả', width: 300, render: cell('description', 2) }, { title: 'Cách xử lý', width: 300, render: cell('treatment', 2) }]} />
      <p className="muted" style={{ fontSize: 14 }}>Không thêm / xóa lớp: số lớp và chỉ số lớp cố định theo model đã train.</p>
      <div><button className="btn btn--primary" disabled={!Object.keys(draft).length || save.isPending} onClick={() => save.mutate()}>Lưu thay đổi</button></div>
    </div>
  )
}

function FeedbackData() {
  const q = useQuery({ queryKey: ['admin-fb'], queryFn: api.admin.feedback })
  if (q.isLoading || !q.data) return <Spin />
  const s = q.data
  const v = s.by_verdict
  return (
    <div style={{ display: 'grid', gap: 32 }}>
      <p className="muted measure">Phản hồi Đúng / Sai / Sửa lớp / Bỏ sót do người dùng gửi ở trang Nhận diện và Lịch sử. “Giữ hộp đúng, bỏ hộp sai, thêm lá bỏ sót” gần với dạng cặp ưu tiên mà bước DPO (KB2) dùng, nên có thể xuất ra cho vòng cải thiện model tiếp theo.</p>
      <div className="grid" style={{ gridTemplateColumns: 'repeat(5, 1fr)' }}>
        <Stat value={s.total} label="Tổng phản hồi" /><Stat value={v.correct ?? 0} label="Đúng (giữ)" /><Stat value={v.wrong ?? 0} label="Sai (bỏ)" /><Stat value={v.relabel ?? 0} label="Sửa lớp" /><Stat value={v.missed ?? 0} label="Bỏ sót (thêm)" />
      </div>
      <p className="muted">{s.n_sessions} ảnh có phản hồi, trong đó {s.n_complete} ảnh đã được đánh giá hết mọi hộp · {s.n_users} người dùng gửi phản hồi</p>
      {s.total === 0 ? <div className="card">Chưa có phản hồi nào.</div> : (
        <>
          <div className="split" style={{ gridTemplateColumns: '1fr 1.4fr' }}>
            <div><h3 style={{ marginBottom: 12 }}>Theo lớp</h3><Table size="small" rowKey="0" pagination={{ pageSize: 8, hideOnSinglePage: true }} dataSource={s.by_class} columns={[{ title: 'Lớp', render: (_, r) => r[0] }, { title: 'Số phản hồi', width: 120, render: (_, r) => r[1] }]} /></div>
            <div><h3 style={{ marginBottom: 12 }}>Gần đây</h3><Table size="small" rowKey={(r) => r.when + r.session_id + r.verdict} pagination={{ pageSize: 8, hideOnSinglePage: true }} dataSource={s.recent} scroll={{ x: 560 }} columns={[
              { title: 'Thời gian', dataIndex: 'when', render: (t: string) => new Date(t).toLocaleString('vi-VN', { dateStyle: 'short', timeStyle: 'short' }) }, { title: 'Lần', dataIndex: 'session_id', width: 60 },
              { title: 'Loại', dataIndex: 'verdict_vi' }, { title: 'Lớp model', dataIndex: 'model_class', render: (t) => t ?? '—' }, { title: 'Lớp đúng', dataIndex: 'correct_class', render: (t) => t ?? '—' }]} /></div>
          </div>
          <div>
            <h3 style={{ marginBottom: 12 }}>Xuất dữ liệu</h3>
            <div className="grid grid--2">
              <div className="card" style={{ display: 'grid', gap: 12 }}>
                <a className={`btn btn--secondary ${s.export_images === 0 ? '' : ''}`} aria-disabled={s.export_images === 0} style={s.export_images === 0 ? { opacity: .45, pointerEvents: 'none' } : undefined} href="/api/admin/feedback/export.zip">Tải nhãn YOLO đã sửa ({s.export_images} ảnh, .zip)</a>
                <span className="muted" style={{ fontSize: 14 }}>Chỉ gồm ảnh đã đánh giá hết mọi hộp. Giữ hộp đúng, đổi lớp hộp sửa lớp, bỏ hộp sai, thêm lá bỏ sót; kèm data.yaml 28 lớp.</span>
              </div>
              <div className="card" style={{ display: 'grid', gap: 12 }}>
                <a className="btn btn--secondary" href="/api/admin/feedback/export.jsonl">Tải cặp giữ / bỏ (.jsonl)</a>
                <span className="muted" style={{ fontSize: 14 }}>Mỗi phản hồi một dòng: hộp, lớp, hành động giữ / bỏ / thêm / đổi lớp và loại cặp KB2 gợi ý. Chưa nối thẳng vào trainer KB2.</span>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
