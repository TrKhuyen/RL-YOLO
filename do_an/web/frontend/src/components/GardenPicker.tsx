import { useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Alert, Form, Input, Modal } from 'antd'
import { CheckOutlined, PlusOutlined } from '@ant-design/icons'
import { api, errText, pct } from '../api'

const LAST = 'rlyolo-garden'

/** Chọn vườn để lưu kết quả vào (thiết kế: thuộc tính inoutDSVuon của GDNhandien / GDHangloat).
 *  Hiện sẵn mọi vườn dạng thẻ; chọn sẵn vườn trong đường dẫn ?vuon= hoặc vườn đã dùng lần trước;
 *  tạo vườn mới ngay tại chỗ. Dùng ở trang Nhận diện và Hàng loạt. */
export default function GardenPicker({ value, onChange, label }: { value?: number; onChange: (id: number | undefined) => void; label: string }) {
  const qc = useQueryClient()
  const [params] = useSearchParams()
  const gardens = useQuery({ queryKey: ['gardens'], queryFn: api.gardens })
  const [open, setOpen] = useState(false)
  const [form] = Form.useForm()
  const list = gardens.data ?? []
  const choose = (id: number | undefined) => {
    onChange(id)
    if (id == null) localStorage.removeItem(LAST); else localStorage.setItem(LAST, String(id))
  }
  const create = useMutation({
    mutationFn: (v: { name: string; location?: string }) => api.saveGarden(v),
    onSuccess: async (r) => { await qc.invalidateQueries({ queryKey: ['gardens'] }); choose(r.id); setOpen(false); form.resetFields() },
  })

  // Chọn sẵn một lần khi danh sách vườn tải xong.
  const preset = useRef(false)
  useEffect(() => {
    if (preset.current || !gardens.data) return
    preset.current = true
    const want = Number(params.get('vuon') ?? localStorage.getItem(LAST))
    if (value == null && gardens.data.some((g) => g.id === want)) choose(want)   // ghi nhớ cả khi chọn sẵn từ ?vuon=
  }, [gardens.data, params, value]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="field" role="radiogroup" aria-label={label}>
      <span className="label">{label}</span>
      {gardens.isLoading && <span className="muted">Đang tải vườn…</span>}
      <div className="gpick">
        {list.map((g) => (
          <button type="button" key={g.id} role="radio" aria-checked={value === g.id} className="gpick__item" onClick={() => choose(value === g.id ? undefined : g.id)}>
            <span className="gpick__check" aria-hidden="true">{value === g.id && <CheckOutlined />}</span>
            <span className="gpick__text">
              <span><b>{g.name}</b>{g.plants.length > 0 && <span className="muted"> · {g.plants.join(', ')}</span>}</span>
              <span className="muted gpick__meta">{g.n_images} ảnh{g.last_ratio != null ? ` · lá bệnh lần gần nhất ${pct(g.last_ratio)}` : ''}</span>
            </span>
          </button>
        ))}
        <button type="button" role="radio" aria-checked={value == null} className="gpick__item gpick__none" onClick={() => choose(undefined)}>
          <span className="gpick__check" aria-hidden="true">{value == null && <CheckOutlined />}</span>
          <span className="gpick__text">Không lưu vào vườn<span className="muted gpick__meta">chỉ lưu vào lịch sử</span></span>
        </button>
        <button type="button" className="gpick__item gpick__new" onClick={() => setOpen(true)}>
          <PlusOutlined /> Tạo vườn mới
        </button>
      </div>
      <Modal open={open} title="Tạo vườn mới" okText="Tạo vườn" cancelText="Hủy" onCancel={() => setOpen(false)} onOk={() => form.submit()} confirmLoading={create.isPending} forceRender>
        <Form form={form} layout="vertical" requiredMark={false} onFinish={(v) => create.mutate(v)}>
          <Form.Item label="Tên vườn" name="name" rules={[{ required: true, message: 'Nhập tên vườn' }]}><Input maxLength={100} placeholder="Ví dụ: Vườn cà chua sau nhà" /></Form.Item>
          <Form.Item label="Vị trí" name="location"><Input placeholder="Ví dụ: Đơn Dương, Lâm Đồng" /></Form.Item>
          {create.error && <Alert type="error" showIcon message={errText(create.error)} />}
        </Form>
      </Modal>
    </div>
  )
}
