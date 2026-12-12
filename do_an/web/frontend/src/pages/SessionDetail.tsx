import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { App, Alert, Spin } from 'antd'
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import { api, errText, num } from '../api'
import RunView from '../components/RunView'

/** Trang chi tiết một lần nhận diện (/lich-su/:id): mở từ Lịch sử hoặc từ lưới ảnh của Vườn. */
export default function SessionDetail() {
  const id = Number(useParams().id)
  const { modal, message } = App.useApp()
  const qc = useQueryClient()
  const navigate = useNavigate()
  const location = useLocation()
  const detail = useQuery({ queryKey: ['session', id], queryFn: () => api.session(id) })
  const del = useMutation({ mutationFn: () => api.deleteSession(id),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['sessions'] }); message.success('Đã xóa'); navigate('/lich-su', { replace: true }) }, onError: (e) => message.error(errText(e)) })
  // quay lại trang vừa đứng (Lịch sử hoặc Vườn); mở thẳng từ link thì về Lịch sử
  const back = () => (location.key !== 'default' ? navigate(-1) : navigate('/lich-su'))
  const d = detail.data

  return (
    <div className="page wrap" style={{ display: 'grid', gap: 32 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 16, alignItems: 'center', flexWrap: 'wrap' }}>
        <button className="btn btn--secondary" onClick={back}>← Quay lại</button>
        {d && <button className="btn btn--secondary" onClick={() => modal.confirm({ title: 'Xóa lần nhận diện?', content: `Xóa lần #${id} và ảnh đã lưu. Không khôi phục được.`, okText: 'Xóa', cancelText: 'Hủy', okButtonProps: { danger: true }, onOk: () => del.mutateAsync() })}>Xóa</button>}
      </div>
      {detail.isLoading && <Spin />}
      {detail.error && <Alert type="error" showIcon message={errText(detail.error)} />}
      {d && (
        <>
          <h1 style={{ fontSize: 32 }}>Lần #{id} · {d.image.name}</h1>
          <p className="muted" style={{ marginTop: -16 }}>{new Date(d.created_at).toLocaleString('vi-VN')}</p>
          {d.image_missing ? <Alert type="error" showIcon message="Không tìm thấy ảnh gốc đã lưu; chỉ hiển thị số liệu." /> : <RunView run={d} src={`/api/sessions/${id}/image`} />}
          <p className="muted" style={{ fontSize: 14 }}>Ngưỡng tin cậy {num(d.conf)} · NMS IoU {num(d.iou)} · {Math.round(d.inference_ms)} ms</p>
          <p><Link className="btn btn--primary" to={`/lich-su/${id}/phan-hoi`}>Phản hồi</Link></p>
        </>
      )}
    </div>
  )
}
