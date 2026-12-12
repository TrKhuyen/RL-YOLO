import { useQuery } from '@tanstack/react-query'
import { Alert, Spin } from 'antd'
import { useLocation, useNavigate, useParams } from 'react-router-dom'
import { api, errText } from '../api'
import FeedbackPanel from '../components/FeedbackPanel'

/** Trang phản hồi một lần nhận diện (/lich-su/:id/phan-hoi). */
export default function FeedbackPage() {
  const id = Number(useParams().id)
  const navigate = useNavigate()
  const location = useLocation()
  // lùi về trang chi tiết vừa mở (không đẩy thêm trang mới, để nút Quay lại ở đó vẫn về Lịch sử / Vườn)
  const back = () => (location.key !== 'default' ? navigate(-1) : navigate(`/lich-su/${id}`))
  const detail = useQuery({ queryKey: ['session', id], queryFn: () => api.session(id) })
  return (
    <div className="page wrap" style={{ display: 'grid', gap: 24 }}>
      <p><button className="btn btn--secondary" onClick={back}>← Chi tiết lần #{id}</button></p>
      {detail.isLoading && <Spin />}
      {detail.error && <Alert type="error" showIcon message={errText(detail.error)} />}
      {detail.data && <FeedbackPanel detail={detail.data} src={`/api/sessions/${id}/image`} />}
    </div>
  )
}
