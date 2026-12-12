import { useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Alert, Form, Input } from 'antd'
import { api, errText } from '../api'
import { Chip, PageHead } from '../components/bits'
import { useMe } from '../hooks'

/** UC08 Đăng ký · UC09 Đăng nhập / đăng xuất. */
export default function Account() {
  const { user } = useMe()
  const qc = useQueryClient()
  const nav = useNavigate()
  const from = (useLocation().state as { from?: string } | null)?.from ?? '/'
  const [tab, setTab] = useState<'in' | 'up' | 'admin'>('in')
  const [ok, setOk] = useState<string | null>(null)

  const login = useMutation({
    mutationFn: async (v: { username: string; password: string }) => {
      const u = await api.login(v.username, v.password)
      if (tab === 'admin' && u.role !== 'admin') {   // ô đăng nhập quản trị chỉ nhận tài khoản quản trị viên
        await api.logout()
        throw new Error('Tài khoản này không phải quản trị viên')
      }
      return u
    },
    onSuccess: async (u) => { await qc.invalidateQueries(); nav(tab === 'admin' || (u.role === 'admin' && from === '/') ? '/quan-tri' : from, { replace: true }) },
  })
  const register = useMutation({ mutationFn: api.register, onSuccess: () => { setOk('Đăng ký xong. Hãy đăng nhập.'); setTab('in') } })
  const logout = useMutation({ mutationFn: api.logout, onSuccess: async () => { await qc.invalidateQueries(); nav('/') } })
  const [pwForm] = Form.useForm()
  const changePw = useMutation({ mutationFn: api.changePassword, onSuccess: () => pwForm.resetFields() })

  if (user) return (
    <div className="page wrap" style={{ maxWidth: 640 }}>
      <PageHead title="Tài khoản" />
      <div className="card" style={{ display: 'grid', gap: 12 }}>
        <div><b>{user.full_name || user.username}</b> <Chip kind={user.role === 'admin' ? 'warn' : 'info'}>{user.role === 'admin' ? 'Quản trị viên' : 'Người dùng'}</Chip></div>
        <div className="muted">Tên đăng nhập: {user.username}</div>
        <div className="muted">Email: {user.email}</div>
        <div><button className="btn btn--secondary" onClick={() => logout.mutate()}>Đăng xuất</button></div>
      </div>
      <div className="card" style={{ marginTop: 24 }}>
        <h2 style={{ fontSize: 22, marginBottom: 16 }}>Đổi mật khẩu</h2>
        <Form form={pwForm} layout="vertical" requiredMark={false} onFinish={(v) => { changePw.reset(); changePw.mutate(v) }}>
          <Form.Item label="Mật khẩu hiện tại" name="old_password" rules={[{ required: true, message: 'Nhập mật khẩu hiện tại' }]}><Input.Password autoComplete="current-password" /></Form.Item>
          <Form.Item label="Mật khẩu mới" name="new_password" rules={[{ required: true, min: 8, message: 'Mật khẩu mới tối thiểu 8 ký tự' }]}><Input.Password autoComplete="new-password" /></Form.Item>
          <Form.Item label="Nhập lại mật khẩu mới" name="new_password2" dependencies={['new_password']} rules={[{ required: true, message: 'Nhập lại mật khẩu mới' }, ({ getFieldValue }) => ({ validator: (_, v) => (!v || getFieldValue('new_password') === v ? Promise.resolve() : Promise.reject(new Error('Hai lần nhập mật khẩu mới không khớp'))) })]}><Input.Password autoComplete="new-password" /></Form.Item>
          {changePw.error && <Alert type="error" showIcon message={errText(changePw.error)} style={{ marginBottom: 16 }} />}
          {changePw.isSuccess && <Alert type="success" showIcon message="Đã đổi mật khẩu. Lần đăng nhập sau dùng mật khẩu mới." style={{ marginBottom: 16 }} />}
          <button className="btn btn--primary" type="submit" disabled={changePw.isPending}>Đổi mật khẩu</button>
        </Form>
      </div>
    </div>
  )

  return (
    <div className="page wrap" style={{ maxWidth: 520 }}>
      <PageHead title={tab === 'admin' ? 'Đăng nhập quản trị viên' : tab === 'in' ? 'Đăng nhập' : 'Đăng ký'}
        lead={tab === 'admin' ? 'Dành cho quản trị viên: quản lí tài khoản, lớp bệnh và dữ liệu phản hồi.' : 'Đăng nhập để lưu lịch sử nhận diện, quản lý vườn và gửi phản hồi.'} />
      {tab !== 'admin' && <div className="seg" role="group" aria-label="Chọn" style={{ marginBottom: 24 }}>
        <button aria-pressed={tab === 'in'} onClick={() => { setTab('in'); setOk(null); login.reset() }}>Đăng nhập</button>
        <button aria-pressed={tab === 'up'} onClick={() => { setTab('up'); setOk(null) }}>Đăng ký</button>
      </div>}
      {ok && <Alert type="success" showIcon message={ok} style={{ marginBottom: 16 }} />}
      {tab !== 'up' ? (
        <Form layout="vertical" onFinish={(v) => login.mutate(v)} requiredMark={false}>
          <Form.Item label="Tên đăng nhập" name="username" rules={[{ required: true, message: 'Nhập tên đăng nhập' }]}><Input autoComplete="username" /></Form.Item>
          <Form.Item label="Mật khẩu" name="password" rules={[{ required: true, message: 'Nhập mật khẩu' }]}><Input.Password autoComplete="current-password" /></Form.Item>
          {login.error && <Alert type="error" showIcon message={errText(login.error)} style={{ marginBottom: 16 }} />}
          <button className="btn btn--primary" type="submit" disabled={login.isPending} style={{ width: '100%' }}>{tab === 'admin' ? 'Đăng nhập quản trị' : 'Đăng nhập'}</button>
          {tab === 'admin'
            ? <button type="button" className="btn btn--secondary" style={{ width: '100%', marginTop: 12 }} onClick={() => { setTab('in'); login.reset() }}>← Đăng nhập người dùng</button>
            : <>
                <p className="muted" style={{ fontSize: 14, marginTop: 16 }}>Tài khoản thử: demo / demo1234.</p>
                <button type="button" className="btn btn--secondary" style={{ width: '100%', marginTop: 12 }} onClick={() => { setTab('admin'); setOk(null); login.reset() }}>Đăng nhập quản trị viên</button>
              </>}
        </Form>
      ) : (
        <Form layout="vertical" onFinish={(v) => register.mutate(v)} requiredMark={false}>
          <Form.Item label="Tên đăng nhập" name="username" extra="4–30 ký tự: chữ, số, dấu gạch dưới" rules={[{ required: true, pattern: /^[A-Za-z0-9_]{4,30}$/, message: 'Tên đăng nhập 4–30 ký tự, chỉ gồm chữ, số, dấu gạch dưới' }]}><Input autoComplete="username" /></Form.Item>
          <Form.Item label="Email" name="email" rules={[{ required: true, type: 'email', message: 'Nhập email có dạng ten@congty.vn' }]}><Input autoComplete="email" inputMode="email" /></Form.Item>
          <Form.Item label="Họ tên" name="full_name" rules={[{ required: true, whitespace: true, message: 'Nhập họ tên' }]}><Input maxLength={100} autoComplete="name" /></Form.Item>
          <Form.Item label="Mật khẩu" name="password" rules={[{ required: true, min: 8, message: 'Mật khẩu tối thiểu 8 ký tự' }]}><Input.Password autoComplete="new-password" /></Form.Item>
          <Form.Item label="Nhập lại mật khẩu" name="password2" dependencies={['password']} rules={[{ required: true, message: 'Nhập lại mật khẩu' }, ({ getFieldValue }) => ({ validator: (_, v) => (!v || getFieldValue('password') === v ? Promise.resolve() : Promise.reject(new Error('Hai lần nhập mật khẩu không khớp'))) })]}><Input.Password autoComplete="new-password" /></Form.Item>
          {register.error && <Alert type="error" showIcon message={errText(register.error)} style={{ marginBottom: 16 }} />}
          <button className="btn btn--primary" type="submit" disabled={register.isPending} style={{ width: '100%' }}>Tạo tài khoản</button>
        </Form>
      )}
    </div>
  )
}
