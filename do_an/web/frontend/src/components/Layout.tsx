import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { useQueryClient } from '@tanstack/react-query'
import { Dropdown } from 'antd'
import { CloseOutlined, DownOutlined, MenuOutlined, MoonOutlined, SunOutlined } from '@ant-design/icons'
import { api } from '../api'
import { useMe, useMeta } from '../hooks'
import { useThemeMode } from '../theme'

export function Mark() {
  return (
    <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <rect width="24" height="24" rx="6" fill="var(--p-accent)" />
      <path d="M12 19c-4.4 0-7-2.8-7-7 0-3.3 2-5.7 7-7 5 1.3 7 3.7 7 7 0 4.2-2.6 7-7 7Z" fill="var(--p-bg)" />
      <path d="M12 8v10M12 12l-3-2M12 14.5l3-2" stroke="var(--p-accent)" strokeWidth="1.4" strokeLinecap="round" />
    </svg>
  )
}

const PUBLIC = [['/hang-loat', 'Hàng loạt'], ['/ket-qua', 'Kết quả'], ['/lop-benh', 'Lớp bệnh'], ['/phuong-phap', 'Phương pháp']]

export default function Layout() {
  const { user } = useMe()
  const meta = useMeta().data
  const qc = useQueryClient()
  const nav = useNavigate()
  const loc = useLocation()
  const [open, setOpen] = useState(false)
  const { mode, toggle } = useThemeMode()
  const themeLabel = mode === 'dark' ? 'Chuyển sang nền sáng' : 'Chuyển sang nền tối'
  useEffect(() => { setOpen(false); window.scrollTo(0, 0) }, [loc.pathname])
  const [top, setTop] = useState(true)   // còn ở đầu trang: menu trong suốt trên banner
  useEffect(() => {
    // --sy: số px đã cuộn, CSS dùng để ảnh nền banner trôi chậm hơn nội dung (parallax)
    const on = () => { setTop(window.scrollY < 24); document.documentElement.style.setProperty('--sy', String(Math.min(window.scrollY, 900))) }
    on(); window.addEventListener('scroll', on, { passive: true })
    return () => window.removeEventListener('scroll', on)
  }, [])

  const links = [...PUBLIC, ...(user ? [['/vuon', 'Vườn'], ['/lich-su', 'Lịch sử']] : []), ...(user?.role === 'admin' ? [['/quan-tri', 'Quản trị']] : [])]
  const logout = async () => { await api.logout(); await qc.invalidateQueries(); nav('/') }
  const userMenu = { items: [{ key: 'acc', label: 'Tài khoản' }, { key: 'out', label: 'Đăng xuất' }], onClick: ({ key }: { key: string }) => (key === 'out' ? logout() : nav('/tai-khoan')) }

  return (
    <>
      <header className="nav" data-top={top && !open ? '' : undefined}>
        <div className="wrap">
          <a className="skip-link" href="#top">Chuyển tới nội dung</a>
          <Link to="/" className="brand"><Mark />RL-YOLO</Link>
          <nav className="nav__links" aria-label="Chính">
            {links.map(([to, label]) => <NavLink key={to} to={to}>{label}</NavLink>)}
          </nav>
          <div className="nav__end">
            <button className="btn btn--secondary theme-toggle" onClick={toggle} aria-label={themeLabel} title={themeLabel}>
              {mode === 'dark' ? <SunOutlined /> : <MoonOutlined />}
            </button>
            {user ? (
              <Dropdown menu={userMenu} trigger={['click']}>
                <button className="btn btn--secondary" aria-label="Menu tài khoản">{user.full_name || user.username} <DownOutlined style={{ fontSize: 11 }} /></button>
              </Dropdown>
            ) : <Link to="/tai-khoan" className="link nav__signin">Đăng nhập</Link>}
            <Link to="/nhan-dien" className="btn btn--primary">Nhận diện lá bệnh</Link>
            <button className="btn btn--secondary nav__toggle" aria-label="Mở menu" aria-expanded={open} onClick={() => setOpen(!open)} style={{ padding: 0, width: 44 }}>
              {open ? <CloseOutlined /> : <MenuOutlined />}
            </button>
          </div>
        </div>
      </header>
      {open && (
        <div className="sheet" role="dialog" aria-label="Menu">
          <Link to="/nhan-dien">Nhận diện lá bệnh</Link>
          {links.map(([to, label]) => <Link key={to} to={to}>{label}</Link>)}
          {user ? <><Link to="/tai-khoan">Tài khoản</Link><button className="sheet__row" onClick={logout}>Đăng xuất</button></> : <Link to="/tai-khoan">Đăng nhập</Link>}
        </div>
      )}
      <main id="top"><Outlet /></main>
      <footer className="footer">
        <div className="wrap">
          <div className="footer__cols">
            <div>
              <Link to="/" className="brand"><Mark />RL-YOLO</Link>
              <p className="muted" style={{ marginTop: 12, maxWidth: '34ch' }}>Nhận diện 28 loại lá khỏe và lá bệnh bằng YOLOv8n. Đồ án tốt nghiệp.</p>
            </div>
            <div><h3>Dùng thử</h3><ul><li><Link to="/nhan-dien">Nhận diện một ảnh</Link></li><li><Link to="/hang-loat">Nhận diện hàng loạt</Link></li><li><Link to="/vuon">Vườn của tôi</Link></li></ul></div>
            <div><h3>Tìm hiểu</h3><ul><li><Link to="/ket-qua">Kết quả thực nghiệm</Link></li><li><Link to="/lop-benh">28 lớp bệnh</Link></li><li><Link to="/phuong-phap">Phương pháp</Link></li></ul></div>
            <div><h3>Đề tài</h3><ul className="muted"><li>Trần Ngọc Khuyến</li><li>Nguyễn Minh Thắng</li><li>GVHD: Phạm Văn Cường</li></ul></div>
          </div>
          <div className="footer__legal">
            <span>© {new Date().getFullYear()} RL-YOLO</span>
            <span>{meta ? `${meta.model_name} · ${meta.device.toUpperCase()}${meta.model_ready ? '' : ' · chưa có file model'}` : ''}</span>
          </div>
        </div>
      </footer>
    </>
  )
}
