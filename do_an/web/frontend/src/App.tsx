import { lazy, Suspense } from 'react'
import { Navigate, Outlet, Route, Routes, useLocation } from 'react-router-dom'
import { Spin } from 'antd'
import Layout from './components/Layout'
import Home from './pages/Home'
import Detect from './pages/Detect'
import { useMe } from './hooks'

// Các trang nặng (biểu đồ, bảng) tải khi cần.
const Batch = lazy(() => import('./pages/Batch'))
const Results = lazy(() => import('./pages/Results'))
const Classes = lazy(() => import('./pages/Classes'))
const Method = lazy(() => import('./pages/Method'))
const Account = lazy(() => import('./pages/Account'))
const Gardens = lazy(() => import('./pages/Gardens'))
const History = lazy(() => import('./pages/History'))
const SessionDetail = lazy(() => import('./pages/SessionDetail'))
const FeedbackPage = lazy(() => import('./pages/FeedbackPage'))
const Admin = lazy(() => import('./pages/Admin'))

function Guard({ admin }: { admin?: boolean }) {
  const { user, loading } = useMe()
  const loc = useLocation()
  if (loading) return <div className="page wrap"><Spin /></div>
  if (!user) return <Navigate to="/tai-khoan" state={{ from: loc.pathname }} replace />
  if (admin && user.role !== 'admin') return <Navigate to="/" replace />
  return <Outlet />
}

export default function App() {
  return (
    <Suspense fallback={<div className="page wrap"><Spin /></div>}>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Home />} />
          <Route path="nhan-dien" element={<Detect />} />
          <Route path="hang-loat" element={<Batch />} />
          <Route path="ket-qua" element={<Results />} />
          <Route path="lop-benh" element={<Classes />} />
          <Route path="phuong-phap" element={<Method />} />
          <Route path="tai-khoan" element={<Account />} />
          <Route element={<Guard />}>
            <Route path="vuon" element={<Gardens />} />
            <Route path="lich-su" element={<History />} />
            <Route path="lich-su/:id" element={<SessionDetail />} />
            <Route path="lich-su/:id/phan-hoi" element={<FeedbackPage />} />
          </Route>
          <Route element={<Guard admin />}>
            <Route path="quan-tri" element={<Admin />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </Suspense>
  )
}
