import { useEffect, useRef, useState } from 'react'

/** UC14: chụp ảnh bằng camera. Trình duyệt chỉ cho mở camera trên localhost hoặc HTTPS. */
export default function Camera({ onCapture }: { onCapture: (f: File) => void }) {
  const video = useRef<HTMLVideoElement>(null)
  const [err, setErr] = useState<string | null>(null)
  const [ready, setReady] = useState(false)

  useEffect(() => {
    let stream: MediaStream | undefined
    navigator.mediaDevices?.getUserMedia({ video: { facingMode: 'environment' } })
      .then((s) => { stream = s; if (video.current) { video.current.srcObject = s; setReady(true) } })
      .catch(() => setErr('Không mở được camera. Trình duyệt chỉ cho phép camera trên localhost hoặc HTTPS; hãy dùng "Tải ảnh lên" (điện thoại sẽ cho chọn Chụp ảnh).'))
    if (!navigator.mediaDevices) setErr('Trình duyệt này không hỗ trợ camera ở địa chỉ hiện tại. Hãy dùng "Tải ảnh lên".')
    return () => stream?.getTracks().forEach((t) => t.stop())
  }, [])

  const shot = () => {
    const v = video.current!
    const c = document.createElement('canvas')
    c.width = v.videoWidth; c.height = v.videoHeight
    c.getContext('2d')!.drawImage(v, 0, 0)
    c.toBlob((b) => b && onCapture(new File([b], `camera_${Date.now().toString(36)}.jpg`, { type: 'image/jpeg' })), 'image/jpeg', 0.92)
  }
  if (err) return <div className="notice notice--warn">{err}</div>
  return (
    <div style={{ display: 'grid', gap: 12 }}>
      <video ref={video} autoPlay playsInline muted style={{ width: '100%', borderRadius: 12, background: '#000' }} aria-label="Hình từ camera" />
      <button className="btn btn--secondary" disabled={!ready} onClick={shot}>Chụp ảnh</button>
    </div>
  )
}
