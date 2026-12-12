import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { Link } from 'react-router-dom'
import BoxImage, { classColor, STATUS_COLOR, type DrawBox } from '../components/BoxImage'
import { Stat } from '../components/bits'
import { useClasses, useMeta } from '../hooks'
import data from '../homeData.json'

type Sample = (typeof data)[keyof typeof data]
const RUST = data['tao_gi_sat.jpg'] as Sample
const TOMATO = data['ca_chua_kham.jpg'] as Sample

const byClass = (s: Sample): DrawBox[] => s.boxes.map((b) => ({ x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2, color: classColor(b.cls) }))
const byStatus = (s: Sample): DrawBox[] => [
  ...s.boxes.map((b) => ({ x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2, color: STATUS_COLOR[b.status ?? ''] ?? STATUS_COLOR.FP_BACKGROUND })),
  ...s.fn.map((b) => ({ x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2, color: STATUS_COLOR.FN, dashed: true })),
]

// Video nền: Farm Robot, kệ media của MotionSites (11 MB, phát từ CDN). shortcut: cần mạng; muốn chạy offline thì tải về assets/
const HERO_VIDEO = 'https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20260622_204103_f607742e-09da-4cf5-bb06-4e67b0a531de.mp4'

const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** Video nền có nút dừng / phát (video tự chạy quá 5 giây phải dừng được); tự dừng khi ra khỏi màn hình. Máy bật giảm chuyển động: không tự phát. */
function BgVideo({ className }: { className: string }) {
  const ref = useRef<HTMLVideoElement>(null)
  const [playing, setPlaying] = useState(() => !reduced())
  const [seen, setSeen] = useState(false)
  useEffect(() => {
    const io = new IntersectionObserver(([e]) => setSeen(e.isIntersecting))
    io.observe(ref.current!); return () => io.disconnect()
  }, [])
  useEffect(() => { const v = ref.current!; if (playing && seen) v.play().catch(() => setPlaying(false)); else v.pause() }, [playing, seen])
  return (
    <>
      <video ref={ref} className={className} src={HERO_VIDEO} muted loop playsInline preload="auto" aria-hidden="true" />
      <button className="vid-toggle" onClick={() => setPlaying(!playing)} aria-label={playing ? 'Dừng video nền' : 'Phát video nền'}>
        <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true">{playing ? <path d="M7 5h3v14H7zM14 5h3v14h-3z" /> : <path d="M8 5v14l11-7z" />}</svg>
        {playing ? 'Dừng' : 'Phát video'}
      </button>
    </>
  )
}

/** Hiện dần khi cuộn tới: mọi phần tử [data-reveal] trong trang nhận data-in một lần (độ trễ lấy từ --d). */
function useReveal() {
  useEffect(() => {
    const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.setAttribute('data-in', ''); io.unobserve(e.target) } }),
      { threshold: 0.15, rootMargin: '0px 0px -10% 0px' })
    document.querySelectorAll('[data-reveal]').forEach((el) => io.observe(el))
    return () => io.disconnect()
  }, [])
}

/** Tiêu đề hiện từng chữ: mờ, từ dưới lên, rồi nét (CSS .bw). */
function BlurWords({ text, base = 0 }: { text: string; base?: number }) {
  return <>{text.split(' ').map((w, i) => <span key={i} className="bw" style={{ '--i': i, '--base': `${base}ms` } as CSSProperties}>{w}{' '}</span>)}</>
}

/** Đoạn văn sáng dần từng chữ theo tốc độ cuộn; từ bọc trong *...* được nhấn màu. */
function ScrollWords({ text }: { text: string }) {
  const ref = useRef<HTMLParagraphElement>(null)
  useEffect(() => {
    const el = ref.current!, spans = [...el.querySelectorAll<HTMLSpanElement>('span')], n = spans.length
    let tick = false
    const update = () => {
      tick = false
      const r = el.getBoundingClientRect(), vh = window.innerHeight
      const p = reduced() ? 1 : Math.min(1, Math.max(0, (0.85 * vh - r.top) / (0.6 * vh + r.height)))
      spans.forEach((s, i) => { const t = Math.min(1, Math.max(0, (p - (i / n - 0.1)) / 0.15)); s.style.opacity = (0.15 + 0.85 * t).toFixed(3) })
    }
    const on = () => { if (!tick) { tick = true; requestAnimationFrame(update) } }
    update(); window.addEventListener('scroll', on, { passive: true }); window.addEventListener('resize', on)
    return () => { window.removeEventListener('scroll', on); window.removeEventListener('resize', on) }
  }, [])
  return (
    <p ref={ref} className="manifesto">
      {(() => { let on = false; return text.split(' ').map((w, i) => {   // *...* có thể trải qua nhiều từ
        const hl = on || w.startsWith('*'); if (w.startsWith('*')) on = true; if (w.endsWith('*')) on = false
        return <span key={i} className={hl ? 'hl' : undefined}>{w.replace(/\*/g, '')} </span>
      }) })()}
    </p>
  )
}

/** Số đếm lên khi cuộn tới (easeOutCubic). Giá trị cuối có sẵn trong HTML nên không có JS vẫn đúng. */
function CountUp({ to, dec = 0, suffix = '', i = 0 }: { to: number; dec?: number; suffix?: string; i?: number }) {
  const ref = useRef<HTMLSpanElement>(null)
  const fmt = (v: number) => v.toFixed(dec).replace('.', ',') + suffix
  useEffect(() => {
    if (reduced()) return
    const el = ref.current!
    const io = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return
      io.disconnect(); el.textContent = fmt(0)
      setTimeout(() => {
        const t0 = performance.now(), dur = 1500 + i * 80
        requestAnimationFrame(function f(now) { const t = Math.min(1, (now - t0) / dur); el.textContent = fmt(to * (1 - (1 - t) ** 3)); if (t < 1) requestAnimationFrame(f) })
      }, 300 + i * 90)
    }, { threshold: 0.25 })
    io.observe(el); return () => io.disconnect()
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  return <span ref={ref} className="proof__val">{fmt(to)}</span>
}

/** Hai hàng ảnh 28 lớp trôi ngược chiều (danh sách nhân đôi để vòng lặp liền mạch); rê chuột thì dừng. */
function ClassMarquee() {
  const cls = useClasses().data?.filter((c) => c.image) ?? []
  if (!cls.length) return null
  const half = Math.ceil(cls.length / 2)
  const row = (list: typeof cls, rev: boolean) => (
    <div className={`marquee ${rev ? 'marquee--rev' : ''}`}>
      <div className="marquee__track">
        {[...list, ...list].map((c, k) => (
          <Link key={k} to="/lop-benh" className="mcard" aria-hidden={k >= list.length} tabIndex={k >= list.length ? -1 : undefined}>
            <img src={c.image} alt="" loading="lazy" />
            <span><b>{c.name_vi}</b><i className={c.is_healthy ? 'ok' : 'bad'}>{c.is_healthy ? 'Khỏe' : 'Bệnh'}</i></span>
          </Link>
        ))}
      </div>
    </div>
  )
  return <div className="marquees">{row(cls.slice(0, half), false)}{row(cls.slice(half), true)}</div>
}

/** Moment "pinned-chapters": mục đứng yên hai màn hình cuộn, ba bước mở lần lượt, ảnh bên phải đổi theo (chỉ trong mục này). */
function Chapters() {
  const ref = useRef<HTMLElement>(null)
  const [step, setStep] = useState(0)
  useEffect(() => {
    const on = () => {
      const r = ref.current!.getBoundingClientRect()
      const p = Math.min(Math.max(-r.top / (r.height - window.innerHeight), 0), 0.999)
      setStep(Math.floor(p * 3))
    }
    on(); window.addEventListener('scroll', on, { passive: true }); window.addEventListener('resize', on)
    return () => { window.removeEventListener('scroll', on); window.removeEventListener('resize', on) }
  }, [])
  const steps = [
    ['Chọn một ảnh lá', 'Tải ảnh JPG hoặc PNG, chọn ảnh mẫu hoặc chụp bằng camera.'],
    ['Model khoanh từng lá', 'YOLOv8n gọi tên lớp và độ tin cậy của mỗi hộp, trung vị 73 ms một ảnh trên CPU.'],
    ['Đối chiếu và gửi phản hồi', 'Có nhãn thật thì tô đúng, báo nhầm, bỏ sót. Bạn đánh dấu từng hộp Đúng hay Sai để cải thiện model.'],
  ]
  const frame = (i: number, boxes: DrawBox[]) => (
    <div data-on={step === i} aria-hidden={step !== i}><BoxImage src="/static/samples/ca_chua_kham.jpg" width={TOMATO.w} height={TOMATO.h} boxes={boxes} alt={`Bước ${i + 1}: ${steps[i][0]}`} /></div>
  )
  return (
    <section className="chapters" ref={ref} aria-labelledby="cach">
      <div className="chapters__stick"><div className="wrap chapters__grid">
        <div>
          <h2 id="cach" style={{ marginBottom: 48 }}>Nhận diện bệnh lá trong ba bước</h2>
          <div className="chapters__list">
            {steps.map(([t, d], i) => <div key={t} className="chapter" aria-current={step === i}><h3>{i + 1}. {t}</h3><p>{d}</p></div>)}
          </div>
        </div>
        <div className="chapters__frame">{frame(0, [])}{frame(1, byClass(TOMATO))}{frame(2, byStatus(TOMATO))}</div>
      </div></div>
    </section>
  )
}

const TRY: [string, string][] = [['ngo_dom_xam_chay_la.jpg', 'Ngô đốm xám'], ['ot_chuong_dom_la.jpg', 'Ớt chuông đốm lá'], ['tao_ghe.jpg', 'Táo ghẻ'], ['ca_chua_moc_suong.jpg', 'Cà chua mốc sương']]

/** mAP50–95 của ba model trên một trục cắt từ 37,5 đến 39. */
function Dots() {
  const pts: [number, string, string, boolean][] = [[37.82, '37,82', 'S0 · KB1 train thường', false], [38.51, '38,51', 'TPE · trial 2', false], [38.71, '38,71', 'Hybrid · model trên web', true]]
  const x = (v: number) => `${((v - 37.5) / (39 - 37.5)) * 100}%`
  return (
    <div className="pair" role="img" aria-label="mAP50–95: S0 37,82; TPE 38,51; Hybrid 38,71">
      <div className="dots">
        <div className="dots__axis" />
        {pts.map(([v, t, , top]) => <span key={t} className={`dots__pt ${top ? 'dots__pt--top' : ''}`} style={{ left: x(v) }} />)}
        {pts.map(([v, t, , top]) => <span key={t} className={`dots__lab ${top ? 'dots__lab--up' : ''}`} style={{ left: x(v) }}>{t}</span>)}
      </div>
      <div className="grid grid--3">{pts.map(([, t, l, top]) => <Stat key={t} value={t} label={top ? <b style={{ color: 'var(--p-accent)' }}>{l}</b> : l} />)}</div>
    </div>
  )
}

export default function Home() {
  const meta = useMeta().data
  const map = meta ? meta.model_val_map : 38.71
  useReveal()

  return (
    <>
      <section className="hero hero--video" aria-labelledby="h1">
        <BgVideo className="hero__video" />
        <div className="wrap">
          <div className="hero__center">
            <span className="chip-lime rise" style={{ '--d': '0ms' } as CSSProperties}>YOLOv8n · 28 loại lá khỏe và bệnh</span>
            <h1 id="h1"><BlurWords text="Nhìn lá, biết bệnh trước khi lan ra cả vườn" base={150} /></h1>
            <p className="hero__lead rise" style={{ '--d': '950ms' } as CSSProperties}>Chụp một chiếc lá, model khoanh từng lá trong ảnh và gọi tên bệnh trong chưa đầy một giây. Chạy trên CPU, không cần mạng.</p>
            <div className="btn-row rise" style={{ justifyContent: 'center', '--d': '1100ms' } as CSSProperties}>
              <Link to="/nhan-dien" className="btn btn--primary">Nhận diện lá bệnh</Link>
              <Link to="/ket-qua" className="btn btn--secondary">Xem kết quả thực nghiệm</Link>
            </div>
            <p className="hero__proof rise" style={{ '--d': '1250ms' } as CSSProperties}>mAP50–95 {map.toFixed(2).replace('.', ',')}% trên 479 ảnh validation · Trần Ngọc Khuyến, Nguyễn Minh Thắng</p>
          </div>
        </div>
        <div className="hero__glass rise" style={{ '--d': '1450ms' } as CSSProperties} role="group" aria-label="Kết quả đối chiếu trên ảnh mẫu">
          <span className="mono">tao_gi_sat.jpg · ảnh mẫu</span>
          <b>{RUST.boxes.length} lá phát hiện</b>
          <span>{RUST.tp} đúng · {RUST.fp} báo nhầm · {RUST.fn_n} bỏ sót so với nhãn thật</span>
        </div>
      </section>

      <section className="intro" aria-label="Giới thiệu">
        <div className="wrap">
          <span className="eyebrow" data-reveal>Vì sao cần nhận diện sớm</span>
          <ScrollWords text="Một chiếc lá bệnh phát hiện sớm có thể giữ lại *cả vườn.* RL-YOLO khoanh từng lá trong ảnh, gọi tên *28 loại* lá khỏe và bệnh trên táo, cà chua, ngô, ớt chuông và nhiều loại cây khác, rồi theo dõi *tỉ lệ lá bệnh* của vườn qua từng lần kiểm tra." />
        </div>
      </section>

      <section className="proof" aria-label="Số liệu chính">
        <div className="wrap proof__grid">
          <div className="proof__item" data-reveal style={{ '--d': '0ms' } as CSSProperties}><CountUp to={28} i={0} /><span>lớp lá khỏe và bệnh</span></div>
          <div className="proof__item" data-reveal style={{ '--d': '150ms' } as CSSProperties}><CountUp to={map} dec={2} suffix="%" i={1} /><span>mAP50–95 trên tập validation</span></div>
          <div className="proof__item" data-reveal style={{ '--d': '300ms' } as CSSProperties}><CountUp to={73} suffix=" ms" i={2} /><span>trung vị mỗi ảnh trên CPU</span></div>
          <div className="proof__item" data-reveal style={{ '--d': '450ms' } as CSSProperties}><CountUp to={479} i={3} /><span>ảnh validation dùng để chấm</span></div>
        </div>
      </section>

      <Chapters />

      <section className="band band--alt band--marquee" aria-labelledby="lop">
        <div className="wrap">
          <div className="band__head" data-reveal><h2 id="lop">28 loại lá model nhận ra</h2>
            <p>Mỗi ảnh là một lớp trong bộ dữ liệu, gồm cả lá khỏe lẫn lá bệnh. Rê chuột lên để dừng lại xem.</p></div>
        </div>
        <ClassMarquee />
        <div className="wrap"><div className="btn-row" style={{ marginTop: 40 }} data-reveal><Link to="/lop-benh" className="btn btn--secondary">Xem chi tiết 28 lớp</Link></div></div>
      </section>

      <section className="band" aria-labelledby="mh">
        <div className="wrap">
          <div className="band__head" data-reveal><h2 id="mh">Model Hybrid: TPE rồi DPO</h2>
            <p>TPE chọn learning rate và weight decay, DPO dạy nhánh phân lớp giữ hộp nào, bỏ hộp nào. Web chỉ chạy model cuối.</p></div>
          <div className="card" data-reveal style={{ '--d': '120ms' } as CSSProperties}><Dots /></div>
          <p style={{ margin: '24px 0 32px', fontSize: 14, color: 'var(--ink-2)' }} data-reveal>mAP50–95 (%), YOLOv8n, một seed: mức tăng nhỏ (+0,89 so với S0), kết quả sơ bộ.</p>
          <div className="btn-row" data-reveal><Link to="/phuong-phap" className="btn btn--secondary">Đọc phương pháp</Link></div>
        </div>
      </section>

      <section className="band band--alt" aria-labelledby="lb">
        <div className="wrap">
          <div className="band__head" data-reveal><h2 id="lb">Ảnh mẫu để thử ngay</h2><p>Bốn ảnh trong tập test của đề tài, kèm nhãn thật để đối chiếu đúng, báo nhầm, bỏ sót.</p></div>
          <div className="grid grid--4">
            {TRY.map(([file, label], i) => (
              <Link key={file} to={`/nhan-dien?mau=${file}`} className="scard" data-reveal style={{ '--d': `${i * 100}ms` } as CSSProperties}>
                <img src={`/static/samples/${file}`} alt={`Ảnh mẫu ${label}`} loading="lazy" />
                <span className="scard__label"><b>{label}</b><span className="scard__pill">Thử ảnh này →</span></span>
              </Link>
            ))}
          </div>
        </div>
      </section>

      <section className="outro" aria-labelledby="dt">
        <BgVideo className="outro__video" />
        <div className="wrap outro__grid">
          <div data-reveal>
            <h2 id="dt">Nhận diện ảnh lá của bạn</h2>
            <p>Khách chạy được ngay, kết quả không lưu. Đăng nhập để lưu lịch sử, theo dõi vườn và gửi phản hồi.</p>
            <div className="btn-row"><Link to="/nhan-dien" className="btn btn--primary">Nhận diện lá bệnh</Link><Link to="/hang-loat" className="btn btn--secondary">Nhận diện hàng loạt</Link></div>
          </div>
          <div className="outro__glass" data-reveal style={{ '--d': '150ms' } as CSSProperties} role="group" aria-label="Kết quả trên ảnh cà chua">
            <span className="mono">Kết quả · ca_chua_kham.jpg</span>
            <BoxImage src="/static/samples/ca_chua_kham.jpg" width={TOMATO.w} height={TOMATO.h} boxes={byClass(TOMATO)} alt="Ảnh lá cà chua với các hộp nhận diện" />
          </div>
        </div>
      </section>
    </>
  )
}
