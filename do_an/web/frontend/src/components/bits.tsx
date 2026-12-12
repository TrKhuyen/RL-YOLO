import type { CSSProperties, ReactNode } from 'react'
import { Select } from 'antd'
import { useClasses, useMeta } from '../hooks'

const BANNERS = ['ca_chua_kham', 'tao_gi_sat', 'bi_phan_trang', 'ca_chua_moc_suong', 'ngo_dom_xam_chay_la', 'ot_chuong_dom_la', 'tao_ghe', 'ca_chua_dom_septoria']

/** Ảnh nền động: 4 ảnh lá lần lượt hiện, mỗi ảnh zoom + trượt chậm rồi mờ sang ảnh sau (CSS .bgshow); cả khối trôi chậm khi cuộn. */
export function BgShow({ start = 0 }: { start?: number }) {
  return (
    <div className="bgshow" aria-hidden="true">
      {[0, 1, 2, 3].map((i) => <div key={i} style={{ backgroundImage: `url(/static/samples/${BANNERS[(start + i * 2) % BANNERS.length]}.jpg)`, '--i': i } as CSSProperties} />)}
    </div>
  )
}

/** Đầu trang dạng banner: ảnh nền động, phủ lớp tối, menu trong suốt nằm đè lên (đổi nền khi cuộn, xem Layout). */
export function PageHead({ title, lead, children }: { title: string; lead?: string; children?: ReactNode }) {
  const start = [...title].reduce((n, ch) => n + ch.charCodeAt(0), 0) % BANNERS.length   // mỗi trang bắt đầu bằng một ảnh khác
  return (
    <div className="banner">
      <BgShow start={start} />
      <div className="banner__in">
        <div className="page__head" data-enter>
          <h1>{title}</h1>
          {lead && <p>{lead}</p>}
          {children}
        </div>
      </div>
    </div>
  )
}

export function Stat({ value, label }: { value: ReactNode; label: ReactNode }) {
  return <div className="stat"><div className="stat__v">{value}</div><div className="stat__l">{label}</div></div>
}

export function Chip({ kind, children }: { kind?: 'ok' | 'bad' | 'warn' | 'info'; children: ReactNode }) {
  return <span className={`chip ${kind ? `chip--${kind}` : ''}`}>{children}</span>
}

// bỏ dấu tiếng Việt để gõ "dom la" vẫn ra "Đốm lá"
const plain = (s: string) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/đ/gi, 'd').toLowerCase()

/** Ô chọn một trong 28 lớp: bấm là hiện cả danh sách, gõ không dấu cũng tìm được (tên Việt, tên Anh, loại cây).
 *  `suggest`: các lớp đưa lên nhóm "Gợi ý" đầu danh sách (vd. lớp đã có trong ảnh). */
export function ClassSelect({ value, onChange, placeholder, style, suggest = [] }: { value?: number; onChange: (v: number) => void; placeholder?: string; style?: React.CSSProperties; suggest?: number[] }) {
  const classes = useClasses().data
  const meta = useMeta().data
  const opt = (i: number) => {
    const en = meta!.class_names[i]; const c = classes?.[i]
    return { value: i, label: `${c?.name_vi ?? en} · ${en}`, search: plain(`${c?.name_vi ?? ''} ${en} ${c?.plant ?? ''}`) }
  }
  const all = (meta?.class_names ?? []).map((_, i) => i)
  const top = [...new Set(suggest)].filter((i) => i < all.length)
  type Opt = ReturnType<typeof opt>
  const options: (Opt | { label: string; options: Opt[] })[] = top.length
    ? [{ label: 'Gợi ý: lớp có trong ảnh này', options: top.map(opt) }, { label: 'Tất cả lớp', options: all.filter((i) => !top.includes(i)).map(opt) }]
    : all.map(opt)
  return <Select showSearch value={value} onChange={onChange} options={options} placeholder={placeholder ?? 'Bấm để chọn lớp, hoặc gõ tên (không dấu cũng được)'}
    style={{ width: '100%', ...style }} listHeight={320} notFoundContent="Không có lớp nào khớp"
    filterOption={(q, o) => !!o && 'search' in o && plain(q).split(/\s+/).every((w) => (o.search as string).includes(w))} />
}

