import { useEffect, useRef, useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { App, Button, Checkbox } from 'antd'
import { api, errText, num, type SessionDetail } from '../api'
import BoxImage, { toDraw } from './BoxImage'
import { useClassName } from '../hooks'
import { Chip, ClassSelect } from './bits'

const COLORS = { correct: '#7fd1a0', wrong: '#f08a80', relabel: '#e6a24a', none: '#94a3b8', missed: '#e6c36a' }
const OPTIONS = [['correct', 'Đúng'], ['wrong', 'Sai'], ['relabel', 'Sửa lớp']] as const

/** UC15: mọi hộp mặc định là Đúng; người dùng chỉ sửa hộp Sai / Sửa lớp, khoanh thêm lá bị bỏ sót bằng cách kéo khung trên ảnh. */
export default function FeedbackPanel({ detail, src }: { detail: SessionDetail; src: string }) {
  const { message } = App.useApp()
  const qc = useQueryClient()
  const sid = detail.session_id!
  const className = useClassName()
  const [pendingRelabel, setPending] = useState<Set<number>>(new Set())
  const [rect, setRect] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(null)
  const [missedCls, setMissedCls] = useState<number | undefined>()
  const refresh = () => qc.invalidateQueries({ queryKey: ['session', sid] })
  const onError = (e: unknown) => message.error(errText(e))

  // thay đổi Đúng / Sai / Sửa lớp giữ ở trình duyệt, bấm Lưu mới ghi xuống CSDL
  const [draft, setDraft] = useState<Record<number, { verdict: string; cls?: number }>>({})
  const save = useMutation({
    mutationFn: () => Promise.all(Object.entries(draft).map(([box, v]) => api.setVerdict(sid, Number(box), v.verdict, v.cls))),
    onSuccess: () => { setDraft({}); refresh(); message.success('Đã lưu phản hồi') }, onError,
  })
  const addMissed = useMutation({ mutationFn: () => api.addMissed(sid, { ...rect!, class_id: missedCls! }), onSuccess: () => { setRect(null); setMissedCls(undefined); refresh() }, onError })
  const delMissed = useMutation({ mutationFn: (id: number) => api.removeMissed(id), onSuccess: refresh, onError })

  const n = detail.boxes.length
  const fb = detail.feedback
  const verdictOf = (id: number) => draft[id]?.verdict ?? fb[String(id)]?.verdict ?? 'correct'
  const allCorrect = n > 0 && detail.boxes.every((b) => verdictOf(b.id!) === 'correct' && !pendingRelabel.has(b.id!))
  const dirty = Object.keys(draft).length > 0

  // mở trang phản hồi thì lưu Đúng cho mọi hộp chưa đánh giá (danhdauTatcaDung), người dùng chỉ cần sửa hộp sai
  const seeded = useRef(false)
  useEffect(() => {
    if (seeded.current) return
    seeded.current = true
    const todo = detail.boxes.filter((b) => !detail.feedback[String(b.id)])
    if (todo.length) Promise.all(todo.map((b) => api.setVerdict(sid, b.id!, 'correct'))).then(refresh, onError)
  }, [detail, sid])
  const setPend = (id: number, on: boolean) => setPending((s) => { const t = new Set(s); if (on) t.add(id); else t.delete(id); return t })

  const mark = (id: number, v: string, cls?: number) => setDraft((d) => {
    const t = { ...d }
    const saved = fb[String(id)]
    if (saved?.verdict === v && (v !== 'relabel' || saved.class_id === cls)) delete t[id]   // trùng với cái đã lưu thì không cần lưu lại
    else t[id] = { verdict: v, cls }
    return t
  })
  const click = (id: number, v: string) => {
    if (v === 'relabel') { setPend(id, true); return }
    setPend(id, false)
    mark(id, v)
  }
  const markAll = () => { setPending(new Set()); detail.boxes.forEach((b) => mark(b.id!, 'correct')) }
  const draws = [
    ...detail.boxes.map((b, k) => toDraw(b, COLORS[verdictOf(b.id!) as keyof typeof COLORS] ?? COLORS.none, `#${k + 1}`)),
    ...detail.missed.map((f) => ({ x1: f.x1!, y1: f.y1!, x2: f.x2!, y2: f.y2!, color: COLORS.missed, label: 'thêm', dashed: true })),
    ...(rect ? [{ ...rect, color: COLORS.missed, dashed: true }] : []),
  ]

  return (
    <section aria-labelledby="fbh" style={{ display: 'grid', gap: 16 }}>
      <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
        <h3 id="fbh" style={{ fontSize: 24 }}>Phản hồi kết quả</h3>
        {detail.missed.length > 0 && <Chip kind="warn">{detail.missed.length} lá bỏ sót đã thêm</Chip>}
      </div>
      <p className="muted measure">Mọi hộp mặc định là Đúng (đã được lưu sẵn). Chỉ cần bấm Sai hoặc Sửa lớp ở hộp model nhận sai rồi bấm Lưu, và khoanh thêm lá model bỏ sót. Quản trị viên có thể xuất phản hồi này để cải thiện model ở vòng sau.</p>
      <div className="split">
        <div style={{ display: 'grid', gap: 12 }}>
          {detail.image_missing ? <div className="notice notice--warn">Không còn ảnh gốc nên không khoanh thêm được.</div> : (
            <>
              <BoxImage src={src} width={detail.image.width} height={detail.image.height} boxes={draws} alt="Ảnh để phản hồi" onDraw={(r) => setRect(r)} />
              <p className="muted" style={{ fontSize: 14 }}>Thêm lá bị bỏ sót: giữ chuột và kéo một khung quanh chiếc lá, chọn lớp, rồi bấm Thêm. Xanh = đúng, đỏ = sai, cam = sửa lớp, xám = đang lưu, vàng nét đứt = lá thêm.</p>
              {rect && (
                <div className="card" style={{ display: 'grid', gap: 12 }}>
                  <span className="mono muted">x {rect.x1.toFixed(0)}–{rect.x2.toFixed(0)}, y {rect.y1.toFixed(0)}–{rect.y2.toFixed(0)}</span>
                  <ClassSelect value={missedCls} onChange={setMissedCls} suggest={detail.boxes.map((b) => b.cls)} placeholder="Lớp của lá bỏ sót: bấm để chọn, hoặc gõ tên (không dấu cũng được)" />
                  <div className="btn-row">
                    <Button type="primary" disabled={missedCls == null} loading={addMissed.isPending} onClick={() => addMissed.mutate()}>Thêm lá bỏ sót</Button>
                    <Button onClick={() => setRect(null)}>Bỏ khung</Button>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
        <div style={{ display: 'grid', gap: 12 }}>
          {n > 0 && (
            <div style={{ display: 'flex', gap: 12, alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap' }}>
              <Checkbox checked={allCorrect} onChange={(e) => e.target.checked && markAll()}>Đánh dấu tất cả là Đúng</Checkbox>
              <Button type="primary" disabled={!dirty} loading={save.isPending} onClick={() => save.mutate()}>{dirty ? 'Lưu phản hồi' : 'Đã lưu'}</Button>
            </div>
          )}
          {n === 0 && <div className="notice">Model không đưa ra hộp nào. Nếu ảnh có lá, hãy khoanh thêm ở hình bên cạnh.</div>}
          {detail.boxes.map((b, k) => {
            const cur = pendingRelabel.has(b.id!) ? 'relabel' : verdictOf(b.id!)
            const relCls = draft[b.id!]?.verdict === 'relabel' ? draft[b.id!].cls : !draft[b.id!] && fb[String(b.id)]?.verdict === 'relabel' ? fb[String(b.id)].class_id ?? undefined : undefined
            return (
              <div className="fbrow" key={b.id}>
                <div className="fbrow__head"><b>#{k + 1} · {b.name_vi}</b><span className="muted">tin cậy {num(b.conf)}</span></div>
                <div className="seg" role="group" aria-label={`Đánh giá hộp ${k + 1}`}>
                  {OPTIONS.map(([v, label]) => <button key={v} aria-pressed={cur === v} onClick={() => click(b.id!, v)}>{label}</button>)}
                </div>
                {cur === 'relabel' && (
                  <>
                    <ClassSelect value={relCls} placeholder="Lớp đúng của lá này"
                      suggest={detail.boxes.map((x) => x.cls).filter((c) => c !== b.cls)}
                      onChange={(c) => { setPend(b.id!, false); mark(b.id!, 'relabel', c) }} />
                    {relCls == null && <span className="muted" style={{ fontSize: 14 }}>Chọn lớp đúng (khác lớp model đưa ra).</span>}
                  </>
                )}
              </div>
            )
          })}
          {detail.missed.map((f) => (
            <div className="fbrow" key={f.id} style={{ gridAutoFlow: 'column', alignItems: 'center', justifyContent: 'space-between' }}>
              <span>Lá bỏ sót: <b>{f.class_id != null ? className(f.class_id) : ''}</b></span>
              <Button size="small" onClick={() => delMissed.mutate(f.id)}>Xóa</Button>
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}
