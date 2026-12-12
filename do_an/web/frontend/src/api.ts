// Client API: một chỗ duy nhất gọi backend. Cookie đăng nhập đi kèm mọi request (cùng origin nhờ proxy).

export type Role = 'user' | 'admin'
export interface User { id: number; username: string; full_name: string; email: string; role: Role }
export interface Box {
  id: number | null; cls: number; name: string; name_vi: string; conf: number
  x1: number; y1: number; x2: number; y2: number; status: string | null; iou: number | null
}
export interface Metrics { tp: number; fp: number; fn: number; precision: number | null; recall: number | null; f1: number | null }
export interface Run {
  image: { name: string; width: number; height: number }
  conf: number; iou: number; inference_ms: number; session_id: number | null
  boxes: Box[]; gt_boxes: Box[]; has_ground_truth: boolean; metrics: Metrics | null
  label_error?: string | null; export_json?: string
}
export interface Feedback { id: number; verdict: 'correct' | 'wrong' | 'relabel' | 'missed'; class_id: number | null; box_id: number | null; x1: number | null; y1: number | null; x2: number | null; y2: number | null }
export interface SessionDetail extends Run {
  created_at: string; image_missing: boolean; garden_id: number | null; batch_id: number | null
  feedback: Record<string, Feedback>; missed: Feedback[]
}
export interface SessionRow {
  id: number; created_at: string; image_name: string | null; garden_id: number | null; garden: string | null
  num_boxes: number; num_diseased: number | null; has_ground_truth: boolean; tp: number | null; fp: number | null; fn: number | null
  conf: number; iou: number; feedback_count: number; batch_id: number | null
}
export interface Meta {
  model_name: string; model_val_map: number; imgsz: number; model_ready: boolean; device: string
  default_conf: number; default_iou: number; max_upload_mb: number; max_batch: number; batch_max_side: number
  alert_rise: number; match_iou: number; class_names: string[]
}
export interface DiseaseClass { id: number; name_vi: string; plant: string; is_healthy: boolean; description: string | null; treatment: string | null; image?: string }
export interface Garden { id: number; name: string; location: string | null; note: string | null }
export interface GardenCard extends Garden { plants: string[]; n_points: number; n_images: number; last_ratio: number | null; last_when: string | null; alert: string | null; main: string | null }
export interface Timeline {
  alert: string | null; alert_rise: number; top_diseases: { name: string; count: number }[]
  points: { when: string; label: string; n_images: number; n_boxes: number; n_diseased: number; ratio: number | null; batch_id: number | null; session_id: number | null }[]
}
export interface BatchItem { index: number; name: string; ok: boolean; error: string | null; n_boxes: number; n_diseased: number; main_disease: string | null; ms: number | null; width: number | null; height: number | null; boxes: Box[] }
export interface BatchStatus {
  status: 'running' | 'done' | 'error'; progress: number; message: string; notes: string[]; saved_batch_id: number | null
  summary: { n_images: number; n_failed: number; n_boxes: number; n_diseased: number; ratio: number | null; total_ms: number; by_class: [string, number][] } | null
  items: BatchItem[]
}

export interface AdminOverview { n_users: number; n_active: number; n_sessions: number; n_batches: number; n_boxes: number; n_diseased: number; n_feedbacks: number }
export interface AdminUser extends User {
  is_active: boolean; created_at: string; last_detect_at: string | null
  n_sessions: number; n_batches: number; n_gardens: number; n_feedbacks: number; n_boxes: number; n_diseased: number; ratio: number | null
}
export interface AdminUserDetail {
  user: AdminUser; per_day: { day: string; n: number }[]; top_diseases: { name: string; count: number }[]
  gardens: { id: number; name: string; n_sessions: number }[]
  recent: { id: number; created_at: string; image_name: string | null; num_boxes: number; num_diseased: number | null; batch_id: number | null; garden_id: number | null }[]
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) { super(message); this.status = status }
}

async function call<T>(method: string, url: string, body?: unknown): Promise<T> {
  const isForm = body instanceof FormData
  const res = await fetch(url, {
    method, credentials: 'same-origin',
    headers: body && !isForm ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? (isForm ? body : JSON.stringify(body)) : undefined,
  })
  if (!res.ok) {
    let msg = res.statusText
    try { const j = await res.json(); msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail) } catch { /* không phải JSON */ }
    throw new ApiError(res.status, msg)
  }
  return res.status === 204 ? (undefined as T) : res.json()
}
const get = <T,>(u: string) => call<T>('GET', u)
const send = <T,>(m: string, u: string, b?: unknown) => call<T>(m, u, b ?? {})

export const api = {
  me: () => get<User | null>('/api/auth/me'),
  login: (username: string, password: string) => send<User>('POST', '/api/auth/login', { username, password }),
  logout: () => send<{ ok: boolean }>('POST', '/api/auth/logout'),
  changePassword: (b: { old_password: string; new_password: string; new_password2: string }) => send<{ ok: boolean }>('PUT', '/api/auth/password', b),
  register: (b: { username: string; email: string; full_name: string; password: string; password2: string }) => send('POST', '/api/auth/register', b),
  meta: () => get<Meta>('/api/meta'),
  classes: () => get<DiseaseClass[]>('/api/classes'),
  results: () => get<{ headline: { value: string; label: string }[]; note: string; figures: { name: string; url: string; title: string; text: string | null }[] }>('/api/results'),
  samples: () => get<{ name: string; has_label: boolean; url: string }[]>('/api/samples'),
  detect: (form: FormData) => call<Run>('POST', '/api/detect', form),
  sessions: (page: number, gardenId?: number, opt: { batchId?: number; size?: number } = {}) => get<{ total: number; page: number; page_size: number; items: SessionRow[] }>(
    `/api/sessions?page=${page}${gardenId ? `&garden_id=${gardenId}` : ''}${opt.batchId ? `&batch_id=${opt.batchId}` : ''}${opt.size ? `&size=${opt.size}` : ''}`),
  session: (id: number) => get<SessionDetail>(`/api/sessions/${id}`),
  deleteSession: (id: number) => call<void>('DELETE', `/api/sessions/${id}`),
  setVerdict: (sid: number, boxId: number, verdict: string | null, classId?: number) => call<void>('PUT', `/api/sessions/${sid}/boxes/${boxId}/feedback`, { verdict, class_id: classId ?? null }),
  addMissed: (sid: number, b: { x1: number; y1: number; x2: number; y2: number; class_id: number }) => send<{ missed: Feedback[] }>('POST', `/api/sessions/${sid}/missed`, b),
  removeMissed: (id: number) => call<void>('DELETE', `/api/feedback/${id}`),
  gardens: () => get<GardenCard[]>('/api/gardens'),
  saveGarden: (b: Partial<Garden> & { name: string }, id?: number) => send<{ id: number }>(id ? 'PUT' : 'POST', id ? `/api/gardens/${id}` : '/api/gardens', b),
  deleteGarden: (id: number) => call<void>('DELETE', `/api/gardens/${id}`),
  timeline: (id: number) => get<Timeline>(`/api/gardens/${id}/timeline`),
  startBatch: (form: FormData) => call<{ job_id: string }>('POST', '/api/batches', form),
  batch: (job: string) => get<BatchStatus>(`/api/batches/jobs/${job}`),
  admin: {
    overview: () => get<AdminOverview>('/api/admin/overview'),
    users: () => get<AdminUser[]>('/api/admin/users'),
    user: (id: number) => get<AdminUserDetail>(`/api/admin/users/${id}`),
    setActive: (id: number, is_active: boolean) => send('PATCH', `/api/admin/users/${id}`, { is_active }),
    resetPassword: (id: number, password: string) => send('POST', `/api/admin/users/${id}/password`, { password }),
    deleteUser: (id: number) => call<{ deleted_images: number }>('DELETE', `/api/admin/users/${id}`),
    classes: () => get<DiseaseClass[]>('/api/admin/classes'),
    saveClass: (id: number, b: { name_vi: string | null; plant: string; description: string | null; treatment: string | null }) => send('PUT', `/api/admin/classes/${id}`, b),
    feedback: () => get<{ total: number; by_verdict: Record<string, number>; by_class: [string, number][]; n_sessions: number; n_complete: number; n_users: number; export_images: number; recent: { when: string; session_id: number; verdict: string; verdict_vi: string; model_class: string | null; correct_class: string | null }[] }>('/api/admin/feedback/summary'),
  },
}

export const pct = (v: number | null | undefined, d = 0) => (v == null ? '—' : `${(v * 100).toFixed(d).replace('.', ',')}%`)
export const num = (v: number | null | undefined, d = 2) => (v == null ? '—' : v.toFixed(d).replace('.', ','))
export const errText = (e: unknown) => (e instanceof Error ? e.message : String(e))
