import { useQuery, useQueryClient } from '@tanstack/react-query'
import { api, type User } from './api'

export function useMe() {
  const q = useQuery({ queryKey: ['me'], queryFn: api.me, staleTime: Infinity })
  return { user: (q.data ?? null) as User | null, loading: q.isLoading }
}
export const useMeta = () => useQuery({ queryKey: ['meta'], queryFn: api.meta, staleTime: Infinity })
export const useClasses = () => useQuery({ queryKey: ['classes'], queryFn: api.classes })

/** Làm mới mọi dữ liệu theo người dùng sau khi đăng nhập / đăng xuất. */
export function useResetSession() {
  const qc = useQueryClient()
  return async () => { await qc.invalidateQueries(); }
}

/** Tên tiếng Việt của lớp: lấy từ /api/classes, rơi về tên tiếng Anh trong meta khi chưa tải xong. */
export function useClassName() {
  const classes = useClasses().data
  const meta = useMeta().data
  return (id: number) => classes?.[id]?.name_vi ?? meta?.class_names[id] ?? `#${id}`
}
