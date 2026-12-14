import { useQuery } from '@tanstack/react-query'

import { api, unwrap } from '@/lib/api'

export function useAppInfo() {
  return useQuery({
    queryKey: ['info'],
    queryFn: async () => unwrap(await api.GET('/api/info')),
    staleTime: Infinity,
  })
}

const BUSY = new Set(['downloading', 'loading'])

export function useModels(lowVram: boolean) {
  return useQuery({
    queryKey: ['models', lowVram],
    queryFn: async () =>
      unwrap(await api.GET('/api/models', { params: { query: { low_vram: lowVram } } })),
    refetchInterval: (query) =>
      query.state.data?.some((m) => BUSY.has(m.status)) ? 1000 : false,
  })
}
