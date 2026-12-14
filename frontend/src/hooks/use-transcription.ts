import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useRef, useState } from 'react'

import { api, unwrap, urls, type Transcription, type TranscriptionRequest } from '@/lib/api'

const FINAL = new Set<Transcription['status']>(['completed', 'failed', 'cancelled'])

export function isFinished(job: Transcription | null | undefined): boolean {
  return !!job && FINAL.has(job.status)
}

/** Start a transcription and follow its progress over Server-Sent Events. */
export function useTranscription() {
  const queryClient = useQueryClient()
  const [job, setJob] = useState<Transcription | null>(null)
  const sourceRef = useRef<EventSource | null>(null)
  const retryRef = useRef<number | undefined>(undefined)

  const close = useCallback(() => {
    window.clearTimeout(retryRef.current)
    sourceRef.current?.close()
    sourceRef.current = null
  }, [])

  const followRef = useRef<(job: Transcription) => void>(() => {})
  const follow = useCallback(
    (initial: Transcription) => {
      close()
      setJob(initial)
      const source = new EventSource(urls.events(initial.id))
      sourceRef.current = source
      source.addEventListener('update', (e) => {
        const next = JSON.parse((e as MessageEvent).data) as Transcription
        setJob(next)
        if (next.status === 'loading_model' || FINAL.has(next.status)) {
          queryClient.invalidateQueries({ queryKey: ['models'] })
        }
        if (FINAL.has(next.status)) close()
      })
      source.onerror = async () => {
        // the stream also ends after the final event: settle the state with a
        // plain fetch, and resubscribe if the job is still in progress
        close()
        const res = await api.GET('/api/transcriptions/{job_id}', {
          params: { path: { job_id: initial.id } },
        })
        if (!res.data) return
        setJob(res.data)
        if (!FINAL.has(res.data.status)) {
          const pending = res.data
          retryRef.current = window.setTimeout(() => followRef.current(pending), 1000)
        }
      }
    },
    [close, queryClient],
  )
  useEffect(() => {
    followRef.current = follow
  }, [follow])

  useEffect(() => close, [close])

  const start = useMutation({
    mutationFn: async (body: TranscriptionRequest) =>
      unwrap(await api.POST('/api/transcriptions', { body })),
    onSuccess: follow,
  })

  const cancel = useMutation({
    mutationFn: async (jobId: string) =>
      unwrap(await api.DELETE('/api/transcriptions/{job_id}', { params: { path: { job_id: jobId } } })),
  })

  const reset = useCallback(() => {
    close()
    setJob(null)
  }, [close])

  return { job, start, cancel, reset }
}
