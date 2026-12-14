import createClient from 'openapi-fetch'

import type { components, paths } from './api-schema'

export type Schemas = components['schemas']
export type AppInfo = Schemas['AppInfo']
export type ModelInfo = Schemas['ModelInfo']
export type MediaInfo = Schemas['MediaInfo']
export type Waveform = Schemas['Waveform']
export type Transcription = Schemas['Transcription']
export type TranscriptionRequest = Schemas['TranscriptionRequest']
export type Segment = Schemas['Segment']
export type Task = TranscriptionRequest['task']
export type Backend = ModelInfo['backend']
export type Capability = ModelInfo['capabilities'][number]
export type ExportFormat = NonNullable<
  NonNullable<paths['/api/transcriptions/{job_id}/export']['get']['parameters']['query']>['format']
>

export const api = createClient<paths>({ baseUrl: '' })

export class ApiError extends Error {}

/** Extract a readable message from a FastAPI error payload. */
export function errorMessage(error: unknown, fallback = 'Request failed'): string {
  if (!error) return fallback
  if (error instanceof Error) return error.message
  if (typeof error === 'object' && 'detail' in error) {
    const detail = (error as { detail: unknown }).detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) return detail.map((d) => d?.msg ?? String(d)).join('; ')
  }
  return fallback
}

/** Unwrap an openapi-fetch result, throwing on error responses. */
export function unwrap<T>(res: { data?: T; error?: unknown }): T {
  if (res.error !== undefined || res.data === undefined) {
    throw new ApiError(errorMessage(res.error))
  }
  return res.data
}

export const urls = {
  audio: (mediaId: string) => `/api/media/${mediaId}/audio`,
  spectrogram: (mediaId: string, kind: 'power' | 'mel') =>
    `/api/media/${mediaId}/spectrogram?kind=${kind}`,
  events: (jobId: string) => `/api/transcriptions/${jobId}/events`,
  export: (jobId: string, format: ExportFormat) =>
    `/api/transcriptions/${jobId}/export?format=${format}`,
  docs: '/api/docs',
  redoc: '/api/redoc',
}

/** Upload a file with progress reporting (fetch has no upload progress events). */
export function uploadMedia(
  file: File,
  onProgress?: (fraction: number) => void,
  signal?: AbortSignal,
): Promise<MediaInfo> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/media')
    xhr.responseType = 'json'
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress?.(e.loaded / e.total)
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response as MediaInfo)
      else reject(new ApiError(errorMessage(xhr.response, `Upload failed (${xhr.status})`)))
    }
    xhr.onerror = () => reject(new ApiError('Network error during upload'))
    xhr.onabort = () => reject(new DOMException('Upload cancelled', 'AbortError'))
    signal?.addEventListener('abort', () => xhr.abort())
    const body = new FormData()
    body.append('file', file)
    xhr.send(body)
  })
}
