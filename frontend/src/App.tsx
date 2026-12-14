import { useState } from 'react'
import { toast } from 'sonner'

import { AppSidebar, type ModelSettings } from '@/components/app-sidebar'
import { ClipAnalysis } from '@/components/clip-analysis'
import { MediaCard } from '@/components/media-card'
import {
  AUTO_LANGUAGE,
  DEFAULT_PARAMS,
  ParametersCard,
  type GenerationParams,
} from '@/components/parameters-card'
import { ThemeToggle } from '@/components/theme-toggle'
import { TranscriptionPanel } from '@/components/transcription-panel'
import { UploadDropzone } from '@/components/upload-dropzone'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Separator } from '@/components/ui/separator'
import { SidebarInset, SidebarProvider, SidebarTrigger } from '@/components/ui/sidebar'
import { Skeleton } from '@/components/ui/skeleton'
import { useAppInfo, useModels } from '@/hooks/use-app-info'
import { seek, useAudioTime } from '@/hooks/use-audio-time'
import { useLocalStorage } from '@/hooks/use-local-storage'
import { isFinished, useTranscription } from '@/hooks/use-transcription'
import { api, type MediaInfo } from '@/lib/api'

export default function App() {
  const info = useAppInfo()
  const [settings, setSettings] = useLocalStorage<ModelSettings>('whisper.settings', {
    model: null,
    lowVram: true,
  })
  const [storedParams, setParams] = useLocalStorage<Partial<GenerationParams>>(
    'whisper.params',
    DEFAULT_PARAMS,
  )
  const params: GenerationParams = { ...DEFAULT_PARAMS, ...storedParams }
  const [media, setMedia] = useState<MediaInfo | null>(null)
  const [audio, setAudio] = useState<HTMLAudioElement | null>(null)
  const currentTime = useAudioTime(audio)
  const { job, start, cancel, reset } = useTranscription()

  const running = start.isPending || (!!job && !isFinished(job))
  const onSeek = (seconds: number) => seek(audio, seconds)

  // a stored model id may no longer exist after a config change
  const modelId =
    settings.model && info.data?.models.some((m) => m.id === settings.model) ? settings.model : null
  const models = useModels(settings.lowVram)
  const model = models.data?.find((m) => m.id === (modelId ?? info.data?.default_model))

  function removeMedia() {
    if (media) void api.DELETE('/api/media/{media_id}', { params: { path: { media_id: media.id } } })
    if (job && !isFinished(job)) cancel.mutate(job.id)
    reset()
    setMedia(null)
  }

  function submit() {
    if (!media) return
    start.mutate(
      {
        media_id: media.id,
        model: modelId,
        language: params.language === AUTO_LANGUAGE ? null : params.language,
        task: params.task,
        low_vram: settings.lowVram,
        beam_size: model?.capabilities.includes('beam_search') ? params.beamSize : null,
        vad_filter: !!model?.capabilities.includes('vad') && params.vadFilter,
      },
      { onError: (e) => toast.error(e.message) },
    )
  }

  return (
    <SidebarProvider>
      <AppSidebar settings={{ ...settings, model: modelId }} onChange={setSettings} />
      <SidebarInset>
        <header className="bg-background/80 sticky top-0 z-10 flex h-14 items-center gap-2 border-b px-4 backdrop-blur">
          <SidebarTrigger className="-ml-1" />
          <Separator orientation="vertical" className="mr-2 data-[orientation=vertical]:h-4" />
          <h1 className="font-heading text-sm font-medium">Audio to text</h1>
          <div className="ml-auto">
            <ThemeToggle />
          </div>
        </header>

        <main className="mx-auto w-full max-w-6xl space-y-6 p-4 md:p-6">
          {info.isError ? (
            <Alert variant="destructive">
              <AlertTitle>Cannot reach the server</AlertTitle>
              <AlertDescription>{info.error.message}</AlertDescription>
            </Alert>
          ) : info.isPending ? (
            <Skeleton className="h-72 w-full rounded-xl" />
          ) : !media ? (
            <UploadDropzone
              onUploaded={(m) => {
                reset()
                setMedia(m)
              }}
            />
          ) : (
            <>
              <div className="grid gap-6 lg:grid-cols-2">
                <MediaCard media={media} onRemove={removeMedia} audioRef={setAudio} />
                <ParametersCard
                  languages={info.data.languages}
                  model={model}
                  value={params}
                  onChange={setParams}
                  onSubmit={submit}
                  busy={running}
                />
              </div>
              <ClipAnalysis media={media} currentTime={currentTime} onSeek={onSeek} />
              {job && (
                <TranscriptionPanel
                  job={job}
                  currentTime={currentTime}
                  onSeek={onSeek}
                  onCancel={() => cancel.mutate(job.id)}
                  cancelling={cancel.isPending || !!cancel.data}
                />
              )}
            </>
          )}
        </main>
      </SidebarInset>
    </SidebarProvider>
  )
}
