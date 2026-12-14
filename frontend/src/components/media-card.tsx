import { FileAudioIcon, XIcon } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { urls, type MediaInfo } from '@/lib/api'
import { formatBitrate, formatDuration, formatHz } from '@/lib/format'

interface MediaCardProps {
  media: MediaInfo
  onRemove: () => void
  audioRef: (el: HTMLAudioElement | null) => void
}

export function MediaCard({ media, onRemove, audioRef }: MediaCardProps) {
  const rows: [string, string][] = [
    ['Duration', formatDuration(media.duration)],
    ['Channels', media.channels === 1 ? 'Mono' : media.channels === 2 ? 'Stereo' : String(media.channels)],
    ['Sample rate', formatHz(media.sample_rate)],
    ['Codec', media.codec ?? '—'],
    ['Bitrate', formatBitrate(media.bit_rate)],
  ]

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex min-w-0 items-center gap-2">
          <FileAudioIcon className="text-muted-foreground size-4 shrink-0" />
          <span className="truncate">{media.filename}</span>
        </CardTitle>
        <CardDescription>File properties</CardDescription>
        <CardAction>
          <Button variant="ghost" size="icon-sm" aria-label="Remove file" onClick={onRemove}>
            <XIcon />
          </Button>
        </CardAction>
      </CardHeader>
      <CardContent className="space-y-5">
        <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm sm:grid-cols-3">
          {rows.map(([label, value]) => (
            <div key={label}>
              <dt className="text-muted-foreground text-xs">{label}</dt>
              <dd className="font-medium tabular-nums">{value}</dd>
            </div>
          ))}
        </dl>
        <div className="space-y-2">
          <p className="text-muted-foreground text-xs">
            Preview ({formatHz(media.inference_sample_rate)} mono, as fed to the model)
          </p>
          <audio ref={audioRef} controls preload="metadata" src={urls.audio(media.id)} className="w-full" />
        </div>
      </CardContent>
    </Card>
  )
}
