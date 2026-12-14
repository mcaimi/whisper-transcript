import {
  CheckIcon,
  CopyIcon,
  DownloadIcon,
  Loader2Icon,
  OctagonXIcon,
  SquareIcon,
} from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { Progress } from '@/components/ui/progress'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { urls, type ExportFormat, type Segment, type Transcription } from '@/lib/api'
import { formatClock, formatDuration, languageName } from '@/lib/format'
import { cn } from '@/lib/utils'

const EXPORTS: { format: ExportFormat; label: string; hint: string }[] = [
  { format: 'txt', label: 'Plain text', hint: '.txt' },
  { format: 'md', label: 'Timestamped Markdown', hint: '.md' },
  { format: 'srt', label: 'SubRip subtitles', hint: '.srt' },
  { format: 'vtt', label: 'WebVTT subtitles', hint: '.vtt' },
  { format: 'json', label: 'JSON', hint: '.json' },
]

interface TranscriptionPanelProps {
  job: Transcription
  currentTime: number
  onSeek: (seconds: number) => void
  onCancel: () => void
  cancelling: boolean
}

function statusText(job: Transcription): string {
  switch (job.status) {
    case 'queued':
      return 'Waiting for the model to become available…'
    case 'loading_model':
      return 'Loading model (the first run downloads the checkpoint)…'
    case 'running':
      return job.duration
        ? `Processed ${formatClock(job.processed_seconds)} of ${formatClock(job.duration)}…`
        : 'Processing audio…'
    default:
      return ''
  }
}

function ProgressCard({ job, onCancel, cancelling }: Omit<TranscriptionPanelProps, 'currentTime' | 'onSeek'>) {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Loader2Icon className="size-4 animate-spin" />
          {job.task === 'translate' ? 'Translating' : 'Transcribing'}
        </CardTitle>
        <CardDescription>{statusText(job)}</CardDescription>
        <CardAction>
          <Button variant="outline" size="sm" onClick={onCancel} disabled={cancelling}>
            <SquareIcon /> Cancel
          </Button>
        </CardAction>
      </CardHeader>
      <CardContent>
        <Progress value={job.progress * 100} className="h-2" />
      </CardContent>
    </Card>
  )
}

function Timeline({
  segments,
  currentTime,
  onSeek,
}: {
  segments: Segment[]
  currentTime: number
  onSeek: (s: number) => void
}) {
  const activeIndex = segments.findIndex((s) => currentTime >= s.start && currentTime < s.end)
  const activeRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    activeRef.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [activeIndex])

  return (
    <ScrollArea className="h-96 pr-3">
      <ol className="space-y-1">
        {segments.map((seg, i) => (
          <li key={`${seg.start}-${i}`}>
            <button
              ref={i === activeIndex ? activeRef : undefined}
              onClick={() => onSeek(seg.start)}
              className={cn(
                'hover:bg-muted flex w-full gap-4 rounded-md px-3 py-2 text-left text-sm transition-colors',
                i === activeIndex && 'bg-muted',
              )}
            >
              <span className="text-muted-foreground w-24 shrink-0 font-mono text-xs leading-5 tabular-nums">
                {formatClock(seg.start)} – {formatClock(seg.end)}
              </span>
              <span className="leading-5">{seg.text.trim()}</span>
            </button>
          </li>
        ))}
      </ol>
    </ScrollArea>
  )
}

function describe(job: Transcription, elapsed: number | null): string {
  const result = job.result!
  const parts: string[] = [job.model]
  if (job.language) {
    parts.push(job.language)
  } else if (result.detected_language) {
    const p = result.language_probability
    const name = languageName(result.detected_language)
    parts.push(`detected ${name}${p != null ? ` (${Math.round(p * 100)}%)` : ''}`)
  } else {
    parts.push('auto-detected language')
  }
  if (job.beam_size) parts.push(`beam ${job.beam_size}`)
  if (job.vad_filter) parts.push('VAD')
  if (elapsed !== null) parts.push(`processed in ${formatDuration(elapsed)}`)
  return parts.join(' · ')
}

function ResultCard({ job, currentTime, onSeek }: Pick<TranscriptionPanelProps, 'job' | 'currentTime' | 'onSeek'>) {
  const result = job.result!
  const [copied, setCopied] = useState(false)
  const elapsed = job.started_at && job.finished_at ? job.finished_at - job.started_at : null
  const segments = useMemo(() => result.segments.filter((s) => s.text.trim()), [result])

  async function copy() {
    try {
      await navigator.clipboard.writeText(result.text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      toast.error('Clipboard access denied')
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          {job.task === 'translate' ? 'Translation' : 'Transcription'}
          <Badge variant="secondary" className="text-emerald-600 dark:text-emerald-400">
            <CheckIcon /> Done
          </Badge>
        </CardTitle>
        <CardDescription>{describe(job, elapsed)}</CardDescription>
        <CardAction className="flex gap-2">
          <Button variant="outline" size="sm" onClick={copy}>
            {copied ? <CheckIcon /> : <CopyIcon />} Copy
          </Button>
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button size="sm">
                <DownloadIcon /> Download
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-56">
              <DropdownMenuLabel>Export as</DropdownMenuLabel>
              <DropdownMenuSeparator />
              {EXPORTS.map((e) => (
                <DropdownMenuItem key={e.format} asChild>
                  <a href={urls.export(job.id, e.format)} download>
                    {e.label}
                    <span className="text-muted-foreground ml-auto font-mono text-xs">{e.hint}</span>
                  </a>
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        </CardAction>
      </CardHeader>
      <CardContent>
        <Tabs defaultValue="text">
          <TabsList>
            <TabsTrigger value="text">Text</TabsTrigger>
            <TabsTrigger value="timeline">Timeline ({segments.length})</TabsTrigger>
          </TabsList>
          <TabsContent value="text" className="pt-3">
            <ScrollArea className="h-96 pr-3">
              <p className="text-sm leading-7 whitespace-pre-wrap">
                {result.text || <span className="text-muted-foreground italic">No speech detected.</span>}
              </p>
            </ScrollArea>
          </TabsContent>
          <TabsContent value="timeline" className="pt-3">
            <Timeline segments={segments} currentTime={currentTime} onSeek={onSeek} />
          </TabsContent>
        </Tabs>
      </CardContent>
    </Card>
  )
}

export function TranscriptionPanel(props: TranscriptionPanelProps) {
  const { job } = props
  if (job.status === 'completed' && job.result) return <ResultCard {...props} />
  if (job.status === 'failed')
    return (
      <Alert variant="destructive">
        <OctagonXIcon />
        <AlertTitle>Transcription failed</AlertTitle>
        <AlertDescription>{job.error ?? 'Unknown error'}</AlertDescription>
      </Alert>
    )
  if (job.status === 'cancelled')
    return (
      <Alert>
        <SquareIcon />
        <AlertTitle>Transcription cancelled</AlertTitle>
      </Alert>
    )
  return <ProgressCard {...props} />
}
