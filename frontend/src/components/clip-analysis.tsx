import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'

import { WaveformCanvas } from '@/components/waveform-canvas'
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from '@/components/ui/accordion'
import { Card } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { api, unwrap, urls, type MediaInfo } from '@/lib/api'
import { formatClock, formatHz } from '@/lib/format'

interface ClipAnalysisProps {
  media: MediaInfo
  currentTime: number
  onSeek: (seconds: number) => void
}

function TimeAxis({ duration }: { duration: number }) {
  const ticks = [0, 0.25, 0.5, 0.75, 1]
  return (
    <div className="text-muted-foreground flex justify-between pt-1 font-mono text-[10px] tabular-nums">
      {ticks.map((t) => (
        <span key={t}>{formatClock(t * duration)}</span>
      ))}
    </div>
  )
}

function Spectrogram({ media, kind }: { media: MediaInfo; kind: 'power' | 'mel' }) {
  const [loaded, setLoaded] = useState(false)
  const nyquist = media.inference_sample_rate / 2
  const labels = kind === 'power' ? [formatHz(nyquist), formatHz(nyquist / 2), '0 Hz'] : ['high', 'mel', 'low']
  return (
    <div>
      <div className="flex gap-2">
        <div className="text-muted-foreground flex w-12 shrink-0 flex-col justify-between text-right font-mono text-[10px]">
          {labels.map((l) => (
            <span key={l}>{l}</span>
          ))}
        </div>
        <div className="relative h-48 flex-1 overflow-hidden rounded-md">
          {!loaded && <Skeleton className="absolute inset-0" />}
          <img
            src={urls.spectrogram(media.id, kind)}
            alt={`${kind === 'mel' ? 'Mel' : 'Power'} spectrogram`}
            onLoad={() => setLoaded(true)}
            className="size-full object-fill [image-rendering:pixelated]"
          />
        </div>
      </div>
      <div className="pl-14">
        <TimeAxis duration={media.duration} />
      </div>
    </div>
  )
}

export function ClipAnalysis({ media, currentTime, onSeek }: ClipAnalysisProps) {
  const [open, setOpen] = useState('')
  const waveform = useQuery({
    queryKey: ['waveform', media.id],
    queryFn: async () =>
      unwrap(
        await api.GET('/api/media/{media_id}/waveform', {
          params: { path: { media_id: media.id }, query: { points: 1200 } },
        }),
      ),
    enabled: open === 'analysis',
    staleTime: Infinity,
  })

  return (
    <Card className="py-0">
      <Accordion type="single" collapsible value={open} onValueChange={setOpen}>
        <AccordionItem value="analysis" className="border-none">
          <AccordionTrigger className="px-6 py-4 hover:no-underline">
            <span className="font-heading font-medium">Clip analysis</span>
          </AccordionTrigger>
          <AccordionContent className="h-auto px-6 pb-6">
            <Tabs defaultValue="waveform">
              <TabsList>
                <TabsTrigger value="waveform">Waveform</TabsTrigger>
                <TabsTrigger value="power">Spectrogram</TabsTrigger>
                <TabsTrigger value="mel">Mel spectrogram</TabsTrigger>
              </TabsList>
              <TabsContent value="waveform" className="pt-4">
                {waveform.data ? (
                  <>
                    <WaveformCanvas
                      data={waveform.data}
                      currentTime={currentTime}
                      onSeek={onSeek}
                      className="h-40 w-full cursor-pointer"
                    />
                    <TimeAxis duration={waveform.data.duration} />
                  </>
                ) : (
                  <Skeleton className="h-40 w-full" />
                )}
              </TabsContent>
              <TabsContent value="power" className="pt-4">
                <Spectrogram media={media} kind="power" />
              </TabsContent>
              <TabsContent value="mel" className="pt-4">
                <Spectrogram media={media} kind="mel" />
              </TabsContent>
            </Tabs>
          </AccordionContent>
        </AccordionItem>
      </Accordion>
    </Card>
  )
}
