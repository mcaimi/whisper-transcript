import { FileAudioIcon, UploadIcon, XIcon } from 'lucide-react'
import { useRef, useState, type DragEvent } from 'react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Progress } from '@/components/ui/progress'
import { useAppInfo } from '@/hooks/use-app-info'
import { uploadMedia, type MediaInfo } from '@/lib/api'
import { cn } from '@/lib/utils'

interface UploadDropzoneProps {
  onUploaded: (media: MediaInfo) => void
}

export function UploadDropzone({ onUploaded }: UploadDropzoneProps) {
  const { data: info } = useAppInfo()
  const inputRef = useRef<HTMLInputElement>(null)
  const abortRef = useRef<AbortController | null>(null)
  const [dragging, setDragging] = useState(false)
  const [upload, setUpload] = useState<{ name: string; progress: number } | null>(null)

  const formats = info?.accepted_formats ?? []
  const maxBytes = (info?.max_upload_mb ?? Infinity) * 1024 * 1024

  async function handleFile(file: File | undefined) {
    if (!file || upload) return
    const ext = file.name.split('.').pop()?.toLowerCase() ?? ''
    if (formats.length && !formats.includes(ext)) {
      toast.error(`Unsupported file type .${ext}`, { description: `Accepted: ${formats.join(', ')}` })
      return
    }
    if (file.size > maxBytes) {
      toast.error(`File is larger than ${info?.max_upload_mb} MB`)
      return
    }

    abortRef.current = new AbortController()
    setUpload({ name: file.name, progress: 0 })
    try {
      const media = await uploadMedia(
        file,
        (progress) => setUpload({ name: file.name, progress }),
        abortRef.current.signal,
      )
      onUploaded(media)
    } catch (e) {
      if ((e as Error).name !== 'AbortError') toast.error((e as Error).message)
    } finally {
      setUpload(null)
      abortRef.current = null
      if (inputRef.current) inputRef.current.value = ''
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault()
    setDragging(false)
    void handleFile(e.dataTransfer.files[0])
  }

  const processing = upload && upload.progress >= 1

  return (
    <Card className="py-0">
      <CardContent className="p-0">
        <div
          role="button"
          tabIndex={0}
          onClick={() => !upload && inputRef.current?.click()}
          onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          className={cn(
            'flex min-h-72 cursor-pointer flex-col items-center justify-center gap-4 rounded-xl border-2 border-dashed p-10 text-center transition-colors outline-none',
            'hover:bg-muted/40 focus-visible:ring-ring/50 focus-visible:ring-[3px]',
            dragging ? 'border-primary bg-muted/60' : 'border-border',
            upload && 'cursor-default',
          )}
        >
          {upload ? (
            <div className="w-full max-w-sm space-y-3" onClick={(e) => e.stopPropagation()}>
              <div className="flex items-center gap-3">
                <FileAudioIcon className="text-muted-foreground size-5 shrink-0" />
                <span className="truncate text-sm font-medium">{upload.name}</span>
                {!processing && (
                  <Button
                    size="icon-sm"
                    variant="ghost"
                    className="ml-auto"
                    aria-label="Cancel upload"
                    onClick={() => abortRef.current?.abort()}
                  >
                    <XIcon />
                  </Button>
                )}
              </div>
              <Progress value={processing ? 100 : upload.progress * 100} />
              <p className="text-muted-foreground text-xs">
                {processing
                  ? 'Decoding and resampling…'
                  : `Uploading… ${Math.round(upload.progress * 100)}%`}
              </p>
            </div>
          ) : (
            <>
              <div className="bg-muted flex size-14 items-center justify-center rounded-full">
                <UploadIcon className="text-muted-foreground size-6" />
              </div>
              <div className="space-y-1">
                <p className="font-medium">Drop an audio or video file here</p>
                <p className="text-muted-foreground text-sm">or click to browse</p>
              </div>
              {formats.length > 0 && (
                <p className="text-muted-foreground text-xs">
                  {formats.map((f) => f.toUpperCase()).join(' · ')}
                  {info && ` — up to ${info.max_upload_mb} MB`}
                </p>
              )}
            </>
          )}
          <input
            ref={inputRef}
            type="file"
            hidden
            accept={formats.map((f) => `.${f}`).join(',')}
            onChange={(e) => void handleFile(e.target.files?.[0])}
          />
        </div>
      </CardContent>
    </Card>
  )
}
