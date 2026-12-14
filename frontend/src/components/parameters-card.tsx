import { AudioLinesIcon, Loader2Icon } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from '@/components/ui/card'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import type { ModelInfo, Task } from '@/lib/api'

export const AUTO_LANGUAGE = 'auto'
const DEFAULT_BEAM = 'default'
const BEAM_SIZES = [1, 2, 3, 4, 5, 8, 10]

export interface GenerationParams {
  language: string
  task: Task
  // null uses the model's default
  beamSize: number | null
  vadFilter: boolean
}

export const DEFAULT_PARAMS: GenerationParams = {
  language: 'English',
  task: 'transcribe',
  beamSize: null,
  vadFilter: false,
}

interface ParametersCardProps {
  languages: string[]
  model: ModelInfo | undefined
  value: GenerationParams
  onChange: (value: GenerationParams) => void
  onSubmit: () => void
  busy: boolean
}

function beamLabel(size: number) {
  return size === 1 ? '1 (greedy)' : String(size)
}

export function ParametersCard({ languages, model, value, onChange, onSubmit, busy }: ParametersCardProps) {
  const supportsBeam = model?.capabilities.includes('beam_search') ?? false
  const supportsVad = model?.capabilities.includes('vad') ?? false

  return (
    <Card>
      <CardHeader>
        <CardTitle>Generation parameters</CardTitle>
        <CardDescription>How the model should process the audio</CardDescription>
      </CardHeader>
      <CardContent className="space-y-5">
        <div className="space-y-2">
          <Label>Source language</Label>
          <ToggleGroup
            type="single"
            variant="outline"
            size="sm"
            spacing={0}
            className="flex-wrap"
            value={value.language}
            onValueChange={(language) => language && onChange({ ...value, language })}
          >
            <ToggleGroupItem value={AUTO_LANGUAGE}>Auto</ToggleGroupItem>
            {languages.map((lang) => (
              <ToggleGroupItem key={lang} value={lang}>
                {lang}
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          <div className="space-y-2">
            <Label htmlFor="task">Task</Label>
            <Select value={value.task} onValueChange={(task) => onChange({ ...value, task: task as Task })}>
              <SelectTrigger id="task" className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="transcribe">Transcribe</SelectItem>
                <SelectItem value="translate">Translate to English</SelectItem>
              </SelectContent>
            </Select>
          </div>

          {supportsBeam && (
            <div className="space-y-2">
              <Label htmlFor="beam-size">Beam size</Label>
              <Select
                value={value.beamSize === null ? DEFAULT_BEAM : String(value.beamSize)}
                onValueChange={(v) =>
                  onChange({ ...value, beamSize: v === DEFAULT_BEAM ? null : Number(v) })
                }
              >
                <SelectTrigger id="beam-size" className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value={DEFAULT_BEAM}>
                    Model default{model && ` (${beamLabel(model.default_beam_size)})`}
                  </SelectItem>
                  {BEAM_SIZES.map((size) => (
                    <SelectItem key={size} value={String(size)}>
                      {beamLabel(size)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          )}
        </div>

        {supportsVad && (
          <div className="flex items-start justify-between gap-4 rounded-lg border p-3">
            <div className="space-y-1">
              <Label htmlFor="vad">Skip silence (VAD)</Label>
              <p className="text-muted-foreground text-xs">
                Detect speech with Silero VAD and only decode those regions. Faster on sparse audio
                and reduces hallucinated text during silence.
              </p>
            </div>
            <Switch
              id="vad"
              checked={value.vadFilter}
              onCheckedChange={(vadFilter) => onChange({ ...value, vadFilter })}
            />
          </div>
        )}
      </CardContent>
      <CardFooter className="mt-auto">
        <Button className="w-full sm:w-auto" onClick={onSubmit} disabled={busy || !model}>
          {busy ? <Loader2Icon className="animate-spin" /> : <AudioLinesIcon />}
          {value.task === 'translate' ? 'Translate audio' : 'Transcribe audio'}
        </Button>
      </CardFooter>
    </Card>
  )
}
