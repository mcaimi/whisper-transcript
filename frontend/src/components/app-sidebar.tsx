import { useMutation, useQueryClient } from '@tanstack/react-query'
import { BookOpenIcon, CpuIcon, DownloadIcon, FileJson2Icon, Loader2Icon } from 'lucide-react'
import { Fragment } from 'react'
import { toast } from 'sonner'

import logo from '@/assets/redhat.png'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarSeparator,
} from '@/components/ui/sidebar'
import { Switch } from '@/components/ui/switch'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { useAppInfo, useModels } from '@/hooks/use-app-info'
import { api, unwrap, urls, type Backend, type ModelInfo } from '@/lib/api'
import { cn } from '@/lib/utils'

const STATUS_LABEL: Record<ModelInfo['status'], string> = {
  available: 'Not downloaded',
  downloading: 'Downloading…',
  downloaded: 'Downloaded',
  loading: 'Loading…',
  loaded: 'Loaded in memory',
  error: 'Error',
}

const STATUS_DOT: Record<ModelInfo['status'], string> = {
  available: 'bg-muted-foreground/40',
  downloading: 'bg-amber-500 animate-pulse',
  downloaded: 'bg-sky-500',
  loading: 'bg-amber-500 animate-pulse',
  loaded: 'bg-emerald-500',
  error: 'bg-destructive',
}

export const BACKEND_LABEL: Record<Backend, string> = {
  transformers: 'Transformers',
  'faster-whisper': 'faster-whisper',
}

const BACKEND_HINT: Record<Backend, string> = {
  transformers: 'PyTorch',
  'faster-whisper': 'CTranslate2',
}

function StatusDot({ status }: { status: ModelInfo['status'] }) {
  return <span className={cn('inline-block size-2 shrink-0 rounded-full', STATUS_DOT[status])} />
}

export interface ModelSettings {
  model: string | null
  lowVram: boolean
}

interface AppSidebarProps {
  settings: ModelSettings
  onChange: (settings: ModelSettings) => void
}

export function AppSidebar({ settings, onChange }: AppSidebarProps) {
  const queryClient = useQueryClient()
  const { data: info } = useAppInfo()
  const { data: models } = useModels(settings.lowVram)
  const groups = (info?.backends ?? [])
    .map((backend) => ({ backend, items: models?.filter((m) => m.backend === backend) ?? [] }))
    .filter((g) => g.items.length > 0)

  const modelId = settings.model ?? info?.default_model ?? ''
  const current = models?.find((m) => m.id === modelId)
  const busy = current?.status === 'downloading' || current?.status === 'loading'

  const preload = useMutation({
    mutationFn: async (id: string) =>
      unwrap(
        await api.POST('/api/models/{model_id}/load', {
          params: { path: { model_id: id }, query: { low_vram: settings.lowVram } },
        }),
      ),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['models'] })
      // the request returns before work starts; poll until the state changes
      setTimeout(() => queryClient.invalidateQueries({ queryKey: ['models'] }), 500)
    },
    onError: (e) => toast.error(e.message),
  })

  return (
    <Sidebar>
      <SidebarHeader className="px-4 py-4">
        <div className="flex items-center gap-3">
          <img src={logo} alt="" className="h-7 w-auto" />
          <div className="leading-tight">
            <div className="font-heading text-sm font-semibold">Whisper Transcript</div>
            <div className="text-muted-foreground text-xs">Speech to text</div>
          </div>
        </div>
      </SidebarHeader>
      <SidebarSeparator className="mx-0" />

      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupLabel>Model</SidebarGroupLabel>
          <SidebarGroupContent className="space-y-3 px-2">
            <Select
              value={modelId}
              onValueChange={(model) => onChange({ ...settings, model })}
              disabled={!models}
            >
              <SelectTrigger className="w-full" aria-label="Whisper model">
                <SelectValue placeholder="Select a model" />
              </SelectTrigger>
              <SelectContent position="popper" className="max-h-96">
                {groups.map((group, i) => (
                  <Fragment key={group.backend}>
                    {i > 0 && <SelectSeparator />}
                    <SelectGroup>
                      {groups.length > 1 && (
                        <SelectLabel>
                          {BACKEND_LABEL[group.backend]}
                          <span className="text-muted-foreground/70 ml-1">
                            · {BACKEND_HINT[group.backend]}
                          </span>
                        </SelectLabel>
                      )}
                      {group.items.map((m) => (
                        <SelectItem key={m.id} value={m.id}>
                          <StatusDot status={m.status} />
                          {m.name}
                        </SelectItem>
                      ))}
                    </SelectGroup>
                  </Fragment>
                ))}
              </SelectContent>
            </Select>

            {current && (
              <div className="space-y-2 text-xs">
                <div className="text-muted-foreground flex items-center gap-2">
                  <StatusDot status={current.status} />
                  <span>{STATUS_LABEL[current.status]}</span>
                </div>
                <code className="text-muted-foreground block truncate">{current.repo_id}</code>
                {current.error && <p className="text-destructive">{current.error}</p>}
                {current.status !== 'loaded' && (
                  <Button
                    size="sm"
                    variant="outline"
                    className="w-full"
                    disabled={busy || preload.isPending}
                    onClick={() => preload.mutate(current.id)}
                  >
                    {busy ? <Loader2Icon className="animate-spin" /> : <DownloadIcon />}
                    {busy ? STATUS_LABEL[current.status] : 'Preload model'}
                  </Button>
                )}
              </div>
            )}
          </SidebarGroupContent>
        </SidebarGroup>

        <SidebarGroup>
          <SidebarGroupLabel>Options</SidebarGroupLabel>
          <SidebarGroupContent className="space-y-3 px-2">
            <div className="flex items-center justify-between gap-2">
              <Tooltip>
                <TooltipTrigger asChild>
                  <Label htmlFor="low-vram" className="text-sm font-normal">
                    Low VRAM mode
                  </Label>
                </TooltipTrigger>
                <TooltipContent side="right">
                  Transformers: reduced peak memory while loading. faster-whisper on
                  CUDA: int8 weights instead of float16.
                </TooltipContent>
              </Tooltip>
              <Switch
                id="low-vram"
                checked={settings.lowVram}
                onCheckedChange={(lowVram) => onChange({ ...settings, lowVram })}
              />
            </div>
            {current && (
              <div className="flex items-center justify-between gap-2 text-sm">
                <Tooltip>
                  <TooltipTrigger asChild>
                    <span className="flex items-center gap-2">
                      <CpuIcon className="text-muted-foreground size-4" /> Runtime
                    </span>
                  </TooltipTrigger>
                  <TooltipContent side="right">
                    {BACKEND_LABEL[current.backend]} ({BACKEND_HINT[current.backend]}) on{' '}
                    {current.device}, {current.precision}
                  </TooltipContent>
                </Tooltip>
                <Badge variant="secondary" className="font-mono">
                  {current.device} · {current.precision}
                </Badge>
              </div>
            )}
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton asChild>
              <a href={urls.docs} target="_blank" rel="noreferrer">
                <FileJson2Icon /> API (Swagger)
              </a>
            </SidebarMenuButton>
          </SidebarMenuItem>
          <SidebarMenuItem>
            <SidebarMenuButton asChild>
              <a href={urls.redoc} target="_blank" rel="noreferrer">
                <BookOpenIcon /> API reference
              </a>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
        {info && <p className="text-muted-foreground px-2 text-xs">v{info.version}</p>}
      </SidebarFooter>
    </Sidebar>
  )
}
