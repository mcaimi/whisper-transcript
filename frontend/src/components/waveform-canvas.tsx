import { useEffect, useRef, type MouseEvent } from 'react'

import type { Waveform } from '@/lib/api'

interface WaveformCanvasProps {
  data: Waveform
  currentTime: number
  onSeek: (seconds: number) => void
  className?: string
}

/** Min/max envelope with a playhead; click to seek. */
export function WaveformCanvas({ data, currentTime, onSeek, className }: WaveformCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    const draw = () => {
      const { width, height } = canvas.getBoundingClientRect()
      const dpr = window.devicePixelRatio || 1
      canvas.width = Math.round(width * dpr)
      canvas.height = Math.round(height * dpr)
      const ctx = canvas.getContext('2d')
      if (!ctx || !data.min.length) return
      ctx.scale(dpr, dpr)

      const styles = getComputedStyle(canvas)
      const played = styles.getPropertyValue('--primary') || '#000'
      const rest = styles.getPropertyValue('--muted-foreground') || '#888'
      const mid = height / 2
      const n = data.min.length
      const barWidth = width / n
      const playX = data.duration ? (currentTime / data.duration) * width : 0

      for (let i = 0; i < n; i++) {
        const x = i * barWidth
        const top = mid - data.max[i] * mid
        const bottom = mid - data.min[i] * mid
        ctx.fillStyle = x < playX ? played : rest
        ctx.globalAlpha = x < playX ? 1 : 0.45
        ctx.fillRect(x, top, Math.max(1, barWidth - 0.5), Math.max(1, bottom - top))
      }
      ctx.globalAlpha = 1
      if (currentTime > 0) {
        ctx.fillStyle = played
        ctx.fillRect(playX - 0.5, 0, 1, height)
      }
    }

    draw()
    const observer = new ResizeObserver(draw)
    observer.observe(canvas)
    return () => observer.disconnect()
  }, [data, currentTime])

  function handleClick(e: MouseEvent<HTMLCanvasElement>) {
    const rect = e.currentTarget.getBoundingClientRect()
    onSeek(((e.clientX - rect.left) / rect.width) * data.duration)
  }

  return (
    <canvas
      ref={canvasRef}
      onClick={handleClick}
      className={className}
      role="img"
      aria-label="Audio waveform; click to seek"
    />
  )
}
