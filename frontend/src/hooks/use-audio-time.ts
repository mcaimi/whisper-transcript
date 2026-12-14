import { useEffect, useState } from 'react'

/** Track the playback position of an audio element. */
export function useAudioTime(audio: HTMLAudioElement | null): number {
  const [time, setTime] = useState(0)

  useEffect(() => {
    if (!audio) return
    let frame = 0
    const tick = () => {
      setTime(audio.currentTime)
      if (!audio.paused) frame = requestAnimationFrame(tick)
    }
    const onChange = () => {
      cancelAnimationFrame(frame)
      tick()
    }
    const events = ['play', 'pause', 'seeked', 'timeupdate', 'loadedmetadata'] as const
    events.forEach((e) => audio.addEventListener(e, onChange))
    return () => {
      cancelAnimationFrame(frame)
      events.forEach((e) => audio.removeEventListener(e, onChange))
    }
  }, [audio])

  return time
}

export function seek(audio: HTMLAudioElement | null, seconds: number, play = true) {
  if (!audio) return
  audio.currentTime = seconds
  if (play) void audio.play()
}
