import numpy as np
import pytest

from whisper_transcript.core.export import export
from whisper_transcript.core.transcribe import (
    Segment,
    TranscriptionCancelled,
    TranscriptionResult,
    segments_from_prediction,
    select_segments,
    transcribe,
)

SR = 16_000


def test_segments_from_prediction_normalises_timestamps():
    prediction = {
        "chunks": [
            {"timestamp": (0.0, 4.0), "text": " a"},
            {"timestamp": (4.0, None), "text": " b"},
            {"timestamp": (29.0, 31.5), "text": " c"},
        ]
    }
    segs = segments_from_prediction(prediction, window_length=30.0)
    assert [(s.start, s.end) for s in segs] == [(0.0, 4.0), (4.0, 30.0), (29.0, 30.0)]


def test_segments_from_prediction_without_chunks():
    segs = segments_from_prediction({"text": " hello"}, window_length=12.0)
    assert segs == [Segment(0.0, 12.0, " hello")]
    assert segments_from_prediction({"text": "  "}, window_length=12.0) == []


def test_select_segments_drops_truncated_tail():
    segs = [Segment(0, 12, "a"), Segment(12, 27, "b"), Segment(27, 30, "cut")]
    keep, advance = select_segments(segs, 30.0, is_last=False)
    assert [s.text for s in keep] == ["a", "b"]
    assert advance == 27


def test_select_segments_keeps_everything_on_last_window():
    segs = [Segment(0, 12, "a"), Segment(12, 20, "b")]
    assert select_segments(segs, 20.0, is_last=True) == (segs, 20.0)


def test_select_segments_requires_minimum_advance():
    segs = [Segment(0, 2, "a"), Segment(2, 30, "b")]
    assert select_segments(segs, 30.0, is_last=False) == (segs, 30.0)


def test_transcribe_short_clip_with_open_end(fake_pipeline):
    result = transcribe(fake_pipeline, np.zeros(SR * 15, dtype=np.float32), language="en")
    assert [(s.start, s.end) for s in result.segments] == [(0.0, 10.0), (10.0, 15.0)]
    assert result.text == "w0 w10"
    assert result.detected_language is None
    assert fake_pipeline.calls[0] == {"task": "transcribe", "language": "en"}


def test_transcribe_beam_search_and_language_detection(fake_pipeline):
    result = transcribe(fake_pipeline, np.zeros(SR * 5, dtype=np.float32), beam_size=4)
    assert fake_pipeline.calls[0] == {"task": "transcribe", "num_beams": 4}
    assert result.detected_language == "it"


def test_transcribe_long_clip_resumes_at_truncated_segment(fake_pipeline):
    progress = []
    result = transcribe(
        fake_pipeline, np.zeros(SR * 65, dtype=np.float32), on_progress=lambda d, t: progress.append((d, t))
    )
    # windows start at 0, 20 and 40 s: each drops its open-ended last segment
    assert progress == [(0.0, 65.0), (20.0, 65.0), (40.0, 65.0), (65.0, 65.0)]
    assert [(s.start, s.end) for s in result.segments] == [
        (0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 65)
    ]
    assert result.duration == pytest.approx(65.0)
    assert "language" not in fake_pipeline.calls[0]


def test_transcribe_cancel(fake_pipeline):
    with pytest.raises(TranscriptionCancelled):
        transcribe(fake_pipeline, np.zeros(SR * 65, dtype=np.float32), should_cancel=lambda: True)


@pytest.fixture
def result():
    return TranscriptionResult(
        text="Hello there. General Kenobi.",
        segments=[Segment(0.0, 1.5, " Hello there."), Segment(3661.25, 3663.0, " General Kenobi.")],
        duration=3663.0,
    )


def test_export_formats(result):
    assert export(result, "txt") == "Hello there. General Kenobi.\n"
    assert export(result, "md").splitlines()[2] == "**[01:01:01 - 01:01:03]** General Kenobi."
    srt = export(result, "srt")
    assert "2\n01:01:01,250 --> 01:01:03,000\nGeneral Kenobi.\n" in srt
    vtt = export(result, "vtt")
    assert vtt.startswith("WEBVTT\n")
    assert "00:00:00.000 --> 00:00:01.500\nHello there." in vtt
    assert '"duration": 3663.0' in export(result, "json")
