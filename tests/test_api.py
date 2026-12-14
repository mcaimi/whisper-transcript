import time

from tests.conftest import make_wav


def upload(client, seconds=5.0, name="clip.wav", **wav_args):
    r = client.post("/api/media", files={"file": (name, make_wav(seconds, **wav_args), "audio/wav")})
    assert r.status_code == 201, r.text
    return r.json()


def wait_for(client, job_id, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/transcriptions/{job_id}").json()
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_health_and_info(client):
    assert client.get("/api/health").json()["status"] == "ok"
    info = client.get("/api/info").json()
    assert info["default_model"] == "whisper-tiny"
    assert set(info["backends"]) == {"transformers", "faster-whisper"}
    tiny, faster = info["models"]
    assert tiny["status"] == "available"
    assert tiny["backend"] == "transformers"
    assert tiny["default_beam_size"] == 1
    assert faster["backend"] == "faster-whisper"
    assert faster["default_beam_size"] == 5
    assert "vad" in faster["capabilities"] and "vad" not in tiny["capabilities"]
    assert "wav" in info["accepted_formats"]


def test_openapi_and_docs(client):
    assert client.get("/api/openapi.json").json()["info"]["title"] == "Whisper Transcript API"
    assert client.get("/api/docs").status_code == 200
    assert client.get("/api/redoc").status_code == 200


def test_upload_metadata_and_renditions(client):
    media = upload(client, seconds=3.0)
    assert media["channels"] == 2
    assert media["sample_rate"] == 44_100
    assert abs(media["duration"] - 3.0) < 0.01

    wav = client.get(f"/api/media/{media['id']}/audio")
    assert wav.headers["content-type"] == "audio/wav"
    assert wav.content[:4] == b"RIFF"
    ranged = client.get(f"/api/media/{media['id']}/audio", headers={"Range": "bytes=0-99"})
    assert ranged.status_code == 206
    assert len(ranged.content) == 100

    wf = client.get(f"/api/media/{media['id']}/waveform", params={"points": 100}).json()
    assert len(wf["min"]) == len(wf["max"]) == 100
    assert max(wf["max"]) > 0.25

    for kind in ("power", "mel"):
        png = client.get(f"/api/media/{media['id']}/spectrogram", params={"kind": kind})
        assert png.content[:8] == b"\x89PNG\r\n\x1a\n"

    assert client.delete(f"/api/media/{media['id']}").status_code == 204
    assert client.get(f"/api/media/{media['id']}").status_code == 404


def test_upload_rejects_bad_type(client):
    r = client.post("/api/media", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_upload_rejects_undecodable(client):
    r = client.post("/api/media", files={"file": ("broken.wav", b"not audio", "audio/wav")})
    assert r.status_code == 422


def test_upload_rejects_too_large(client):
    r = client.post("/api/media", files={"file": ("big.wav", b"0" * (6 * 1024 * 1024), "audio/wav")})
    assert r.status_code == 413


def test_transcription_flow(client):
    media = upload(client, seconds=45.0, sample_rate=16_000, channels=1)
    r = client.post("/api/transcriptions", json={"media_id": media["id"], "language": "Italian"})
    assert r.status_code == 202
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "completed", job
    assert job["progress"] == 1.0
    assert job["duration"] == 45.0
    assert job["processed_seconds"] == 45.0
    assert job["language"] == "Italian"
    assert job["backend"] == "transformers"
    assert job["result"]["language"] == "it"
    assert job["result"]["segments"]

    events = client.get(f"/api/transcriptions/{job['id']}/events")
    assert events.headers["content-type"].startswith("text/event-stream")
    assert '"status":"completed"' in events.text

    srt = client.get(f"/api/transcriptions/{job['id']}/export", params={"format": "srt"})
    assert srt.headers["content-disposition"] == 'attachment; filename="clip.srt"'
    assert "-->" in srt.text


def test_transcription_unknown_media_and_model(client):
    assert client.post("/api/transcriptions", json={"media_id": "nope"}).status_code == 404
    media = upload(client)
    r = client.post("/api/transcriptions", json={"media_id": media["id"], "model": "nope"})
    assert r.status_code == 404


def test_one_shot_transcribe(client):
    r = client.post(
        "/api/transcribe",
        files={"file": ("talk.wav", make_wav(12.0), "audio/wav")},
        data={"format": "txt", "task": "translate"},
    )
    assert r.status_code == 200, r.text
    assert r.text == "w0 w10\n"


def test_faster_whisper_flow(client, fake_whisper_model):
    media = upload(client, seconds=25.0, sample_rate=16_000, channels=1)
    r = client.post(
        "/api/transcriptions",
        json={"media_id": media["id"], "model": "faster-whisper-tiny", "beam_size": 3, "vad_filter": True},
    )
    assert r.status_code == 202, r.text
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "completed", job
    assert job["backend"] == "faster-whisper"
    assert (job["beam_size"], job["vad_filter"]) == (3, True)
    assert job["result"]["detected_language"] == "it"
    assert job["result"]["text"] == "f0 f10 f20"
    assert fake_whisper_model.calls[0]["beam_size"] == 3


def test_vad_rejected_for_transformers_model(client):
    media = upload(client)
    r = client.post("/api/transcriptions", json={"media_id": media["id"], "vad_filter": True})
    assert r.status_code == 400
    assert "VAD" in r.json()["detail"]


def test_unknown_language_rejected(client):
    media = upload(client)
    r = client.post("/api/transcriptions", json={"media_id": media["id"], "language": "Klingon"})
    assert r.status_code == 400


def test_beam_size_bounds(client):
    media = upload(client)
    r = client.post("/api/transcriptions", json={"media_id": media["id"], "beam_size": 50})
    assert r.status_code == 422
