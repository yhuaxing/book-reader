from pydub import AudioSegment
from pydub.generators import Sine
from pathlib import Path
import tempfile

from book_reader.audio import normalize_audio, export_audio


def _make_tone(duration_ms=500, freq=440, volume=-20):
    return Sine(freq).to_audio_segment(duration=duration_ms) + volume


def test_normalize_audio():
    quiet = _make_tone(volume=-40)
    normalized = normalize_audio(quiet, target_dbfs=-20.0)
    assert abs(normalized.dBFS - (-20.0)) < 1.0


def test_export_mp3():
    audio = _make_tone()
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "test.mp3"
        export_audio(audio, out, fmt="mp3")
        assert out.exists()
        assert out.stat().st_size > 0


def test_export_wav():
    audio = _make_tone()
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "test.wav"
        export_audio(audio, out, fmt="wav")
        assert out.exists()
        assert AudioSegment.from_file(str(out), format="wav").duration_seconds > 0
