from pathlib import Path

from pydub import AudioSegment


def normalize_audio(audio: AudioSegment, target_dbfs: float = -20.0) -> AudioSegment:
    if audio.dBFS == float("-inf"):
        return audio
    return audio.apply_gain(target_dbfs - audio.dBFS)


def export_audio(audio: AudioSegment, output_path: Path, fmt: str = "mp3") -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audio.export(str(output_path), format=fmt)
