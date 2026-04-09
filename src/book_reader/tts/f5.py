import re
import tempfile
from pathlib import Path

import soundfile as sf
from pydub import AudioSegment

from book_reader.config import AudioConfig, F5Config
from book_reader.models import Segment, SegmentType
from book_reader.tts.base import TTSEngine

_MAX_CHARS_PER_CHUNK = 400


class F5TTSEngine(TTSEngine):
    def __init__(self, f5_config: F5Config, audio_config: AudioConfig, device: str):
        self.f5_config = f5_config
        self.audio_config = audio_config
        self.device = device
        self._voice_map: dict[str, str] = {}  # speaker -> gender
        self._male_idx = 0
        self._female_idx = 0

        from f5_tts.api import F5TTS
        self._model = F5TTS(device=device)

    def assign_voice(self, speaker: str, gender: str | None) -> None:
        if speaker in self._voice_map:
            return
        self._voice_map[speaker] = gender or "male"

    def _get_ref_name(self, segment: Segment) -> str:
        if segment.type == SegmentType.NARRATION:
            return self.f5_config.narration_ref

        gender = self._voice_map.get(segment.speaker, "male") if segment.speaker else "male"
        emotion = segment.emotion or "neutral"

        if gender == "female":
            emotions = self.f5_config.female_emotions
        else:
            emotions = self.f5_config.male_emotions

        return emotions.get(emotion, emotions.get("neutral", "male_neutral"))

    def _ref_paths(self, ref_name: str) -> tuple[Path, Path]:
        base = Path(self.f5_config.voices_dir)
        return base / f"{ref_name}.wav", base / f"{ref_name}.txt"

    @staticmethod
    def _force_split(text: str) -> list[str]:
        """Split text that exceeds _MAX_CHARS_PER_CHUNK at character boundaries."""
        parts: list[str] = []
        while len(text) > _MAX_CHARS_PER_CHUNK:
            parts.append(text[:_MAX_CHARS_PER_CHUNK])
            text = text[_MAX_CHARS_PER_CHUNK:]
        if text:
            parts.append(text)
        return parts

    def _split_long_text(self, text: str) -> list[str]:
        if len(text) <= _MAX_CHARS_PER_CHUNK:
            return [text]
        chunks: list[str] = []
        sentences = re.split(r"(?<=[。！？；\n])", text)
        current = ""
        for sentence in sentences:
            if not sentence:
                continue
            if len(current) + len(sentence) > _MAX_CHARS_PER_CHUNK and current:
                chunks.extend(self._force_split(current))
                current = ""
            current += sentence
        if current:
            chunks.extend(self._force_split(current))
        return chunks

    def synthesize(self, segments: list[Segment]) -> AudioSegment:
        for seg in segments:
            if seg.type == SegmentType.DIALOGUE and seg.speaker:
                self.assign_voice(seg.speaker, seg.gender)

        pause = AudioSegment.silent(
            duration=int(self.audio_config.pause_between_paragraphs * 1000)
        )
        combined = AudioSegment.empty()

        for seg in segments:
            ref_name = self._get_ref_name(seg)
            ref_wav, ref_txt = self._ref_paths(ref_name)

            if not ref_wav.exists():
                raise FileNotFoundError(f"Voice reference file not found: {ref_wav}")

            ref_text = ref_txt.read_text(encoding="utf-8").strip() if ref_txt.exists() else ""

            chunks = self._split_long_text(seg.text)
            seg_audio = AudioSegment.empty()

            for chunk in chunks:
                wav, sr, _ = self._model.infer(
                    ref_file=str(ref_wav),
                    ref_text=ref_text,
                    gen_text=chunk,
                )
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    sf.write(f.name, wav, sr)
                    tmp_path = f.name
                try:
                    chunk_audio = AudioSegment.from_file(tmp_path, format="wav")
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
                seg_audio += chunk_audio  # No pause between chunks of same segment

            if len(combined) > 0:
                combined += pause
            combined += seg_audio

        return combined
