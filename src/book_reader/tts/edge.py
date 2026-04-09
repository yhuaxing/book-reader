import asyncio
import io
import tempfile
from pathlib import Path

import edge_tts
from pydub import AudioSegment

from book_reader.config import AudioConfig, EdgeConfig
from book_reader.models import Segment, SegmentType
from book_reader.tts.base import TTSEngine


class EdgeTTSEngine(TTSEngine):
    def __init__(self, edge_config: EdgeConfig, audio_config: AudioConfig):
        self.edge_config = edge_config
        self.audio_config = audio_config
        self._voice_map: dict[str, str] = {}
        self._male_idx = 0
        self._female_idx = 0

    def assign_voice(self, speaker: str, gender: str | None) -> None:
        if speaker in self._voice_map:
            return
        if gender == "female":
            voices = self.edge_config.female_voices
            if not voices:
                raise ValueError("No female voices configured in edge config")
        else:
            voices = self.edge_config.male_voices
            if not voices:
                raise ValueError("No male voices configured in edge config")
        idx = (self._female_idx if gender == "female" else self._male_idx) % len(voices)
        self._voice_map[speaker] = voices[idx]
        if gender == "female":
            self._female_idx += 1
        else:
            self._male_idx += 1

    def _get_voice_for_segment(self, segment: Segment) -> str:
        if segment.type == SegmentType.NARRATION:
            return self.edge_config.narration_voice
        if segment.speaker and segment.speaker in self._voice_map:
            return self._voice_map[segment.speaker]
        return self.edge_config.narration_voice

    async def _synthesize_one(self, text: str, voice: str) -> bytes:
        communicate = edge_tts.Communicate(text, voice)
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        return buf.getvalue()

    async def _synthesize_all(self, tasks: list[tuple[str, str]]) -> list[bytes]:
        return await asyncio.gather(
            *(self._synthesize_one(text, voice) for text, voice in tasks)
        )

    def synthesize(self, segments: list[Segment]) -> AudioSegment:
        for seg in segments:
            if seg.type == SegmentType.DIALOGUE and seg.speaker:
                self.assign_voice(seg.speaker, seg.gender)

        pause = AudioSegment.silent(
            duration=int(self.audio_config.pause_between_paragraphs * 1000)
        )

        # Collect all (text, voice) pairs then synthesize concurrently
        tasks = [(seg.text, self._get_voice_for_segment(seg)) for seg in segments]
        all_audio_bytes = asyncio.run(self._synthesize_all(tasks))

        combined = AudioSegment.empty()
        for audio_bytes in all_audio_bytes:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                f.write(audio_bytes)
                tmp_path = f.name
            try:
                chunk = AudioSegment.from_file(tmp_path, format="mp3")
            finally:
                Path(tmp_path).unlink(missing_ok=True)

            if len(combined) > 0:
                combined += pause
            combined += chunk

        return combined
