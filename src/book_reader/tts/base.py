from abc import ABC, abstractmethod

from pydub import AudioSegment

from book_reader.models import Segment


class TTSEngine(ABC):
    @abstractmethod
    def synthesize(self, segments: list[Segment]) -> AudioSegment:
        ...

    @abstractmethod
    def assign_voice(self, speaker: str, gender: str | None) -> None:
        ...

    def load_character_map(self, char_map: dict[str, str]) -> None:
        """Pre-assign voices for all characters from a character map."""
        for speaker, gender in char_map.items():
            self.assign_voice(speaker, gender)
