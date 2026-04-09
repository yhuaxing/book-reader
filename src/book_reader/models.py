from dataclasses import dataclass
from enum import Enum


class SegmentType(Enum):
    NARRATION = "narration"
    DIALOGUE = "dialogue"


@dataclass
class Segment:
    type: SegmentType
    text: str
    speaker: str | None = None
    gender: str | None = None
    emotion: str = "neutral"

    def to_dict(self) -> dict:
        d: dict = {"type": self.type.value, "text": self.text, "emotion": self.emotion}
        if self.speaker is not None:
            d["speaker"] = self.speaker
        if self.gender is not None:
            d["gender"] = self.gender
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "Segment":
        return cls(
            type=SegmentType(data["type"]),
            text=data["text"],
            speaker=data.get("speaker"),
            gender=data.get("gender"),
            emotion=data.get("emotion", "neutral"),
        )
