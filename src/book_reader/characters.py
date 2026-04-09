"""Character map: tracks speakers across chapters for consistent voice assignment."""
import json
from pathlib import Path

from book_reader.models import Segment, SegmentType


def extract_characters(segments: list[Segment]) -> dict[str, str]:
    """Extract unique speaker→gender mapping from segments."""
    chars: dict[str, str] = {}
    for seg in segments:
        if seg.type == SegmentType.DIALOGUE and seg.speaker and seg.speaker not in chars:
            chars[seg.speaker] = seg.gender or "male"
    return chars


def build_character_map(json_dir: Path) -> dict[str, str]:
    """Scan all JSON files in a directory and build a unified character map."""
    all_chars: dict[str, str] = {}
    for json_file in sorted(json_dir.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        if "segments" not in data:
            continue
        segments = [Segment.from_dict(s) for s in data["segments"]]
        chars = extract_characters(segments)
        for speaker, gender in chars.items():
            if speaker not in all_chars:
                all_chars[speaker] = gender
    return all_chars


def save_character_map(char_map: dict[str, str], path: Path) -> None:
    """Save character map to JSON file."""
    path.write_text(
        json.dumps(char_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_character_map(path: Path) -> dict[str, str]:
    """Load character map from JSON file."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
