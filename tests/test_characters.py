import json
from pathlib import Path

from book_reader.characters import extract_characters, build_character_map, save_character_map, load_character_map
from book_reader.models import Segment, SegmentType


def test_extract_characters():
    segments = [
        Segment(type=SegmentType.NARRATION, text="旁白"),
        Segment(type=SegmentType.DIALOGUE, text="你好", speaker="张三", gender="male"),
        Segment(type=SegmentType.DIALOGUE, text="嗯", speaker="李雪", gender="female"),
        Segment(type=SegmentType.DIALOGUE, text="走吧", speaker="张三", gender="male"),
    ]
    chars = extract_characters(segments)
    assert chars == {"张三": "male", "李雪": "female"}


def test_build_character_map(tmp_path):
    for i, (speaker, gender) in enumerate([("张三", "male"), ("李雪", "female")]):
        data = {
            "source": f"ch{i}.txt",
            "segments": [
                {"type": "dialogue", "text": "话", "speaker": speaker, "gender": gender, "emotion": "neutral"},
            ],
        }
        (tmp_path / f"ch{i}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    char_map = build_character_map(tmp_path)
    assert "张三" in char_map
    assert "李雪" in char_map
    assert char_map["张三"] == "male"
    assert char_map["李雪"] == "female"


def test_save_and_load_character_map(tmp_path):
    char_map = {"张三": "male", "李雪": "female"}
    path = tmp_path / "characters.json"
    save_character_map(char_map, path)

    loaded = load_character_map(path)
    assert loaded == char_map


def test_load_character_map_missing(tmp_path):
    loaded = load_character_map(tmp_path / "nonexistent.json")
    assert loaded == {}
