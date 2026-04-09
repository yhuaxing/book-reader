import pytest
from pathlib import Path

from book_reader.config import AudioConfig, F5Config
from book_reader.models import Segment, SegmentType
from book_reader.tts.f5 import F5TTSEngine


@pytest.fixture
def config():
    return F5Config(
        voices_dir="voices",
        narration_ref="narration",
        male_emotions={
            "neutral": "male_neutral",
            "angry": "male_angry",
        },
        female_emotions={
            "neutral": "female_neutral",
            "gentle": "female_gentle",
        },
    )


def _make_engine(config):
    """Create engine without loading the F5-TTS model."""
    engine = F5TTSEngine.__new__(F5TTSEngine)
    engine.f5_config = config
    engine.audio_config = AudioConfig()
    engine.device = "cpu"
    engine._voice_map = {}
    engine._male_idx = 0
    engine._female_idx = 0
    engine._model = None
    return engine


def test_assign_voice_male(config):
    engine = _make_engine(config)
    engine.assign_voice("张三", "male")
    assert engine._voice_map["张三"] == "male"


def test_assign_voice_female(config):
    engine = _make_engine(config)
    engine.assign_voice("李雪", "female")
    assert engine._voice_map["李雪"] == "female"


def test_assign_voice_same_speaker_reuses(config):
    engine = _make_engine(config)
    engine.assign_voice("张三", "male")
    engine.assign_voice("张三", "male")
    assert engine._voice_map["张三"] == "male"


def test_get_ref_for_narration(config):
    engine = _make_engine(config)
    seg = Segment(type=SegmentType.NARRATION, text="旁白", emotion="neutral")
    ref_name = engine._get_ref_name(seg)
    assert ref_name == "narration"


def test_get_ref_for_dialogue_with_emotion(config):
    engine = _make_engine(config)
    engine.assign_voice("张三", "male")
    seg = Segment(type=SegmentType.DIALOGUE, text="你好", speaker="张三", gender="male", emotion="angry")
    ref_name = engine._get_ref_name(seg)
    assert ref_name == "male_angry"


def test_get_ref_fallback_to_neutral(config):
    engine = _make_engine(config)
    engine.assign_voice("张三", "male")
    seg = Segment(type=SegmentType.DIALOGUE, text="你好", speaker="张三", gender="male", emotion="sad")
    ref_name = engine._get_ref_name(seg)
    assert ref_name == "male_neutral"


def test_ref_paths(config):
    engine = _make_engine(config)
    wav, txt = engine._ref_paths("male_neutral")
    assert wav == Path("voices/male_neutral.wav")
    assert txt == Path("voices/male_neutral.txt")


def test_split_long_text_short(config):
    engine = _make_engine(config)
    assert engine._split_long_text("短文本") == ["短文本"]


def test_split_long_text_by_punctuation(config):
    engine = _make_engine(config)
    text = "。".join(["这是一段话" * 20] * 3) + "。"
    chunks = engine._split_long_text(text)
    for chunk in chunks:
        assert len(chunk) <= 400


def test_split_long_text_no_punctuation(config):
    engine = _make_engine(config)
    text = "啊" * 800  # 800 chars, no punctuation
    chunks = engine._split_long_text(text)
    assert len(chunks) == 2
    assert len(chunks[0]) == 400
    assert len(chunks[1]) == 400
