import pytest

from book_reader.config import AudioConfig, EdgeConfig
from book_reader.models import Segment, SegmentType
from book_reader.tts.edge import EdgeTTSEngine


@pytest.fixture
def engine():
    return EdgeTTSEngine(
        edge_config=EdgeConfig(
            narration_voice="zh-CN-XiaoxiaoNeural",
            male_voices=["zh-CN-YunjianNeural", "zh-CN-YunxiNeural"],
            female_voices=["zh-CN-XiaoxiaoNeural", "zh-CN-XiaohanNeural"],
        ),
        audio_config=AudioConfig(),
    )


def test_assign_voice_male(engine):
    engine.assign_voice("张三", "male")
    assert engine._voice_map["张三"] == "zh-CN-YunjianNeural"


def test_assign_voice_female(engine):
    engine.assign_voice("李雪", "female")
    assert engine._voice_map["李雪"] == "zh-CN-XiaoxiaoNeural"


def test_assign_voice_round_robin(engine):
    engine.assign_voice("男A", "male")
    engine.assign_voice("男B", "male")
    assert engine._voice_map["男A"] == "zh-CN-YunjianNeural"
    assert engine._voice_map["男B"] == "zh-CN-YunxiNeural"


def test_assign_voice_same_speaker_reuses(engine):
    engine.assign_voice("张三", "male")
    engine.assign_voice("张三", "male")
    assert engine._voice_map["张三"] == "zh-CN-YunjianNeural"


def test_get_voice_narration(engine):
    seg = Segment(type=SegmentType.NARRATION, text="旁白")
    voice = engine._get_voice_for_segment(seg)
    assert voice == "zh-CN-XiaoxiaoNeural"


def test_get_voice_dialogue(engine):
    seg = Segment(type=SegmentType.DIALOGUE, text="你好", speaker="张三", gender="male")
    engine.assign_voice("张三", "male")
    voice = engine._get_voice_for_segment(seg)
    assert voice == "zh-CN-YunjianNeural"


def test_assign_voice_empty_male_voices():
    engine = EdgeTTSEngine(
        edge_config=EdgeConfig(narration_voice="zh-CN-XiaoxiaoNeural", male_voices=[], female_voices=["zh-CN-XiaoxiaoNeural"]),
        audio_config=AudioConfig(),
    )
    with pytest.raises(ValueError, match="No male voices"):
        engine.assign_voice("张三", "male")


def test_assign_voice_empty_female_voices():
    engine = EdgeTTSEngine(
        edge_config=EdgeConfig(narration_voice="zh-CN-XiaoxiaoNeural", male_voices=["zh-CN-YunjianNeural"], female_voices=[]),
        audio_config=AudioConfig(),
    )
    with pytest.raises(ValueError, match="No female voices"):
        engine.assign_voice("李雪", "female")
