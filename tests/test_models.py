from book_reader.models import Segment, SegmentType


def test_narration_segment():
    seg = Segment(type=SegmentType.NARRATION, text="他推开门。")
    assert seg.type == SegmentType.NARRATION
    assert seg.text == "他推开门。"
    assert seg.speaker is None
    assert seg.gender is None
    assert seg.emotion == "neutral"


def test_dialogue_segment():
    seg = Segment(
        type=SegmentType.DIALOGUE,
        text="你好。",
        speaker="张三",
        gender="male",
        emotion="angry",
    )
    assert seg.speaker == "张三"
    assert seg.gender == "male"
    assert seg.emotion == "angry"


def test_segment_from_dict():
    data = {"type": "narration", "text": "沉默。"}
    seg = Segment.from_dict(data)
    assert seg.type == SegmentType.NARRATION
    assert seg.emotion == "neutral"


def test_narration_to_dict():
    seg = Segment(type=SegmentType.NARRATION, text="沉默。")
    d = seg.to_dict()
    assert d == {"type": "narration", "text": "沉默。", "emotion": "neutral"}
    assert "speaker" not in d
    assert "gender" not in d


def test_dialogue_to_dict():
    seg = Segment(type=SegmentType.DIALOGUE, text="走吧。", speaker="李雪", gender="female", emotion="gentle")
    d = seg.to_dict()
    assert d == {"type": "dialogue", "text": "走吧。", "emotion": "gentle", "speaker": "李雪", "gender": "female"}


def test_dialogue_from_dict():
    data = {"type": "dialogue", "text": "走吧。", "speaker": "李雪", "gender": "female", "emotion": "gentle"}
    seg = Segment.from_dict(data)
    assert seg.type == SegmentType.DIALOGUE
    assert seg.speaker == "李雪"
    assert seg.gender == "female"
    assert seg.emotion == "gentle"
