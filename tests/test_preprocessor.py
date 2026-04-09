import json
from unittest.mock import MagicMock, patch

from book_reader.models import Segment, SegmentType
from book_reader.preprocessor import preprocess_text


def _mock_llm_response(content: str) -> MagicMock:
    choice = MagicMock()
    choice.message.content = content
    response = MagicMock()
    response.choices = [choice]
    return response


@patch("book_reader.preprocessor.openai.OpenAI")
def test_preprocess_simple_text(mock_openai_cls):
    llm_output = json.dumps([
        {"type": "narration", "text": "他走进房间。", "emotion": "neutral"},
        {"type": "dialogue", "speaker": "张三", "gender": "male", "text": "你怎么在这里？", "emotion": "angry"},
    ], ensure_ascii=False)

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_llm_response(llm_output)
    mock_openai_cls.return_value = mock_client

    segments = preprocess_text(
        "他走进房间。\n张三说：\u201c你怎么在这里？\u201d",
        base_url="http://localhost:1234/v1",
        model="test",
    )

    assert len(segments) == 2
    assert segments[0].type == SegmentType.NARRATION
    assert segments[0].emotion == "neutral"
    assert segments[1].type == SegmentType.DIALOGUE
    assert segments[1].speaker == "张三"
    assert segments[1].emotion == "angry"


@patch("book_reader.preprocessor.openai.OpenAI")
def test_preprocess_long_text_batches(mock_openai_cls):
    batch1 = json.dumps([
        {"type": "narration", "text": "第一段。", "emotion": "neutral"},
    ], ensure_ascii=False)
    batch2 = json.dumps([
        {"type": "narration", "text": "第二段。", "emotion": "neutral"},
    ], ensure_ascii=False)

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        _mock_llm_response(batch1),
        _mock_llm_response(batch2),
    ]
    mock_openai_cls.return_value = mock_client

    segments = preprocess_text(
        "第一段。\n第二段。",
        base_url="http://localhost:1234/v1",
        model="test",
        batch_size=10,
    )

    assert len(segments) == 2
    assert mock_client.chat.completions.create.call_count == 2
