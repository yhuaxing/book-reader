"""Integration smoke test — mocks LLM and TTS network calls, tests full pipeline."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from click.testing import CliRunner
from pydub.generators import Sine

from book_reader.cli import main


def _llm_response(segments_json: str) -> MagicMock:
    choice = MagicMock()
    choice.message.content = segments_json
    resp = MagicMock()
    resp.choices = [choice]
    return resp


@patch("book_reader.preprocessor.openai.OpenAI")
@patch("book_reader.tts.edge.edge_tts.Communicate")
def test_full_pipeline_edge(mock_communicate_cls, mock_openai_cls, tmp_path):
    llm_output = json.dumps([
        {"type": "narration", "text": "他走进房间。", "emotion": "neutral"},
        {"type": "dialogue", "speaker": "张三", "gender": "male", "text": "你好。", "emotion": "angry"},
    ], ensure_ascii=False)
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _llm_response(llm_output)
    mock_openai_cls.return_value = mock_client

    # Create fake mp3 audio bytes from a tone
    tone = Sine(440).to_audio_segment(duration=500)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tone.export(f.name, format="mp3")
        mp3_bytes = Path(f.name).read_bytes()
        Path(f.name).unlink()

    # Mock edge_tts.Communicate to return fake audio
    async def fake_stream():
        yield {"type": "audio", "data": mp3_bytes}

    mock_comm = MagicMock()
    mock_comm.stream = fake_stream
    mock_communicate_cls.return_value = mock_comm

    input_file = tmp_path / "chapter.txt"
    input_file.write_text("他走进房间。\n张三说：\u201c你好。\u201d", encoding="utf-8")
    output_dir = tmp_path / "output"

    runner = CliRunner()
    result = runner.invoke(main, [
        "convert", str(input_file),
        "-o", str(output_dir),
        "--engine", "edge",
    ])

    assert result.exit_code == 0, result.output
    mp3_files = list(output_dir.glob("*.mp3"))
    assert len(mp3_files) == 1
    assert mp3_files[0].stat().st_size > 0
