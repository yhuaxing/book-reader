import json
import pytest
from unittest.mock import patch, MagicMock

from click.testing import CliRunner
from pydub.generators import Sine

from book_reader.cli import main
from book_reader.models import Segment, SegmentType


@pytest.fixture
def runner():
    return CliRunner()


def _fake_segments():
    return [
        Segment(type=SegmentType.NARRATION, text="他走进房间。", emotion="neutral"),
        Segment(type=SegmentType.DIALOGUE, text="你好。", speaker="张三", gender="male", emotion="angry"),
    ]


def _fake_audio():
    return Sine(440).to_audio_segment(duration=1000)


def _mock_config():
    cfg = MagicMock()
    cfg.llm.base_url = "http://localhost:1234/v1"
    cfg.llm.model = "test"
    cfg.tts.engine = "edge"
    cfg.tts.device = "cpu"
    cfg.audio.format = "mp3"
    cfg.audio.sample_rate = 24000
    cfg.edge = MagicMock()
    cfg.f5 = MagicMock()
    return cfg


# --- preprocess tests ---


@patch("book_reader.cli.preprocess_text", return_value=_fake_segments())
@patch("book_reader.cli.load_config")
def test_preprocess_single_file(mock_config, mock_preprocess, runner, tmp_path):
    mock_config.return_value = _mock_config()

    txt = tmp_path / "chapter01.txt"
    txt.write_text("他走进房间。", encoding="utf-8")
    out_dir = tmp_path / "preprocessed"

    result = runner.invoke(main, ["preprocess", str(txt), "-o", str(out_dir)])
    assert result.exit_code == 0

    json_file = out_dir / "chapter01.json"
    assert json_file.exists()
    data = json.loads(json_file.read_text(encoding="utf-8"))
    assert data["source"] == "chapter01.txt"
    assert len(data["segments"]) == 2
    assert data["segments"][0]["type"] == "narration"
    assert data["segments"][1]["speaker"] == "张三"


@patch("book_reader.cli.preprocess_text", return_value=_fake_segments())
@patch("book_reader.cli.load_config")
def test_preprocess_directory(mock_config, mock_preprocess, runner, tmp_path):
    mock_config.return_value = _mock_config()

    input_dir = tmp_path / "novel"
    input_dir.mkdir()
    (input_dir / "ch01.txt").write_text("第一章", encoding="utf-8")
    (input_dir / "ch02.txt").write_text("第二章", encoding="utf-8")
    out_dir = tmp_path / "preprocessed"

    result = runner.invoke(main, ["preprocess", str(input_dir), "-o", str(out_dir)])
    assert result.exit_code == 0
    assert (out_dir / "ch01.json").exists()
    assert (out_dir / "ch02.json").exists()


# --- synthesize tests ---


@patch("book_reader.cli.create_engine")
@patch("book_reader.cli.load_config")
def test_synthesize_single_file(mock_config, mock_create_engine, runner, tmp_path):
    mock_config.return_value = _mock_config()
    mock_engine = MagicMock()
    mock_engine.synthesize.return_value = _fake_audio()
    mock_create_engine.return_value = mock_engine

    json_file = tmp_path / "chapter01.json"
    data = {
        "source": "chapter01.txt",
        "segments": [s.to_dict() for s in _fake_segments()],
    }
    json_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "output"

    result = runner.invoke(main, ["synthesize", str(json_file), "-o", str(out_dir)])
    assert result.exit_code == 0
    mock_engine.synthesize.assert_called_once()


@patch("book_reader.cli.create_engine")
@patch("book_reader.cli.load_config")
def test_synthesize_directory(mock_config, mock_create_engine, runner, tmp_path):
    mock_config.return_value = _mock_config()
    mock_engine = MagicMock()
    mock_engine.synthesize.return_value = _fake_audio()
    mock_create_engine.return_value = mock_engine

    input_dir = tmp_path / "preprocessed"
    input_dir.mkdir()
    for name in ["ch01", "ch02"]:
        data = {"source": f"{name}.txt", "segments": [s.to_dict() for s in _fake_segments()]}
        (input_dir / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "output"

    result = runner.invoke(main, ["synthesize", str(input_dir), "-o", str(out_dir)])
    assert result.exit_code == 0
    assert mock_engine.synthesize.call_count == 2


# --- convert tests (convenience command) ---


@patch("book_reader.cli.preprocess_text", return_value=_fake_segments())
@patch("book_reader.cli.create_engine")
@patch("book_reader.cli.load_config")
def test_convert_single_file(mock_config, mock_create_engine, mock_preprocess, runner, tmp_path):
    mock_config.return_value = _mock_config()
    mock_engine = MagicMock()
    mock_engine.synthesize.return_value = _fake_audio()
    mock_create_engine.return_value = mock_engine

    txt = tmp_path / "chapter01.txt"
    txt.write_text("他走进房间。", encoding="utf-8")
    out_dir = tmp_path / "output"

    result = runner.invoke(main, ["convert", str(txt), "-o", str(out_dir)])
    assert result.exit_code == 0
    mock_engine.synthesize.assert_called_once()


@patch("book_reader.cli.preprocess_text", return_value=_fake_segments())
@patch("book_reader.cli.create_engine")
@patch("book_reader.cli.load_config")
def test_convert_directory(mock_config, mock_create_engine, mock_preprocess, runner, tmp_path):
    mock_config.return_value = _mock_config()
    mock_engine = MagicMock()
    mock_engine.synthesize.return_value = _fake_audio()
    mock_create_engine.return_value = mock_engine

    input_dir = tmp_path / "novel"
    input_dir.mkdir()
    (input_dir / "ch01.txt").write_text("第一章", encoding="utf-8")
    (input_dir / "ch02.txt").write_text("第二章", encoding="utf-8")
    out_dir = tmp_path / "output"

    result = runner.invoke(main, ["convert", str(input_dir), "-o", str(out_dir)])
    assert result.exit_code == 0
    assert mock_engine.synthesize.call_count == 2
