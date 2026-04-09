import tempfile
from pathlib import Path

import yaml

from book_reader.config import Config, load_config


def test_load_config_from_file():
    data = {
        "llm": {"base_url": "http://localhost:1234/v1", "model": "test-model"},
        "tts": {"engine": "edge", "device": "cpu"},
        "edge": {
            "narration_voice": "zh-CN-XiaoxiaoNeural",
            "male_voices": ["zh-CN-YunjianNeural"],
            "female_voices": ["zh-CN-XiaoxiaoNeural"],
        },
        "audio": {"format": "mp3", "sample_rate": 24000, "pause_between_paragraphs": 0.8},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        path = f.name

    config = load_config(Path(path))
    assert config.llm.base_url == "http://localhost:1234/v1"
    assert config.llm.model == "test-model"
    assert config.tts.engine == "edge"
    assert config.audio.format == "mp3"


def test_load_default_config():
    config = load_config()
    assert config.llm.base_url == "http://localhost:1234/v1"
    assert config.tts.engine == "f5"


def test_config_override():
    config = load_config()
    config.tts.engine = "edge"
    assert config.tts.engine == "edge"
