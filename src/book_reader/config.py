from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Works both in dev checkout and when installed as a package
_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent.parent / "configs" / "default.yaml"


@dataclass
class LLMConfig:
    base_url: str = "http://localhost:1234/v1"
    model: str = ""
    system_prompt: str = ""
    system_prompt_file: str = ""


@dataclass
class TTSConfig:
    engine: str = "f5"
    device: str = "cuda"


@dataclass
class F5Config:
    voices_dir: str = "voices"
    narration_ref: str = "narration"
    male_emotions: dict[str, str] = field(default_factory=lambda: {"neutral": "male_neutral"})
    female_emotions: dict[str, str] = field(default_factory=lambda: {"neutral": "female_neutral"})


@dataclass
class EdgeConfig:
    narration_voice: str = "zh-CN-XiaoxiaoNeural"
    male_voices: list[str] = field(default_factory=list)
    female_voices: list[str] = field(default_factory=list)


@dataclass
class AudioConfig:
    format: str = "mp3"
    sample_rate: int = 24000
    pause_between_paragraphs: float = 0.8


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    f5: F5Config = field(default_factory=F5Config)
    edge: EdgeConfig = field(default_factory=EdgeConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)


def _dict_to_dataclass(cls, data: dict):
    fieldnames = {f.name for f in cls.__dataclass_fields__.values()}
    return cls(**{k: v for k, v in data.items() if k in fieldnames})


def load_config(path: Path | None = None) -> Config:
    if path is not None:
        config_path = path
    elif _DEFAULT_CONFIG.exists():
        config_path = _DEFAULT_CONFIG
    else:
        # No config file found, return defaults
        return Config()

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    return Config(
        llm=_dict_to_dataclass(LLMConfig, raw.get("llm", {})),
        tts=_dict_to_dataclass(TTSConfig, raw.get("tts", {})),
        f5=_dict_to_dataclass(F5Config, raw.get("f5", {})),
        edge=_dict_to_dataclass(EdgeConfig, raw.get("edge", {})),
        audio=_dict_to_dataclass(AudioConfig, raw.get("audio", {})),
    )
