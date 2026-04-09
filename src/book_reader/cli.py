import json
from pathlib import Path

import click

from book_reader.audio import export_audio, normalize_audio
from book_reader.characters import build_character_map, load_character_map, save_character_map
from book_reader.config import load_config
from book_reader.models import Segment
from book_reader.preprocessor import preprocess_text, resolve_system_prompt
from book_reader.tts import create_engine

_CHARACTERS_FILE = "characters.json"


@click.group()
def main():
    """book-reader: Convert Chinese novel TXT files to audio."""
    pass


# --- preprocess command ---


def _preprocess_file(txt_path: Path, output_dir: Path, config, system_prompt: str) -> Path:
    click.echo(f"Preprocessing: {txt_path.name}")
    text = txt_path.read_text(encoding="utf-8")
    if not text.strip():
        click.echo(f"  Skipping: empty file {txt_path.name}")
        return output_dir / f"{txt_path.stem}.json"
    segments = preprocess_text(
        text,
        base_url=config.llm.base_url,
        model=config.llm.model,
        system_prompt=system_prompt,
    )
    click.echo(f"  Got {len(segments)} segments")

    out_path = output_dir / f"{txt_path.stem}.json"
    data = {
        "source": txt_path.name,
        "segments": [seg.to_dict() for seg in segments],
    }
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    click.echo(f"  Saved: {out_path}")
    return out_path


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("-o", "--output", "output_dir", required=True, type=click.Path())
@click.option("--skip-existing", is_flag=True, help="Skip files that already have output")
@click.option("--config", "config_path", default=None, type=click.Path(exists=True))
def preprocess(input_path: str, output_dir: str, skip_existing: bool, config_path: str | None):
    """Preprocess TXT file(s) into structured JSON."""
    config = load_config(Path(config_path) if config_path else None)
    system_prompt = resolve_system_prompt(config.llm.system_prompt, config.llm.system_prompt_file)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    input_p = Path(input_path)
    if input_p.is_file():
        txt_files = [input_p]
    elif input_p.is_dir():
        txt_files = sorted(input_p.glob("*.txt"))
        if not txt_files:
            click.echo("No .txt files found in directory.")
            return
        click.echo(f"Found {len(txt_files)} files")
    else:
        return

    skipped = 0
    for txt_file in txt_files:
        if skip_existing and (out / f"{txt_file.stem}.json").exists():
            skipped += 1
            continue
        _preprocess_file(txt_file, out, config, system_prompt)

    # Build character map from all preprocessed JSON files
    char_map = build_character_map(out)
    if char_map:
        char_path = out / _CHARACTERS_FILE
        save_character_map(char_map, char_path)
        click.echo(f"Character map: {len(char_map)} characters saved to {char_path}")

    if skipped:
        click.echo(f"Skipped {skipped} existing files")
    click.echo("Done!")


# --- synthesize command ---


def _synthesize_file(json_path: Path, output_dir: Path, engine, fmt: str) -> None:
    click.echo(f"Synthesizing: {json_path.name}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if "segments" not in data:
        click.echo(f"  Skipping: no 'segments' key in {json_path.name}")
        return
    segments = [Segment.from_dict(s) for s in data["segments"]]
    if not segments:
        click.echo(f"  Skipping: no segments in {json_path.name}")
        return
    click.echo(f"  {len(segments)} segments")

    audio = engine.synthesize(segments)
    audio = normalize_audio(audio)

    out_path = output_dir / f"{json_path.stem}.{fmt}"
    export_audio(audio, out_path, fmt=fmt)
    click.echo(f"  Saved: {out_path}")


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("-o", "--output", "output_dir", required=True, type=click.Path())
@click.option("--engine", "engine_name", default=None)
@click.option("--format", "fmt", default=None)
@click.option("--skip-existing", is_flag=True, help="Skip files that already have output")
@click.option("--config", "config_path", default=None, type=click.Path(exists=True))
def synthesize(input_path: str, output_dir: str, engine_name: str | None, fmt: str | None, skip_existing: bool, config_path: str | None):
    """Synthesize audio from preprocessed JSON file(s)."""
    config = load_config(Path(config_path) if config_path else None)

    if engine_name:
        config.tts.engine = engine_name
    if fmt:
        config.audio.format = fmt

    engine = create_engine(
        name=config.tts.engine,
        device=config.tts.device,
        audio_config=config.audio,
        edge_config=config.edge,
        f5_config=config.f5,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    input_p = Path(input_path)
    if input_p.is_file():
        json_files = [input_p]
    elif input_p.is_dir():
        json_files = sorted(
            f for f in input_p.glob("*.json") if f.name != _CHARACTERS_FILE
        )
        if not json_files:
            click.echo("No .json files found in directory.")
            return
        click.echo(f"Found {len(json_files)} files")

        # Load character map for consistent voice assignment across chapters
        char_map_path = input_p / _CHARACTERS_FILE
        char_map = load_character_map(char_map_path)
        if char_map:
            engine.load_character_map(char_map)
            click.echo(f"Loaded character map: {len(char_map)} characters")
    else:
        return

    skipped = 0
    for json_file in json_files:
        if skip_existing and (out / f"{json_file.stem}.{config.audio.format}").exists():
            skipped += 1
            continue
        _synthesize_file(json_file, out, engine, config.audio.format)

    if skipped:
        click.echo(f"Skipped {skipped} existing files")
    click.echo("Done!")


# --- convert command (convenience: preprocess + synthesize) ---


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("-o", "--output", "output_dir", required=True, type=click.Path())
@click.option("--engine", "engine_name", default=None)
@click.option("--format", "fmt", default=None)
@click.option("--skip-existing", is_flag=True, help="Skip files that already have output")
@click.option("--config", "config_path", default=None, type=click.Path(exists=True))
def convert(input_path: str, output_dir: str, engine_name: str | None, fmt: str | None, skip_existing: bool, config_path: str | None):
    """Convert TXT file(s) to audio (preprocess + synthesize in one step)."""
    config = load_config(Path(config_path) if config_path else None)

    if engine_name:
        config.tts.engine = engine_name
    if fmt:
        config.audio.format = fmt

    engine = create_engine(
        name=config.tts.engine,
        device=config.tts.device,
        audio_config=config.audio,
        edge_config=config.edge,
        f5_config=config.f5,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    system_prompt = resolve_system_prompt(config.llm.system_prompt, config.llm.system_prompt_file)

    input_p = Path(input_path)
    if input_p.is_file():
        txt_files = [input_p]
    elif input_p.is_dir():
        txt_files = sorted(input_p.glob("*.txt"))
        if not txt_files:
            click.echo("No .txt files found in directory.")
            return
        click.echo(f"Found {len(txt_files)} files")
    else:
        return

    skipped = 0
    for txt_path in txt_files:
        if skip_existing and (out / f"{txt_path.stem}.{config.audio.format}").exists():
            skipped += 1
            continue

        click.echo(f"Processing: {txt_path.name}")
        text = txt_path.read_text(encoding="utf-8")
        if not text.strip():
            click.echo(f"  Skipping: empty file {txt_path.name}")
            continue

        click.echo("  Preprocessing text...")
        segments = preprocess_text(
            text,
            base_url=config.llm.base_url,
            model=config.llm.model,
            system_prompt=system_prompt,
        )
        if not segments:
            click.echo(f"  Skipping: no segments in {txt_path.name}")
            continue
        click.echo(f"  Got {len(segments)} segments")

        click.echo("  Synthesizing audio...")
        audio = engine.synthesize(segments)
        audio = normalize_audio(audio)

        out_path = out / f"{txt_path.stem}.{config.audio.format}"
        export_audio(audio, out_path, fmt=config.audio.format)
        click.echo(f"  Saved: {out_path}")

    if skipped:
        click.echo(f"Skipped {skipped} existing files")
    click.echo("Done!")
