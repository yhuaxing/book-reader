# book-reader

中文小说 TXT 转音频工具。支持多角色语音、男女声区分、情感语气控制。

## 功能特性

- **多角色语音** — 自动识别小说中的不同角色，每个角色使用不同的声音
- **男女声区分** — 根据角色性别分配对应的男声/女声
- **情感语气** — 根据对话语气（愤怒、温柔、兴奋、悲伤等）选择对应情感的参考音频
- **两步式工作流** — 预处理和合成可分步执行，支持检查和修改中间结果
- **双引擎支持** — F5-TTS（离线高质量）和 Edge TTS（云端快速）

## 工作原理

```
TXT文件 → LLM预处理(角色识别/语气标注) → JSON → TTS合成(多音色) → MP3/WAV
```

1. **预处理**：通过 LM Studio 本地 LLM 分析小说文本，识别角色、性别、语气，输出结构化 JSON
2. **合成**：TTS 引擎根据角色性别和语气选择对应参考音频，生成语音并拼接为完整音频

## 环境要求

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (包管理器)
- [ffmpeg](https://ffmpeg.org/) (音频编码)
- [LM Studio](https://lmstudio.ai/) (本地 LLM 服务)

### F5-TTS 引擎（离线）额外要求

- 支持 ROCm 的 AMD GPU 或支持 CUDA 的 NVIDIA GPU
- PyTorch 对应版本（ROCm 版或 CUDA 版）

### Edge TTS 引擎（云端）额外要求

- 网络连接

## 安装

```bash
# 克隆项目
git clone <your-repo-url> book-reader
cd book-reader

# 创建虚拟环境并安装
uv venv
uv pip install -e ".[dev]"

# 安装 ffmpeg（Ubuntu/Debian）
sudo apt install ffmpeg

# 安装 ffmpeg（macOS）
brew install ffmpeg
```

## 配置

### 1. 配置 LM Studio

1. 启动 LM Studio，加载一个中文能力较强的模型（推荐 Qwen2.5 或更新版本）
2. 开启 LM Studio 的本地服务器（默认端口 1234）
3. 编辑 `configs/default.yaml`，填入模型名：

```yaml
llm:
  base_url: "http://localhost:1234/v1"
  model: "你的模型名称"  # 例如 "qwen2.5-7b-instruct"
```

### 2. 准备参考音频（F5-TTS 引擎）

F5-TTS 使用参考音频来克隆声音。你需要在 `voices/` 目录下准备参考音频文件。

每个参考音频需要两个文件：
- `.wav` — 3-10 秒的音频片段
- `.txt` — 该音频对应的文字内容（转写）

#### 文件命名规则

```
voices/
├── narration.wav          # 旁白参考音频
├── narration.txt          # 旁白音频的文字转写
├── male_neutral.wav       # 男声-平静
├── male_neutral.txt
├── male_angry.wav         # 男声-愤怒
├── male_angry.txt
├── male_excited.wav       # 男声-兴奋
├── male_excited.txt
├── male_sad.wav           # 男声-悲伤
├── male_sad.txt
├── female_neutral.wav     # 女声-平静
├── female_neutral.txt
├── female_gentle.wav      # 女声-温柔
├── female_gentle.txt
├── female_excited.wav     # 女声-兴奋
├── female_excited.txt
├── female_sad.wav         # 女声-悲伤
└── female_sad.txt
```

> **提示**：不需要准备所有情感的音频。缺少某种情感时会自动回退到 `neutral`。最少只需要 `narration.wav`、`male_neutral.wav`、`female_neutral.wav` 三对文件即可运行。

#### .txt 文件内容示例

```
# male_neutral.txt
这是一段用平静语气朗读的示例文字。
```

### 3. TTS 引擎选择

在 `configs/default.yaml` 中设置默认引擎：

```yaml
tts:
  engine: "f5"    # f5 = F5-TTS（离线） | edge = Edge TTS（云端）
  device: "cuda"  # cuda（GPU，含 ROCm 通过 HIP 映射）| cpu
```

也可以通过命令行参数覆盖：`--engine edge`

### 4. Edge TTS 音色配置

Edge TTS 使用微软预设音色，无需准备参考音频：

```yaml
edge:
  narration_voice: "zh-CN-XiaoxiaoNeural"   # 旁白音色
  male_voices:                                # 男声音色池（多角色轮换）
    - "zh-CN-YunjianNeural"
    - "zh-CN-YunxiNeural"
  female_voices:                              # 女声音色池
    - "zh-CN-XiaoxiaoNeural"
    - "zh-CN-XiaohanNeural"
```

## 使用方法

### 准备小说文件

将小说按章节拆分为 TXT 文件，放入一个目录：

```
novel/
├── 第001章.txt
├── 第002章.txt
├── 第003章.txt
└── ...
```

### 方式一：分步执行（推荐）

分步执行的好处是可以在合成前检查和修改 LLM 的预处理结果。

#### 步骤 1：预处理

将 TXT 转换为结构化 JSON：

```bash
book-reader preprocess ./novel/ -o ./preprocessed/
```

每个 TXT 文件会生成一个同名 JSON 文件，以及一个全书角色表：

```
preprocessed/
├── characters.json    # 全书角色表（角色→性别映射）
├── 第001章.json
├── 第002章.json
└── ...
```

JSON 文件内容示例：

```json
{
  "source": "第001章.txt",
  "segments": [
    {"type": "narration", "text": "他推开门，看见她站在窗前。", "emotion": "neutral"},
    {"type": "dialogue", "speaker": "张三", "gender": "male", "text": "你怎么在这里？", "emotion": "angry"},
    {"type": "dialogue", "speaker": "李雪", "gender": "female", "text": "我等你很久了。", "emotion": "gentle"},
    {"type": "narration", "text": "房间里陷入了沉默。", "emotion": "sad"}
  ]
}
```

> **提示**：你可以手动编辑 JSON 文件来修正 LLM 的识别错误（角色名、性别、语气等），然后再执行合成。

`characters.json` 记录了全书所有角色及其性别，合成时会自动加载以确保同一角色跨章节使用同一音色：

```json
{
  "张三": "male",
  "李雪": "female",
  "王五": "male"
}
```

> **提示**：你可以手动编辑 `characters.json` 来修正 LLM 识别错误的性别。

#### 步骤 2：合成

将 JSON 转换为音频：

```bash
# 使用默认引擎（F5-TTS）
book-reader synthesize ./preprocessed/ -o ./output/

# 使用 Edge TTS
book-reader synthesize ./preprocessed/ -o ./output/ --engine edge

# 输出 WAV 格式
book-reader synthesize ./preprocessed/ -o ./output/ --format wav
```

### 方式二：一步到位

跳过中间 JSON，直接从 TXT 生成音频：

```bash
book-reader convert ./novel/ -o ./output/
```

### 处理单个文件

所有命令都支持单个文件：

```bash
book-reader preprocess 第001章.txt -o ./preprocessed/
book-reader synthesize 第001章.json -o ./output/
book-reader convert 第001章.txt -o ./output/
```

### 断点续传

批量处理时，使用 `--skip-existing` 跳过已生成的文件，适合中断后恢复：

```bash
# 预处理中断后恢复，跳过已有 JSON
book-reader preprocess ./novel/ -o ./preprocessed/ --skip-existing

# 合成中断后恢复，跳过已有音频
book-reader synthesize ./preprocessed/ -o ./output/ --skip-existing
```

### 按小说类型定制 Prompt

不同类型的小说（武侠、言情、玄幻）可以使用不同的 LLM prompt 来优化角色和情感识别。

项目内置了示例 prompt 文件：

```
configs/prompts/
├── wuxia.txt      # 武侠小说
└── romance.txt    # 言情小说
```

使用方法：在配置文件中指定 prompt 文件路径：

```yaml
llm:
  system_prompt_file: "configs/prompts/wuxia.txt"
```

也可以直接在配置中内联 prompt：

```yaml
llm:
  system_prompt: "你是一个中文小说文本分析助手..."
```

优先级：`system_prompt_file` > `system_prompt` > 内置默认

### 使用自定义配置

```bash
book-reader convert ./novel/ -o ./output/ --config my_config.yaml
```

## 完整命令参考

```
book-reader preprocess <输入路径> -o <输出目录> [--skip-existing] [--config <配置文件>]
book-reader synthesize <输入路径> -o <输出目录> [--engine f5|edge] [--format mp3|wav] [--skip-existing] [--config <配置文件>]
book-reader convert    <输入路径> -o <输出目录> [--engine f5|edge] [--format mp3|wav] [--skip-existing] [--config <配置文件>]
```

| 参数 | 说明 |
|------|------|
| `<输入路径>` | TXT/JSON 文件或包含多个文件的目录 |
| `-o, --output` | 输出目录 |
| `--engine` | TTS 引擎：`f5`（默认）或 `edge` |
| `--format` | 输出格式：`mp3`（默认）或 `wav` |
| `--skip-existing` | 跳过已有输出文件（断点续传） |
| `--config` | 自定义配置文件路径 |

## 配置文件完整说明

```yaml
# LLM 配置（LM Studio）
llm:
  base_url: "http://localhost:1234/v1"  # LM Studio 服务地址
  model: ""                              # 模型名称

# TTS 引擎配置
tts:
  engine: "f5"    # 默认引擎：f5 | edge
  device: "cuda"  # 计算设备：cuda | cpu

# F5-TTS 配置
f5:
  voices_dir: "voices"            # 参考音频目录
  narration_ref: "narration"      # 旁白参考音频名（不含扩展名）
  male_emotions:                  # 男声情感 → 参考音频映射
    neutral: "male_neutral"
    angry: "male_angry"
    excited: "male_excited"
    sad: "male_sad"
  female_emotions:                # 女声情感 → 参考音频映射
    neutral: "female_neutral"
    gentle: "female_gentle"
    excited: "female_excited"
    sad: "female_sad"

# Edge TTS 配置
edge:
  narration_voice: "zh-CN-XiaoxiaoNeural"
  male_voices:
    - "zh-CN-YunjianNeural"
    - "zh-CN-YunxiNeural"
  female_voices:
    - "zh-CN-XiaoxiaoNeural"
    - "zh-CN-XiaohanNeural"

# 音频输出配置
audio:
  format: "mp3"                    # 输出格式：mp3 | wav
  sample_rate: 24000               # 采样率
  pause_between_paragraphs: 0.8    # 段落间停顿（秒）

# 注：AMD GPU 用户 device 设为 "cuda" 即可，ROCm 通过 HIP 自动映射为 CUDA 接口
```

## TTS 引擎对比

| | F5-TTS | Edge TTS |
|---|--------|----------|
| 运行方式 | 本地离线 | 微软云端 |
| 速度 | 中等（RTF ~0.15） | 极快 |
| 音质 | 好 | 中上 |
| 声音定制 | 零样本克隆（自定义参考音频） | 仅限微软预设音色 |
| 情感控制 | 通过不同情感的参考音频 | 有限 |
| GPU 要求 | 需要（AMD ROCm / NVIDIA CUDA） | 不需要 |
| 网络要求 | 不需要 | 需要 |

## 项目结构

```
book-reader/
├── src/book_reader/
│   ├── cli.py              # 命令行入口（preprocess/synthesize/convert）
│   ├── preprocessor.py     # LLM 文本预处理
│   ├── models.py           # 数据模型（Segment）
│   ├── config.py           # 配置加载
│   ├── audio.py            # 音频后处理
│   └── tts/
│       ├── base.py         # TTS 引擎抽象基类
│       ├── f5.py           # F5-TTS 实现
│       └── edge.py         # Edge TTS 实现
├── configs/
│   └── default.yaml        # 默认配置
├── voices/                  # 参考音频（用户自备）
├── tests/                   # 测试
└── pyproject.toml
```

## 开发

```bash
# 安装开发依赖
uv pip install -e ".[dev]"

# 运行测试
uv run pytest -v

# 运行单个测试
uv run pytest tests/test_models.py::test_narration_segment -v
```

## License

MIT
