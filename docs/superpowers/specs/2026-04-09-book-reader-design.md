# book-reader 设计文档

## 概述

将单章 TXT 小说文件转为音频。通过 LM Studio 提供的 LLM 进行文本预处理（清洗、角色识别、性别判断、语气标注），通过 TTS 引擎合成语音，不同角色使用不同音色，区分男女声，根据语气选择对应情感的参考音频。

支持两个 TTS 引擎：F5-TTS（离线，快速，flow-matching）和 Edge TTS（云端快速）。

## 运行环境

- 系统: Kubuntu 25.10
- 显卡: AMD Radeon VII (16GB HBM2, gfx906)
- 内存: 16GB
- ROCm: 6.3.3
- LM Studio: 本地运行，提供 OpenAI 兼容 API

## 输入输出

- **输入**: 单章 TXT 文件，或包含多个 TXT 文件的目录
- **输出**: MP3（默认）或 WAV 音频文件，每个 TXT 对应一个音频

## 项目结构

```
book-reader/
├── src/book_reader/
│   ├── __init__.py
│   ├── cli.py              # 命令行入口
│   ├── preprocessor.py     # 文本预处理（调用 LM Studio）
│   ├── tts/
│   │   ├── __init__.py     # 引擎注册 + 工厂
│   │   ├── base.py         # TTS 引擎抽象基类
│   │   ├── f5.py           # F5-TTS 实现
│   │   └── edge.py         # Edge TTS 实现
│   └── audio.py            # 音频后处理（拼接、归一化、格式转换）
├── configs/
│   └── default.yaml        # 默认配置
├── voices/                  # 参考音频文件（用户自备）
│   ├── narration.wav        # 旁白参考音频
│   ├── narration.txt        # 旁白参考音频的文字内容
│   ├── male_neutral.wav     # 男声-平静
│   ├── male_neutral.txt
│   ├── male_angry.wav       # 男声-愤怒
│   ├── male_angry.txt
│   ├── female_neutral.wav   # 女声-平静
│   ├── female_neutral.txt
│   ├── female_gentle.wav    # 女声-温柔
│   └── female_gentle.txt
├── docs/
├── tests/
└── pyproject.toml
```

## 核心流程

```
TXT文件 → 文本预处理(LM Studio) → 结构化分段(含语气) → TTS合成(按语气选参考音频) → 音频拼接/归一化 → MP3/WAV
```

## 模块设计

### 1. CLI (cli.py)

使用 click 构建命令行。

```bash
# 单文件（默认 F5-TTS）
book-reader convert chapter01.txt -o output/

# 整个目录
book-reader convert ./novel/ -o output/

# 使用 Edge TTS（快速模式）
book-reader convert chapter01.txt -o output/ --engine edge

# 指定格式
book-reader convert chapter01.txt -o output/ --format wav
```

### 2. 文本预处理 (preprocessor.py)

调用 LM Studio OpenAI 兼容 API，职责：

1. **文本清洗** — 去除广告、排版符号、乱码
2. **数字/特殊符号转中文读法** — 如 "3000人" → "三千人"（F5-TTS 无内置 text normalization）
3. **角色识别与性别判断** — 从对话中提取说话人并判断性别
4. **语气标注** — 标注每段的情感（neutral/angry/gentle/excited/sad 等）
5. **结构化输出** — 每段标注为旁白或特定角色的对话，附带语气

分批发送给 LLM，每批控制在 LLM 上下文窗口安全范围内。

**输出格式**:

```json
[
  {"type": "narration", "text": "他推开门，看见她站在窗前。", "emotion": "neutral"},
  {"type": "dialogue", "speaker": "张三", "gender": "male", "text": "你怎么在这里？", "emotion": "angry"},
  {"type": "dialogue", "speaker": "李雪", "gender": "female", "text": "我等你很久了。", "emotion": "gentle"},
  {"type": "narration", "text": "房间里陷入了沉默。", "emotion": "neutral"}
]
```

### 3. TTS 引擎 (tts/)

**抽象基类 `TTSEngine`**:

```python
class TTSEngine(ABC):
    @abstractmethod
    def synthesize(self, segments: list[Segment]) -> AudioSegment:
        """将结构化文本段落列表合成为音频"""
        ...
```

#### F5-TTS 实现 (f5.py) — 默认引擎

模型: [F5-TTS v1 Base](https://github.com/SWivid/F5-TTS)

核心特性：
- 纯 flow-matching 扩散模型，**无内部 LLM/AR 步骤**，推理快
- 零样本声音克隆：用 3-10 秒参考音频定义音色
- RTF (Real-Time Factor) ≈ 0.15，3000 字预估 1-2 分钟
- PyTorch 原生，ROCm 兼容

**语气 → 参考音频映射策略**：

LLM 标注的语气(emotion) + 性别(gender) 决定使用哪个参考音频：

```
(gender=male, emotion=neutral) → voices/male_neutral.wav
(gender=male, emotion=angry)   → voices/male_angry.wav
(gender=female, emotion=gentle)→ voices/female_gentle.wav
旁白                           → voices/narration.wav
```

每个参考音频配一个同名 `.txt` 文件，内容是该音频的文字转写（F5-TTS 零样本克隆需要）。

**角色音色一致性**：
- 维护 `speaker → 基础参考音频` 映射（按性别分配）
- 同一角色使用同一基础音色，但根据语气切换到对应情感的参考音频
- 如果某个语气没有对应的参考音频，回退到 neutral

**F5-TTS Python API**:

```python
from f5_tts.api import F5TTS

model = F5TTS(device="cuda")
wav, sr, spec = model.infer(
    ref_file="voices/male_neutral.wav",
    ref_text="参考音频的文字内容",
    gen_text="需要生成的文本",
)
```

#### Edge TTS 实现 (edge.py) — 快速引擎

- 微软云端 API，免费，极快
- 按性别分配预设音色（如晓晓、云健）
- 旁白使用固定音色
- 依赖网络连接

**音色配置**:

```yaml
edge:
  narration_voice: "zh-CN-XiaoxiaoNeural"
  male_voices:
    - "zh-CN-YunjianNeural"
    - "zh-CN-YunxiNeural"
  female_voices:
    - "zh-CN-XiaoxiaoNeural"
    - "zh-CN-XiaohanNeural"
```

### 4. 音频后处理 (audio.py)

- 音频片段拼接
- 段落间插入可配置的停顿时长
- 音量归一化
- 输出为 MP3（默认）或 WAV

## 配置文件 (configs/default.yaml)

```yaml
llm:
  base_url: "http://localhost:1234/v1"
  model: ""  # LM Studio 中加载的模型名

tts:
  engine: "f5"       # f5 | edge
  device: "cuda"     # ROCm 通过 HIP 映射为 cuda

f5:
  voices_dir: "voices"
  narration_ref: "narration"           # 对应 voices/narration.wav + .txt
  male_emotions:                        # 男声情感参考音频
    neutral: "male_neutral"
    angry: "male_angry"
    excited: "male_excited"
    sad: "male_sad"
  female_emotions:                      # 女声情感参考音频
    neutral: "female_neutral"
    gentle: "female_gentle"
    excited: "female_excited"
    sad: "female_sad"

edge:
  narration_voice: "zh-CN-XiaoxiaoNeural"
  male_voices: ["zh-CN-YunjianNeural", "zh-CN-YunxiNeural"]
  female_voices: ["zh-CN-XiaoxiaoNeural", "zh-CN-XiaohanNeural"]

audio:
  format: "mp3"
  sample_rate: 24000
  pause_between_paragraphs: 0.8  # 秒
```

## 技术栈

| 组件 | 选择 |
|------|------|
| 语言 | Python 3.12+ |
| TTS (离线) | F5-TTS v1 Base (PyTorch + ROCm, flow-matching, 无内部LLM) |
| TTS (云端) | Edge TTS |
| LLM | LM Studio (OpenAI 兼容 API) |
| 音频处理 | pydub + ffmpeg |
| CLI | click |
| 配置 | PyYAML |
| 包管理 | uv |

## 性能预估

F5-TTS flow-matching 架构，无自回归步骤：
- RTF ≈ 0.15（在 GPU 上）
- 3000 字章节预估 1-2 分钟
- 显存占用较低，和 LM Studio 共存无压力

## 后续扩展

- 批量模式优化（并行处理、进度条、断点续传）
- ONNX Runtime + MIGraphX 推理加速（F5-TTS 为纯扩散模型，ONNX 导出比含 LLM 的模型更简单）
- 更多 TTS 引擎选项，见 [TTS引擎方案对比](2026-04-09-tts-engine-comparison.md)
