# AI-cutting

AI-cutting 是本地运行的中文口播视频自动剪辑工具。上传一个或多个视频后，它会完成语音识别、语义清理、字幕断句、视频裁切、字幕渲染和封面生成，并保留精修台作为研发验收与特殊情况处理入口。

## 当前生产链路

```text
ASR 不可变 token / 时间戳
  → DeepSeek Pro 全文语义编辑（纠错、删除）
  → DeepSeek Pro 字幕断句（关闭深度思考）
  → 本地确定性编译
  → 11 字硬上限验证
  → 视频裁切、字幕与封面渲染
```

链路约束：

- Pro 是唯一语义决策者；Flash 不纠错、不删词。
- AI 只能引用 ASR 已有 token，不能补写漏词、换序或重写事实。
- 本地程序不修改 AI 的语义决定，只校验 token 身份、覆盖、时间轴和 11 字硬上限；真实像素宽度仅用于预览诊断。
- 删除会映射到音视频，并吸收失败表达两侧附着的停顿。
- 不确定编辑保留原话；结构非法或质量门失败时不生成可发布成片。
- “重新断句”只调用 Flash，不改变已验证纠错和删除。

## 主要功能

- 单视频和最多 20 条视频批量处理。
- 豆包录音文件识别 2.0，保留逐词时间戳；旧接口只作兼容回退。
- DeepSeek Pro 全文纠错、口吃/改口/重复删除。
- DeepSeek Flash 使用 `caption-boundaries-v1`，结合完整文稿、停顿、韵律和字幕容量直接选择最终边界。
- 字幕、内容标题、封面标题独立样式预设。
- 平台档与母版档导出，支持字幕、ASR JSON、诊断报告和批量 ZIP。
- 任务暂停、恢复、取消、归档及服务重启恢复。
- 精修台支持字幕、片段、标题、封面和时间线调整。
- AI 实验室只展示生产实际使用的 Pro 语义编辑和 Pro 字幕断句两个阶段。

## 环境要求

- Python 3.10+
- FFmpeg / FFprobe，且 FFmpeg 支持 libass
- 豆包录音文件识别凭证
- DeepSeek 兼容接口地址、API Key、Pro 模型名和 Flash 模型名

安装依赖：

```bash
pip install -r requirements.txt
```

Windows 推荐安装项目验证过的固定版本。它会复制到 Git 忽略的项目私有目录，不修改或卸载系统 FFmpeg：

```bash
python scripts/setup_ffmpeg.py --install-compatible
```

macOS：

```bash
brew install ffmpeg
python scripts/setup_ffmpeg.py --source-dir "$(brew --prefix ffmpeg)/bin" --link
```

程序按“项目固定版 → 显式兼容目录 → WinGet/Homebrew → 系统 PATH”选择同一目录中的 FFmpeg/FFprobe，不再自动使用旧 Spleeter 工具。项目固定版优先，避免包管理器自动升级后与显卡驱动失配。运行 `python scripts/diagnose_video_runtime.py` 可查看实际路径、版本、硬件编码自检和 CPU 回退原因。

## 启动

Windows 双击 `start_web.bat`，或手动运行：

```bash
python -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000/`。启动器会复用已运行的服务；8000 被其他程序占用时才选择 8001–8009。

本地单机默认同时处理 1 个视频任务，其他任务排队；DeepSeek 同时在途请求最多 3 个，避免多人同时提交时瞬间打满接口。部署者可用 `AI_CUTTING_MAX_CONCURRENT_JOBS` 和 `AI_CUTTING_MAX_CONCURRENT_LLM_REQUESTS` 调整，均不建议超过机器编码能力和模型账户限额。

## 首次配置

1. 打开“设置”。
2. 配置 DeepSeek 接口地址、Pro 模型、Flash 模型和 API Key，并分别测试两个模型。
3. 在“高级兼容设置”配置豆包语音凭证与识别模式。
4. 按需填写业务词典；可以留空。
5. 保存后创建任务。DeepSeek 配置不完整时，系统会在上传前明确拒绝创建任务。

设置和密钥只保存在本机的 `web/settings.local.json`，该文件不会提交到 Git。

## 使用流程

1. 上传视频，按需填写内容标题、封面标题或绑定 UTF-8 `.md/.txt` 逐字稿。
2. 选择剪辑强度、字幕预设和导出档位。
3. 创建任务并等待质量门完成。
4. 下载成片、封面或批量 ZIP。
5. 仅在研发验收或特殊情况需要时进入精修台。无字幕精修源会在首次进入时按需生成，不再拖慢普通出片。

逐字稿格式见 [docs/TRANSCRIPT_FORMAT.md](docs/TRANSCRIPT_FORMAT.md)，故障处理见 [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)，质量评测见 [docs/QUALITY_EVALUATION.md](docs/QUALITY_EVALUATION.md)。

## 输出

默认输出：

```text
标题-日期.mp4
标题-日期-封面.jpg
```

可选输出：

```text
subtitle.ass
subtitle.srt
volcengine_segments.json
edit_report.json
全部结果.zip
```

精修台导出会额外生成精修视频、封面、字幕、编辑计划和渲染清单。

## 回归检查

```bash
python scripts/check_all.py
```

检查范围包括 Python 编译、编码和密钥扫描、FFmpeg 时间线、硬件编码回退、按需精修源、暂停恢复、渲染档位、字幕时间、韵律、`caption-boundaries-v1`、Web 错误边界、精修台与 AI Lab JavaScript、界面规则和 Git 空白字符。

当前核心单项检查：

```bash
python scripts/check_markdown_edit.py
python scripts/check_editor_timeline.py
python scripts/check_pipeline_resume.py
python scripts/check_web_error_boundaries.py
```

实验工具位于 `scripts/experiments/`，输出目录 `evaluation/diagnostics/` 已忽略。历史方案统一归档在 [docs/archive](docs/archive/README.md)。

## 安全与兼容

- `jobs/`、`input/`、`output/`、媒体、缓存、诊断结果和本地设置均已忽略。
- 旧任务、旧成片和历史 AI 决策仍可读取、预览和下载；已退出的旧 AI 协议不能重新分析。
- 默认只允许本机访问。公网部署前必须实现账号/租户隔离、密钥托管、任务队列、对象存储、配额和审计，参见 [公网部署架构蓝图](docs/PUBLIC_DEPLOYMENT_BLUEPRINT.md)。
- 数据治理规则见 [docs/DATA_GOVERNANCE.md](docs/DATA_GOVERNANCE.md)。
