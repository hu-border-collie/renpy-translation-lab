# GUI 快速开始

文档地图：[docs/README.md](README.md)

安装工作台后，Ren'Py 用户可按编号步骤完成 Batch、耐久 Sync 或多项目后台队列任务，RPG Maker MV 用户可选择耐久 Sync 或 Gemini 直连 Batch，Twine / SugarCube 用户可按对应小节翻译单文件 HTML。完整界面说明见 [GUI 工作台](gui_workbench.md)，配置字段说明见 [安装与本地配置](setup.md)。

## 开始前

准备以下内容：

- Python 3.11 或更高版本；
- 一份待处理游戏的**副本或备份**；
- 所选模型的凭据，Gemini Batch 需要 Gemini 直连配置；
- RPG Maker MV 需要可信原版、独立目标副本和已核对的核心／插件清单，安装后进入 [MV 步骤](#rpg-maker-mv)；
- Ren'Py 需要 `work` 目录，通常包含 `game/tl/<language>/`。如果只有 `original/game`，可稍后通过 GUI 准备 `work`。生成 TL 模板还需 Ren'Py SDK。

本项目以源码形式运行，目前没有零配置安装包，也不负责游戏解包或重打包。

## 1. 安装并启动

在仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-gui.txt
python -m gui_qt
```

Linux / macOS 激活命令为 `source .venv/bin/activate`。未安装推荐字体不会阻止 GUI 启动；界面会回退到系统字体。

![Ren'Py Translation Lab 图形工作台（Fluent 2 浅色主题）](images/gui/workbench_light.png)

## RPG Maker MV

1. 对照[首期支持矩阵](rpgmaker_mv_sync.md#首期支持矩阵)确认核心、插件和文本范围。在「项目与环境」点击「指定本地目录…」（或在「设置 → 项目列表」切换后返回「项目与环境」）选择目标副本，点击「准备 MV 项目」。可先点击「调查游戏兼容性（只读）」与「导出待审阅清单…」排查六个核心脚本、禁用／未知插件、版本冲突与差异；草稿不可直接充当批准文件。完成独立审阅并另存批准文件后，再选择原版与批准的兼容性清单，点击「保存并检查文本范围」。可在「设置 → 项目」复核源目录、清单和可选显示字段。
2. 在「项目与环境」点击「导出覆盖材料」。完成[独立审阅](rpgmaker_mv_sync.md#独立覆盖审阅)后，用「导入核对结果」载入记录，再运行环境检查。未支持候选仍需单独核对。
3. 先在「设置 → 密钥 / 模型与供应商」配置凭据与模型，再到「翻译」选择主模型和「同步」或「Gemini Batch」。预检后确认范围与费用再启动。任务完成后检查结果，只有最新检查允许写回（同步同时核对检查预览，Gemini Batch 核对检查与质量报告）才应用到目标副本。
4. 在副本中复测字体、选项分支与存读档。换版须重新核对并建任务，中断时从原任务恢复，详见[更新与恢复](rpgmaker_mv_sync.md#更新与恢复)。MV 无需执行下方的 Ren'Py 模板准备步骤。

## Twine / SugarCube

1. 在「项目与环境」选择包含单文件 HTML 的独立工作目录，在配置中启用 `engine: "sugarcube"` 并分别指定 `sugarcube.source_html` 与独立的 `sugarcube.output_html`（仅支持资源已内嵌的 SugarCube 2.37.3 导出）。
2. 在「项目与环境」导出覆盖材料，完成审阅并导入核对结果，再重新运行环境检查。
3. 在「翻译」页选择主模型与执行方式（「同步」使用耐久 Sync，「Gemini Batch」可进入离线预检与分包管理），确认预算与范围后启动。
4. 完成后运行检查并核对绑定的 HTML 预览；只有最新检查允许写回时才执行 `apply` 生成独立译版 HTML。详细约束、术语/宏设定注入与离线定点订正见 [SugarCube 同步与 Batch 工作流](sync_workflow.md#sugarcube-单文件-html)和 [GUI 工作台](gui_workbench.md#主流程)。

## 2. 选择项目（Ren'Py）

打开左侧「项目与环境」，在顶部执行以下任一操作：

- 点击「指定本地目录…」，选择当前游戏的 `work` 目录；如果尚无 `work`，选择包含 `original/game` 的项目根目录；
- 或点击「切换项目」，到「设置 → 项目列表」使用 **「创建 / 接入工作区…」**：选择目录 → 预览总表初始化/接入选项 → 确认。成功后再从列表「切换到此项目」。

如果选择的项目根目录下已经存在 `work`，GUI 会提示并切换到该目录。若尚无 `work`，但项目中已有 `original/game`，点击「准备工作目录」创建 `work/game` 副本；这一步不会生成 TL 模板，也不会调用 Gemini。接入工作区本身也**不会**自动准备 `work` 或下载 Ren'Py SDK。

典型目录如下：

```text
Game_Example/
├─ original/
├─ work/
│  └─ game/
│     └─ tl/
│        └─ <language>/
└─ build/
```

## 3. 配置密钥和模型

打开左侧「设置」：

1. 在「密钥」中点击「管理 API Key」，添加并保存 Gemini API Key。密钥文件保存在本机，本项目没有自建中转服务；实际 API 调用仍会把认证信息、待译文本、提示词和启用的上下文直接发送给 Google。
2. 在「模型」中确认同步与 Batch 模型。第一次使用可以保留推荐值。
3. 在「项目」中确认翻译目录、术语表和准备流程；需要生成或刷新 TL 模板时，再配置 Ren'Py SDK。
4. 修改模型、项目、上下文或高级设置后，点击底部「保存设置」。API Key 管理对话框会单独保存密钥，不依赖这个按钮。
5. 如需切换浅色 / 深色主题、跟随系统强调色、在 Windows 11 启用可选 Mica 窗口背景或下载推荐字体，可在「外观」中调整；主题、强调色与窗口背景切换会立即预览，点击「保存设置」后写入配置。

如果项目需要专有术语或角色口吻，可在 `work` 目录准备 `glossary.json` 和可选的 `macro_setting.md`。没有它们仍可运行，但上下文质量可能较低。

不要把“密钥保存在本地”理解为“文本不会离开本机”：Gemini Batch / 同步调用会把待译内容与必要上下文发送给 Google；选择 LiteLLM 同步后端时会发送给所选 Provider。处理敏感文本前请核对账号层级与供应商当前的数据使用、日志和保留政策。完整边界见 [同步翻译工作流 · 数据边界](sync_workflow.md#gemini-与-litellm-数据边界)。

## 4. 运行环境检查

回到「项目与环境」，点击「环境检查」。该检查不会调用 Gemini，也不会写回 `.rpy`。

- 有阻塞项：按摘要修正项目路径、TL 模板、SDK 或配置，然后重新检查。
- 只有可选建议：可以按项目需要处理，不等同于阻塞。
- 需要生成 TL 模板：先在「设置 → 项目」配置 Ren'Py SDK，再按界面提示生成模板。

环境检查通过前，批量翻译和同步翻译不会启动。

## 5. 完成一次 Batch 翻译

1. 打开左侧「翻译」（在顶部选择器中确认使用「批量翻译」；同一页面也可改选「同步」运行可恢复的耐久 Sync）。
2. 点击「开始翻译」，按界面提示确认任务与费用边界。
3. 等待流程依次完成准备、提交、云端执行、下载结果和安全校验。中途离开或重启后，可使用「继续翻译」或「查询云端状态」。
4. 在写回区域查看检查结论：
   - 「可写回」：确认正在操作游戏副本或已有备份，再点击「写回翻译」；
   - 「可写回，有质量报警」：可以先写回，但写回后需按规则、文件和严重程度处理报警；
   - 「需处理」或「禁止写回」：展开「问题处理」，先修补、补译或重新检查，不要尝试强行写回。

底层安全流程为：

```text
doctor -> build -> submit -> status -> download -> check -> apply
```

只有最近一次 `check` 与当前任务结果匹配且 `writeback_gate.decision=allow` 时，GUI 才允许执行 `apply`。`allow` 只表示源快照、身份、占位符和标签等结构条件满足写回合同，**不代表译文内容已经达到交付质量**；`quality_gate` 会单独显示质量报警。

如需先人工通读已有译文，打开左侧「订正」并保持「批量」模式。环境检查通过且确实
存在可导出的译文时，点击「导出润色语料」即可生成只读的 JSONL、Markdown 与
`revision_corpus_manifest.json`。结果区会显示条目/文件数量、生成时间和三类 artifact
路径，也可打开输出目录或复制路径；导出不会修改 `.rpy`。没有项目、检查未通过、没有
可导出译文或已有任务运行时，入口会在点击前禁用；刚完成翻译或写回后，请重新运行
环境检查以刷新当前译文计数。

如需导入人工或 Agent 润色建议，打开左侧「订正」，点击「导入润色提案」并选择
schema v1 JSONL。GUI 会在本地校验 occurrence identity、语料/项目快照、当前译文、
Ren'Py 标签变量和 adapter 写回计划，然后先生成共享 staged-selection 候选会话；导入步骤
不会修改 `.rpy`。结果区会显示有效、未选择、无效、过期、冲突计数，筛选表支持按 reason、
文件和状态过滤，并只能勾选有效候选。明确确认后才会写出选择 JSON 并生成订正预览；
项目切换、提案重新导入或源文件变化会使旧候选会话过期。
CLI 与 GUI 会把相对 `tl_dir` 按同一 `game_root` 解析为 canonical project identity，
所以同一项目的相对/绝对路径表示可以继续接续 staged session。
只有候选会话 `session_status=ready` 且存在有效可选项时才会自动打开选择对话框；
stale、无有效候选或 blocked 状态会停留在摘要并提示重新导入或修正提案。
若配套 `revision_corpus_manifest.json` 不在 proposal 同目录，可在随后出现的可选文件
对话框中指定；若没有 manifest，可取消并由逐行项目身份与快照字段完成校验。
只有确认后的状态为 `previewed` 的提案包才会开放「写回订正」。完整字段合同见
[Batch 工作流与安全检查](batch_workflows.md#导入人工--agent-润色提案)。

## 6. 写回后

- 检查翻译目录中的改动，并在 Ren'Py 中运行 lint 或实际启动游戏验证。
- 按 `quality_findings.jsonl` / 结果区质量报警继续人工或 LLM 语义通读；错译、反讽、术语与语气不能由 `writeback_gate=allow` 保证。
- 保留任务记录和失败报告，直到确认项目可正常运行。
- 如需一次批量管理多个 Ren'Py 项目的预处理、耐久 Sync 与检查（全程不写回），可在「设置 → 项目列表」多选项目并点击「加入后台队列…」，随后从页眉「任务中心」（`Ctrl+Shift+Q`）查看进度、费用账本与异常恢复动作。
- 不要把 API Key、私有游戏脚本、Batch 结果或日志提交到公开仓库。

遇到问题时，可在页眉打开「运行日志」，查看任务上下文、可复制命令和原始 CLI 输出。高级恢复流程见 [Batch 工作流与安全检查](batch_workflows.md)。
