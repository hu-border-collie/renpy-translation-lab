# RPG Maker MV：Gemini Batch、耐久 Sync 与预处理

## 首期支持矩阵

按 [Agent / CLI 快速开始](quickstart_agent.md#rpg-maker-mv)或 [GUI 快速开始](quickstart_gui.md#rpg-maker-mv)配置项目。两种入口共用以下范围。

| 项目 | 支持范围与证据 |
| --- | --- |
| 材料 | 仅限已核对的 [MV 核心与插件组合](engine_adapter.md#rpgmaker-mv-a2)。版本声明冲突保留为未知。未经核对的组合及 MZ 不在支持范围。 |
| 默认文本 | 地图和公共事件中 101 消息块的 401 正文、102 选项与对应 402 镜像。保护控制码、空消息与分支结构。 |
| 可选文本 | 须显式启用系统术语白名单或地图显示名。其他数据库、角色名修改、MapInfos 名称回退、插件 UI、动态脚本、滚动文本和图片未覆盖。 |
| 耐久 Sync | 支持。共用[运行预算自动评估与预检保护](sync_workflow.md#运行预算自动评估与预检保护745)（`sync.max_total_attempts_per_run` / `sync.max_elapsed_seconds` 或 `rpgmaker_mv.*` 覆盖，不破坏 freshness 校验）。A4 用真实 DeepSeek 完成[小样本翻译与写回](plans/issue-567-a4-offline-pilot-2026-10-25.md)，随后在独立中文副本原生复测。 |
| Gemini Batch | 仅支持具备 `gemini_batch` 能力的 Gemini 直连配置。已用原创固定响应回归，A4 未实测远端 Batch。 |
| 其他入口 | 外部 Agent 工作包、修订、Ren'Py prepare、Story Memory 与 Project Analysis 注入未开放。 |

工程回归使用原创固定响应材料。真实三场景试点的 101 + 7 逐项核对、独立 Agent 审阅、字体、五分支与存读档结果见 [A4 原生验收报告](plans/issue-567-a4-native-acceptance-2026-12-20.md)。已测版本存在读档首框错位和回顾入口缺失两项原版限制，回顾界面与独立人工审校未验收。完整章节、全游戏汉化与通用版本兼容性尚未验收，不能从本页产品接线或三场景试点外推。

翻译 A/B 对比、项目快照、版本对比和跨版本旧译复用尚未开放。GUI 的「引擎与快照」仍可查看当前 MV Adapter 能力和覆盖核对路径。CLI、环境检查和命令参考沿用同一能力边界。

## 配置源、目标和支持窗口

原始源与目标必须是不同且不互相嵌套的内容目录，均直接包含 `data/` 和 `js/`。发布包有 `www/` 时工具会解析到其内容根；GUI 也可选择标准 `original/work` 项目根，自动定位目标 `work/www`。
先建立可信原始材料和受控目标副本；「准备 MV 项目」引导选择原始源与已核对的兼容性清单，保存后运行同一 doctor。它不执行 Ren'Py prepare，也不批准支持窗口或覆盖审阅。

在现有 `translator_config.json` 中设置：

```json
{
  "engine": "rpgmaker_mv",
  "game_root": "C:/Games/ChineseCopy/www",
  "rpgmaker_mv": {
    "source_root": "C:/Games/Original/www",
    "support_window_file": "C:/TranslationProject/approved-window.json",
    "occurrence_scope_file": "",
    "context_metadata_file": "",
    "reuse_duplicate_events": false,
    "display_fields": [],
    "reviewed_history_file": ""
  },
  "prepare": {"enabled": false},
  "include_files": ["data/Map001.json", "data/CommonEvents.json"],
  "sync": {
    "rag": {"enabled": false},
    "source_index": {"enabled": false},
    "story_memory": {"enabled": false},
    "project_analysis": {"inject_published_brief": false}
  }
}
```

这是配置片段，保留已配置的 Provider、ModelProfile、Sync 超时、分块、术语和风格设置。模型凭据继续使用现行安全存储／环境变量。缺少 `engine` 时可由配置的 `game_root` 自动识别 MV；无 MV 标记时保持 Ren'Py 行为。显式未知、空或非法值会拒绝执行。CLI doctor 解析不改写文件，GUI 选择目录时保存识别结果。MV 的 `game_root` 解析为受控目标内容根，`tl_subdir` 不参与 MV 路径解析；相对源、目标及窗口路径均相对于配置文件。原外壳目录下显式配置的相对 glossary／Macro 路径会保留原锚点。

Sync 风格文件可位于目标内容目录，或可识别为同一目标的游戏外壳／标准 `original/work` 项目根。自动定位 `www/` 后仍会加载这些既有文件；其他项目或无关目录中的文件继续拒绝加载，符号链接也按实际路径检查。

支持窗口文件必须由可信调查明确批准，工具不会把现场摘要自动当成兼容性批准。格式为：

- `schema_version`：整数 `1`。
- `material_sha256`：相对路径到真实 64 位十六进制 SHA-256 的对象，必须包含 `js/rpg_core.js`、`js/rpg_managers.js`、`js/rpg_objects.js`、`js/rpg_scenes.js`、`js/rpg_sprites.js`、`js/rpg_windows.js`、`js/plugins.js`，以及注册表中每个插件的 `js/plugins/<name>.js`，包括已禁用插件。
- `message_styles`：布尔值；只有在该窗口明确批准并启用 GALV_MessageStyles 时设为 `true`，仅开放 Adapter 已实现的数值 popup 语法。

未知核心／插件字节、缺失文件、MV/MZ 混用和结构变化会阻断。`include_files` / `include_prefixes` 只筛选本轮请求，使用内容根内的相对路径；覆盖审计和漂移检查仍扫描完整材料。目标中已有非空、结构通过且镜像一致的不同文本视为现译；空白、结构失败或选项镜像不一致仍进入待处理，不能据现译计数推断语义质量。

### MV 兼容性调查与待审阅清单（#756）

首次接入另一款 RPG Maker MV 游戏、或怀疑核心／插件材料变化时，先运行只读静态调查（纯静态读取，不执行游戏脚本、不修改游戏目录或既有批准文件、不调用付费服务）：

```powershell
python gemini_translate_batch.py mv-compatibility --game-root C:/Games/NewGame --output json
python gemini_translate_batch.py mv-compatibility --game-root C:/Games/NewGame --approved-window C:/TranslationProject/approved-window.json --previous-report C:/TranslationProject/prev/compatibility_report.json --export-dir C:/TranslationProject/compat-review --output json
```

省略 `--game-root` 时读取当前配置的 `rpgmaker_mv.source_root`（未配置则回退至目标内容根）和 `rpgmaker_mv.support_window_file`。该命令也可在 Ren'Py 或 `mv_setup_required` 配置下直接运行，用于首次接入排查。

调查范围与四类状态：

- 静态检查内容根、六个核心脚本（`js/rpg_*.js`）、`js/plugins.js` 注册表及全部已注册插件文件（**包含已禁用插件**，但禁用项仅作静态文件与注册核对，不代表运行时实际执行），同时核对 `data/CommonEvents.json` 与地图基线、未注册插件文件（仅供参考，不纳入支持窗口）。
- 记录每个文件的存在性、容器边界、大小、SHA-256、版本声明来源（文件头注释、`@version`、`Utils.RPGMAKER_NAME/VERSION`）、插件启用状态、登记顺序、启用顺序、参数计数与静态线索。核心或插件版本声明冲突（例如 6 核心文件头为 `1.6.2`、`Utils.RPGMAKER_VERSION` 为 `1.6.1`）时保持 `unknown` 并记录全部声明与来源——此类声明分歧不等同于 MV/MZ 混用，也不证明为官方原版或已批准版本。仅靠插件文件名含 `MZ` 不误判引擎，仅当存在 `js/rmmz_*.js` 或插件 `@target` 仅声明 `MZ`（不含 `MV`）时标为 MZ 混用／不支持。
- 除已知的 `GALV_MessageStyles` 数值 popup 子集外，其他插件影响范围一律标为 `unknown` 并提示人工复核。重复注册与仅大小写不同的插件名冲突（含禁用项）均判为 `unsupported`。
- 传入 `--previous-report` 时，额外对比启用插件顺序交换、登记顺序变化、启停状态切换及禁用项增删／编辑／文件摘要变化；仅传入 `--approved-window` 且 `js/plugins.js` 摘要变化而插件脚本未变时，同样显式提示 `plugins_registry.order_or_entry_changed`。
- 四类顶层状态：`verified`（已核对，与提供且有效的已批准窗口完全一致且无阻断；若存在版本声明冲突仍保留 warning）、`unknown`（未知，尚未提供已批准窗口或存在待核对项）、`material_changed`（材料已变更，列出内容变化、新增、移除、同 SHA-256 疑似改名与 `GALV_MessageStyles` 启用状态变化）、`unsupported`（不支持或阻断，含缺失核心／插件／注册表／数据基线、注册表不可解析、MV/MZ 混用、草稿被当作批准文件等）。`--strict-exit-codes` 下 `verified=0`、`unknown/material_changed=3`、`unsupported=4`。

待审阅导出与批准分离：

- `--export-dir` 必须独立于游戏／源／目标目录，且拒绝覆盖既有同名文件或已批准支持窗口。`--output-file` 同样拒绝写入游戏／源／目标目录树、配置文件（含默认 `translator_config.json`）与配置引用的 `support_window_file`。输出三份制品：`compatibility_report.json`（机器可读调查报告）、`support_window_draft.json`（待审阅草稿，`approval_status: "pending_review"`、`approved: false`、`may_be_used_as_support_window: false`）与 `compatibility_review.md`（人工核对清单）。
- **`compatibility_report.json` 与 `support_window_draft.json` 严禁直接充当 `support_window_file`**；配置读取、`MvProjectSetupDialog` 保存与 `doctor` 均会明确拒绝。人工或独立审阅完成后，须另存仅含 `schema_version: 1`、`material_sha256`、`message_styles` 的独立批准文件，再沿用既有 `coverage-status` → `coverage-review-import` → `doctor` 流程校验覆盖范围与写回资格。
- GUI「准备 MV 项目」对话框内置共用逻辑的「调查游戏兼容性（只读）」与「导出待审阅清单…」，不会把导出草稿自动填入批准文件输入框；`doctor` 在 `mv_setup_required` 与 `mv_narrative` 下均附带 `mv_compatibility` 摘要（含源非 `verified` 时补查目标副本），发现 `unsupported` 时统一返回 `blocked` / `engine.mv.compatibility_unsupported`。

### 精确位置范围（可选）

小样本只包含地图中的部分事件页或对白时，可在 CLI 配置或 GUI「设置 → 项目」的
「MV 精确位置范围文件」填写 `rpgmaker_mv.occurrence_scope_file`。路径相对于配置文件；
留空继续沿用文件筛选。独立清单必须来自原始源核对，格式如下（SHA-256 须换成实际值）：

```json
{
  "schema_version": 1,
  "source_files": {"data/Map001.json": "完整原始文件的64位SHA-256"},
  "occurrences": [
    {"file_rel_path": "data/Map001.json", "json_path": ["events", 1, "pages", 0, "list", 1, "parameters", 0], "source_sha256": "原始字符串UTF-8字节的64位SHA-256"}
  ]
}
```

可列主要 401 / 102 及已显式启用的显示字段位置，402 镜像由同一 Adapter 自动关联。重复、空清单、布尔下标、
未知／镜像位置、源文件或字串摘要不符及与文件筛选冲突均拒绝执行。清单字节摘要绑定
耐久计划；改动清单会使派发、检查和写回失效，GUI 旧检查结果也会失效。
该清单仅缩小请求，全部源／目标和核心／插件仍参加覆盖审计及漂移校验；样本外的
未知控制码或结构阻断仍会阻止执行，不能用清单隐藏问题。

### 章节、路线与说话者证据文件（可选）

为区分本地上下文、跨场景／跨幕检索证据与角色归属，可在 CLI 配置或 GUI「设置 → 项目」的
「MV 章节／说话者证据文件（可选）」填写 `rpgmaker_mv.context_metadata_file`。未配置或未覆盖的字段一律标记为
`unknown`；工具**严禁**仅凭地图编号（`Map001.json`）、事件编号、头像索引（`message_settings`）或弹窗气泡 ID（`\pop[N]`）推断时间线或说话者身份。

格式为 `schema_version: 1` 的 JSON（私有游戏映射须保留在仓库外）：

- `engine`: `"rpgmaker_mv"`；
- `source_files`: 相对路径到 64 位 SHA-256 摘要的映射（绑定当前原始材料，变更即失效）；
- `act_order`（可选）: 章节先后顺序数组（不含 `unknown`），用于标注跨幕命中为 `later_act` / `earlier_act`；未提供时跨幕仅标 `cross_act`；
- `entries`: 按 `occurrence_id` / `json_path` / `event_id`（可选 `page_index`、`command_index_range`）/ `common_event_id` 精确匹配，提供 `act`、`segment`、`route`、`content_role`、`speaker`（含 `speaker_id`、`name`、`role`）及必填 `evidence.source`（拒绝 `map_number_only`、`face_id_only`、`popup_id_only`、`bubble_id_only`、`heuristic_guess` 等仅凭启发式的来源）；
- `epistemic_guards`（可选）: 针对 `identity` / `relationship` / `outcome` 的提前剧透守卫词表，在 `check` 阶段按 `quality.mv.epistemic_leak` 输出 findings（默认 `warning`，可在项目质量策略 `rules.mv_epistemic_leak` 中提升为 `blocker`）。

检索与提示词约束：

- **本地排序与边界**：MV 本地 `CONTEXT BEFORE / BETWEEN / AFTER` 按 `json_path` 真实事件顺序排列，并在事件页、`act`、`route`、`segment` 边界停止，每条邻近行标注 `[LOCAL neighbor | role=... | speaker=... | act=... | segment=... | route=... | evidence=...]`。
- **菜单噪声隔离与可见文本去重**：逐条区分 `narrative` / `choice` / `menu` / `title` / `display`。纯菜单和标题分块跳过向量查询，仍正常翻译。混合分块保留剧情和剧情选项，检索时过滤 `menu`/`title` 噪声命中。原文索引排除与待译项可见文本相同的参考，保留可复用的双语历史。去重时只剥离展示控制码（`\C[n]`、`\I[n]`、`\pop[n]`、`\{`/`\}`、等待/速度码、`\ `），保留语义占位符（`\V[n]`、`\N[n]`、`\P[n]`、`\G`、`%N`、`\\`）及原始控制码文本。
- **保留跨幕检索与防剧透**：跨幕、后幕与跨路线命中保留在 `RELATED PROJECT CONTEXT` / `RETRIEVED MEMORY` 中并附带 `Provenance:` 与 `Boundary:` 提示；`check` 仅根据字符预算裁剪后保留的检索证据汇总 `mv_context_summary` 并执行 `quality.mv.epistemic_leak` 审计。

### 重复点击事件复用（可选）

在「设置 → 项目」开启「MV 复用同地图重复点击事件」，或在配置中设置
`rpgmaker_mv.reuse_duplicate_events=true`。默认关闭。先完成覆盖审阅并选定范围，再运行
`coverage-status`、`doctor` 和 `translate-preflight` 核对数量。切换后重新建任务。

工具仅在同一地图内比较整组事件页、条件、指令参数、控制码、注记和页序。仅事件编号、
自动编号名和坐标允许不同。复用限标有 `click_activate!` 的点击页，排除已知的动态引用、
自开关与未支持的指令。插件若按事件身份或坐标改变台词语境，应保持关闭。不同地图、不同条件
或仅原文相同的事件独立派发。部分选择只关联范围内同一偏移的位置，不向范围外写入。
若目标组已有不同内容，先核对差异，或关闭复用后独立处理。

开启后，`mv_event_reuse` 分列选中位置、待译位置、实际派发项、复用位置与冲突组。
例如 25 个等价区域各含一句与两个选项，共 75 个主要位置，只需派发 3 项，另有 50 个
402 镜像随选项写回。预检的 `pending_items` 按派发项计，doctor 的待译数按物理位置计。
`check` 报告本包有效代表和展开后有效、缺失位置。失败代表的成员仍缺失，不能按完成计。
计划的 `material_identity.event_reuse.members` 保存代表 ID 到成员 ID 的映射。Batch 与耐久 Sync
在检查时逐成员验证并生成双快照计划。拆包、补译与恢复沿用原绑定，材料变化须重新检查。
覆盖审阅、范围外缺口及原生复测要求不变。

### 系统术语与地图显示名（显式启用）

`rpgmaker_mv.display_fields` 默认为 `[]`，保持原叙事范围。可填写
`["system_terms", "map_display_name"]`，也可只启用其中一项；未知值、重复值和错误类型会拒绝。
CLI 读取该配置；GUI「设置 → 项目 → MV 附加显示字段」逐行填写相同标识。
两个入口使用同一字段规则，不按游戏名称、原文或数量推断范围。

| 配置值 | 允许的既有字符串叶子 | 保留边界 |
| --- | --- | --- |
| `system_terms` | `data/System.json` 的 `terms.basic[0..9]`、`terms.params[0..7]`、`terms.commands[0..19,21,22,24,25]`，以及 `terms.messages` 的固定 core 消费键 | 20 / 23 等保留或扩展索引、未知 message 键、其他 terms 成员、游戏标题、货币和类型名不开放 |
| `map_display_name` | `data/Map数字.json` 顶层 `displayName` | 不修改地图事件名、note、资源引用或 `MapInfos.json`；空显示名不填补，也不自动翻译编辑器名称回退 |

固定 messages 键为：`alwaysDash commandRemember bgmVolume bgsVolume meVolume seVolume possession
expTotal expNext saveMessage loadMessage file partyName emerge preemptive surprise escapeStart escapeFailure
victory defeat obtainExp obtainGold obtainItem levelUp obtainSkill useItem criticalToEnemy criticalToActor
actorDamage actorRecovery actorGain actorLoss actorDrain actorNoDamage actorNoHit enemyDamage enemyRecovery
enemyGain enemyLoss enemyDrain enemyNoDamage enemyNoHit evasion magicEvasion magicReflection counterAttack
substitute buffAdd debuffAdd buffRemove actionFailure`。
权威规则在[字段模块](../engine_adapters/rpgmaker_mv_fields.py)，对应
[MV TextManager](https://github.com/rpgtkoolmv/corescript/blob/master/js/rpg_managers/TextManager.js) 的消费路径；
这不是任意 core／插件版本兼容的证明，仍需原支持窗口。

启用系统术语要求 `System.json` 和 `terms` 对象存在。缺失的可选成员或 null 叶子保留，
已存在的所选容器／叶子类型不符会阻断。空字符串保持原样，不创建键或数组成员。
新增字段仍参加完整 inventory 和独立 raw-leaf audit，未开放的 System 内容仍显示为范围外。

若只翻译特定存读档词或地点名，继续使用 schema 1 occurrence 范围文件。例如位置可以是
`["terms", "messages", "saveMessage"]`、`["terms", "commands", 9]` 或 `["displayName"]`，
绑定各自完整源文件与原文字串摘要。`include_files` 可选择已启用的 `data/System.json`；
它与精确位置文件必须一致。没有精确位置文件时，启用组内全部非空字段都可能进入待译，
不要把它当作“只选择当前可见 UI”的自动判断。

显示字段的 `%1`、`%2` 等参数按
[MV format 规则](https://github.com/rpgtkoolmv/corescript/blob/master/js/rpg_core/JsExtensions.js)
保护：编号原拼写与次数不变，可随中文语序移动；缺失、重复或新增参数阻断。
已识别 core 控制码的大小写、参数与相对顺序不变，未知转义、物理换行和 popup 均拒绝。
模型只见绑定请求／词条／字段角色的保护标记；恢复后 Adapter 再检查一次。

Adapter 0.3.0 / locator 2 将字段策略、启用组、角色、源／目标、支持窗口、配置、范围及结果身份
纳入现有绑定。0.2 的任务和预览可留作查询，但旧检查或审阅不能在新版本下继续授权写回；
升级或修改字段选择后须重新导出覆盖材料、独立审阅并建新计划，不能编辑旧制品解除 stale。
先前翻译的显示字段须继续启用，关闭后它们与源的差异会被识别为范围外目标变化。

## 独立覆盖审阅

支持窗口审核与文本范围审核是两个独立输入。先导出覆盖材料：

```powershell
python gemini_translate_batch.py coverage-status --export-dir C:/TranslationProject/coverage
```

核对 `coverage_candidates.jsonl`、`coverage_report.json` 和 `coverage_review.md`，按 `coverage_review_template.json` 完成独立审阅。记录真实 reviewer 类型、身份、Agent 工具／模型（适用时）、时间及 findings，遵守模板 policy；不要把待填写模板改名当作批准。导入完成的记录：

```powershell
python gemini_translate_batch.py coverage-review-import --file C:/TranslationProject/review.json
python gemini_translate_batch.py doctor
python gemini_translate_batch.py translate-preflight --strategy sync
```

记录保存在目标内容根的 `translation_context/coverage_review.json`。缺失、pending、非法、过期、policy 不满足或存在未解决 findings 均阻止生成执行计划。缺失记录时 GUI 显示待覆盖核对并提供导出／导入入口，保留真实计数；底层读取错误留在完整详情。当前文本范围内审阅通过不会消除报告中其他 unsupported 范围，也不会使全游戏 coverage 变成 confirmed；GUI 仍在摘要中单列未支持候选，不计入待译数。doctor 的 `start_pending_sync` / `mv_scope_no_pending` 只描述当前已审阅文本范围；材料不可读时计数为未知。

## Gemini Batch

完成上述独立源／目标配置与覆盖审阅后，可使用现有 Batch 翻译链路。
主模型必须是支持 `gemini_batch` 的 Gemini 直连 ModelProfile；模型名称与执行方式分别选择。
DeepSeek 等同步 profile 不会因为项目开放 Batch 而获得 Gemini Batch 能力。

```powershell
python gemini_translate_batch.py translate-preflight --strategy gemini_batch --profile <GEMINI_PROFILE>
python gemini_translate_batch.py build --profile <GEMINI_PROFILE> --skip-prepare
python gemini_translate_batch.py submit <MANIFEST>
python gemini_translate_batch.py status <MANIFEST>
python gemini_translate_batch.py download <MANIFEST>
python gemini_translate_batch.py check <MANIFEST>
python gemini_translate_batch.py apply <MANIFEST>
```

`build` 从已审阅 MV occurrence 构造共享 TranslationPlan，冻结完整源／目标、核心／插件、
配置、范围与审阅身份；不会解析 `.rpy` 或运行 Ren'Py prepare。模型只见带保护标记的字段；
检查时恢复并验证控制码、显示字段参数与 102 / 402 镜像，写回使用同一 schema 2 JSON 计划和原子 writer。
`submit` 及上传后创建远端作业前均复查材料。结果／请求／质量策略或材料变化会使旧检查失效，
`--force` 不能跳过当前 `writeback_gate.decision=allow`、结构阻断或配置升级为 blocker 的质量规则。

失败项使用现有 `build-retry` → 提交／下载补译 → `merge-retry <PARENT> <RETRY>`，
合并后须重新检查父任务再应用。`split` 保留相同材料身份，按 part 顺序检查和应用；
前序包的 `mv_apply_receipt.json` 与目标 JSON 在同一事务中保存，后序包只接受这些已检查的精确输出。
写入后若 manifest／进度保存中断，再次应用会核验回执并恢复簿记；不会重复写 JSON。
不要删除前序包、回执或其请求／结果，也不要在多个派生包之间同时写回同一目标。

Macro、词表、原文索引与已审阅历史可用于 Batch。启用的历史／索引使用 **Batch** 的开关、
embedding 绑定和 store 路径；先显式准备，缺失／过期／不兼容时预检会说明，不会从当前中文目标自动入库。
例如 `bootstrap-source-index --strategy gemini_batch` 和 `bootstrap-rag --strategy gemini_batch`；
这些预建及非空库检索会请求 embedding Provider。翻译提交也会产生 Provider 请求。
Story Memory、Project Analysis 注入、Batch 关键词、修订和外部 Agent 工作包仍不支持 MV。
`apply --export-only` / `--export-dir` 的另目录导出仍限 Ren'Py；MV 已绑定独立目标副本，使用普通 `apply`。

## 同步关键词、原文索引与已审阅历史

三个预处理入口复用现有关键词及上下文核心。它们使用当前已审阅范围中的真实源 occurrence，
包含显式启用的显示字段；同文异处保留不同 occurrence ID 和类型化 JSON 路径，不伪造 `.rpy` 行号。
原始源、支持窗口、字段选择、范围或覆盖审阅变化后，先重新审计／审阅，再重建预处理。

```powershell
python gemini_translate_batch.py sync-keywords --limit 3 --output json
python gemini_translate_batch.py sync-keywords --resume <MANIFEST> --output json
python gemini_translate_batch.py review-keywords <MANIFEST> --output json
python gemini_translate_batch.py review-keywords <MANIFEST> --output-dir <OUTPUT_DIR> --output json
python gemini_translate_batch.py bootstrap-source-index --skip-prepare --output json
python gemini_translate_batch.py bootstrap-rag --skip-prepare --output json
```

对已保存的旧、新 MV 关键词包（`results.jsonl` 或中断后仅留存 `keyword_checkpoint/completed/` 的检查点），
可使用 `review-keywords <MANIFEST>` 执行只读离线证据复核。该命令零模型调用，不会修改原始
`manifest.json`、检查点、结果文件、`glossary.json` 或源包；同时区分去重前后的合格与隔离计数、
`retry_needed_chunks`（需重试块数与原因）以及 `whole_chunk_retry_requests`（历史整块重试请求数），
并在 JSONL/Markdown 报告中保留类型化 JSON 定位证据（旧式无引用 ID 候选保持 `source_item_ids=[]`，
文本推断定位单独记录在 `inferred_source_locations`）。`--output-dir` 必须独立于原任务包与 MV `source_root`，
且不会覆盖已有同名报告文件。

`sync-keywords` 每个响应返回后即保存检查点，停止后可通过 `--resume <MANIFEST>` 继续；
先恢复有效结果，只把缺失、失败和不完整块列入待补队列，进度分母只统计待补块。
每次显式续跑最多为不完整块新增一轮修复，并保留旧响应；修复中断时复用该轮已保存响应。
结果未知的中断请求须显式 `--retry-unknown` 才会重发。
恢复与实际发送前保留原文、目标、窗口、审阅、配置和适配器身份复核；
派发阶段复用完整事件审计，后续请求以完整字节校验代替重复事件提取；
导出前仍重新核对材料。

`sync-keywords` 使用冻结的 Sync keyword 阶段路由、Sync Macro 与本地词表，复用既有 prompt、
schema、候选去重、证据校验和四份 JSONL / Markdown 报告。候选的 `source_locations`、
概要的 `source_locations` / `evidence_locations` 指向实际文件与 JSON 路径。它只生成报告，
`check/apply` 拒绝关键词 manifest；要改词表，仍须显式使用
[`merge-keywords-to-glossary`](batch_workflows.md#关键词提取流程) 的审核与备份流程。
MV 关键词不运行 Ren'Py prepare，也不开放 `build-keywords` Batch 路线。

`bootstrap-source-index` 每个选中源位置建立一条 source-only 记录，绝不把目标中文存入原文索引。
`bootstrap-rag` 只读显式提供的已审阅双语 JSONL：可在 `rpgmaker_mv.reviewed_history_file`
填写路径（相对配置文件），或用 `--seed-jsonl <FILE>` 补充输入（相对当前目录）。
历史库还绑定解析后的配置语料路径，包括未选择语料的状态。切换或清空
`reviewed_history_file` 后，旧库会标为 stale，重新 bootstrap 前不再注入旧译文；
原文索引不因这项选择变化失效。显式 seed 输入继续独立按路径和摘要核验，
未配置语料时仍可用 `--seed-jsonl` 建库。缺少这项绑定的旧历史库须显式重新 bootstrap。
没有输入、文件缺失、仅有 pending/rejected 记录时返回 `prepared=false`，不会把目标中的现译、
UI／图片草稿、结构检查通过或 apply 成功推断为语义批准。apply 不会自动将 MV 现译加入历史库。

历史输入每行是独立 JSON 对象，下例仅示意待审阅材料，不能直接当作已批准输入：

```json
{"schema_version":1,"engine":"rpgmaker_mv","adapter_version":"0.3.0","support_window_digest":"<当前支持窗口摘要>","file_rel_path":"data/Map001.json","json_path":["events",1,"pages",0,"list",1,"parameters",0],"source":"Keep walking.","source_file_sha256":"<完整源文件SHA-256>","translation":"继续前行。","review":{"status":"pending","reviewed_at":"","reviewer":{"type":"human","id":""}}}
```

真正纳入历史库时，`review.status` 必须为 `approved`，记录实际审阅者的 `type=human|agent`、
非空 `id` 及带时区的 ISO `reviewed_at`；保留其他实际审阅信息也可。每条绑定当前 adapter、
支持窗口、完整源文件摘要、精确源文本与类型化路径，译文还须通过相同结构保护。
已批准但过期、越界、重复或结构不符的记录会拒绝 bootstrap；未批准记录只计数，不采用。
空输入文件可以明确生成 0 条的已准备库，与未配置、缺失和未准备分开报告。

两种库沿用 `JsonSourceIndexStore` / `JsonRagStore` 的文件格式、锁和原子替换，目录独立且不能
互相嵌套，也不能放入冻结原始源或目标 `data/`、`js/`。路径遵循 `context_storage`；
可用 `sync.source_index.store_dir` 与 `sync.rag.store_dir` 显式覆盖（相对目标内容根）；Batch 对应 `batch.source_index.store_dir` 与 `batch.rag.store_dir`。
只有 bootstrap 会建立或重建向量。源记录带 occurrence 身份、源摘要和路径；历史记录另带
独立 review 与输入摘要。默认 prune；`--no-prune` 留下的旧范围记录不会进入新范围检索。

两种 MV bootstrap 每批向量成功后都会刷新并保存独立进度文件；接口失败或任务停止后，
再次运行同一命令（GUI 再点预建）会核对项目、原始源、范围、Embedding 身份和历史输入，
恢复匹配的向量。损坏或未写完整的进度从最近有效批次继续；输入变化后
不会沿用不匹配的进度。`checkpointed_embeddings` 表示已保存的向量进度，
`resumed_embeddings` 表示本次从进度恢复的数量，计入 `reused_embeddings`。
暂存进度不能检索，`upserted` 仍表示最终入库数量；全部输入复核与入库完成后才返回
`prepared=true`，随后清理进度文件。升级前未保存到磁盘的向量无法补救。

原文索引和已审阅历史库的 Sync 与 Gemini Batch 预建都在派发前写入标记，收到响应后先保存向量字段和用量回执，
再校验响应并处理下一批。重跑会离线读取匹配的回执。若返回 `status=outcome_unknown`，说明有一批已派发但未保存响应。
确认可能重复计费后，用原来的输入、策略和向量设置重跑同一命令。原文索引追加
`--retry-unknown-source-index <CONFIRMATION_TOKEN>`，历史库追加
`--retry-unknown-rag <CONFIRMATION_TOKEN>`。令牌可从 JSON 的 `result.confirmation_token` 读取。
令牌仅允许重试原来的一批。若返回 `resume_required`，再运行普通预建继续其余批次。
修改输入、策略或向量设置后，请先用原配置处理待确认的请求。

已保存的响应未通过校验时，普通重跑仍会读取该回执。核对诊断并确认需要重新付费请求后，
可将结果中的 `receipt_name` 对应文件移出结果所示的 `store_dir`，再重跑。处理回执或待确认请求期间，对应库保持未准备。

失败结果在文本／JSON、索引 metadata 和 GUI 摘要中保留白名单诊断：`failure_stage`、
`exception_type`、异常类型原因链、可获取的 `http_status`／`provider_status`、失败批次范围、
请求尝试次数和耗时。调用栈只保留文件名、函数与行号；异常消息、正文、密钥及局部变量不落盘。
保存进度或完整索引的本地错误分别标记，不作为 Provider 错误。缺失状态和未分类原因仍为未知；
`retryable=false` 只描述自动重试策略，不表示再次预建必然失败。诊断落盘失败不会遮盖原始异常，
结果仍返回原始诊断并提示保留运行日志。

预建默认跟随保存的 `model_routing.defaults.execution_strategy`，旧 MV 配置缺省为 Sync；
CLI 可用 `--strategy sync` / `--strategy gemini_batch` 显式选择。先启用对应 `sync` / `batch`
的 `source_index.enabled` / `rag.enabled`，并遵循现有项目级开关。
Embedding 使用对应执行方式的绑定；v1 配置由该方式所用 ModelProfile 引用 embedding
profile，旧配置读取对应 `sync.rag` / `batch.rag` 的 embedding 字段。来源、模型、endpoint、维度与 document/query
task 身份必须兼容；修改身份需要显式重新 bootstrap，不会静默混用旧向量。
准备和非空库检索会调用 embedding Provider，`sync-keywords` 会调用生成 Provider。

耐久 Sync 通过相同 ContextAssembler 消费已准备的库，保留既有 top-k、相似度、单条字符与
Source Index 独立总预算，并把命中、诊断及最终 prompt 冻结进请求；恢复不重新检索旧请求。
在单次 Sync / Batch 计划准备期间，MV 会通过 plan 级只读 `MvPlanRetrievalSession` 共享已校验的
Source Index / 历史库视图和检索缓存，并在计划冻结前再次执行完整 SHA-256 与现场材料核验；
不同项目、运行、配置或并发会话互相隔离，准备中途出现源材料、范围、配置或索引文件变更会以
`SYNC_RUN_FRESHNESS_MISMATCH` 阻断，不把过期内容带入冻结请求。
`sync-start` 同样启用查询向量检查点恢复：中断后重跑可复用已保存查询，结果未知时须显式确认
`--retry-unknown-embedding <CONFIRMATION_TOKEN>`，已保存响应校验失败时可用新的 `--client-token`
重来；未结束的 MV 运行执行 `sync-resume` 时会从冻结请求恢复参考上下文，不再重载索引或重复调用
embedding。CLI 和 GUI 会分阶段报告 **加载索引 / 查询向量 / 检索上下文 / 冻结计划**（`loading` /
`querying` / `retrieving` / `freezing`）的进度、耗时与索引加载次数，并在 JSON 快照中输出
`result.plan_preparation`。可用离线原创合成基准核验冷启动与热检索：

```powershell
python scripts/benchmark_mv_source_index.py --records 23544 --groups 520 --dim 768 --baseline-groups 3
```

基准中的 `--baseline-groups` 只限制逐组重新加载索引的计时样本。计时结束后，工具会关闭 NumPy 加速，逐组复核全部检索结果的顺序、分数和文本。`scalar_matches` 显示一致的组数。大规模标量复核可能需要数分钟。

Macro 和词法 glossary 不依赖 embedding。禁用、缺失、过期、身份不兼容、失败、
真正的 0 条库及检索零命中分别报告；可选库不可用时降级为空上下文，不把它们显示为 ready。
`doctor` 和 `translate-preflight` 只读准备状态，不发翻译或 embedding 请求。
bootstrap 的 JSON `status` 与 `result.prepared` 描述实际结果；加 `--strict-exit-codes` 时，
ready 为 0，disabled／missing／stale／incompatible 为 3（需处理），failed 为 4（阻断）。
StoryMemory 与 Project Analysis 注入仍未接入 MV，开启会阻断，不能按 Ren'Py 扫描 JSON。

预处理输入也进入新任务材料身份；升级前的旧任务仍可查看，但缺少该身份的旧检查／计划
不能在新版下继续授权写回，应重建计划。该工程能力不表示任何真实游戏已经完成预处理或验收。

## 运行、恢复和写回

使用现有[耐久 Sync](sync_workflow.md)流程：

```powershell
python gemini_translate_batch.py sync-start
python gemini_translate_batch.py sync-status --run-id <RUN>
python gemini_translate_batch.py sync-resume <RUN>
python gemini_translate_batch.py check <RUN>
python gemini_translate_batch.py apply <RUN>
```

`sync-start` 会实际调用配置的 Provider，应在范围、模型和费用安排明确后执行。`doctor`、`translate-preflight` 和覆盖导出／导入不会调用翻译或 embedding Provider。任务 ID、剩余项、取消、派生、unknown Provider 结果与费用事实沿用既有耐久合同；unknown 不会因 resume 自动重发。

原文始终来自独立源，目标中文不会成为下一轮英文原文。每个 occurrence 独立，重复文本不合并；多行消息保持各字符串叶子的物理位置，一个选项同步修改 102 与对应 402。结构保护先隐藏控制 token，恢复后再由同一 Adapter 校验。

运行前和每次派发前重新校验材料。check 绑定完整源／目标、支持窗口、配置、审阅、结果与质量策略，只有匹配最近一次 `writeback_gate.decision=allow` 才能生成可用预览。apply 消费 schema 2 双快照，复用原子事务、当前目标 preimage 校验及失败／崩溃恢复；紧邻提交再检查现场，变化会拒绝或回滚。重复 apply 只容许与该次预览完全一致的已应用字节。`--force` 不能绕过这些条件。

## 更新与恢复

- **调整模型或推理强度**时，`sync-resume` 仍按严格校验拒绝续跑。对已进入终态的 MV 运行，可先执行 `sync-derive <RUN> --preview --profile <PROFILE_ID> --output json` 只读核对五层兼容状态、可复用冻结检索分块与已验收译文；确认无误后传入 `--reuse-accepted-on-model-change` 创建新运行，兼容分块直接恢复冻结检索参考（新增 embedding 为 0），其余条目以新配置派发，且原运行保持不变。MV `context_metadata_digest`、`reviewed_history_digest` 或源材料变化会按受影响范围失效，派生完成后仍须经过完整 `check -> apply` 写回门禁。
- **升级游戏**时，先保留旧原版、中文副本、存档与任务记录。用新版原版另建目标副本，重新核对核心和插件、导出并独立审阅覆盖材料，再建新任务。事件位置、配置、审阅或目标另有变化时也要重新核对并建计划。旧预览不能用于新材料。
- **任务中断**时，按原任务标识查询进度。Sync 按上节恢复，先核实结果未知的请求以免重复计费。Batch 用原 manifest 查询远端状态，已提交的作业继续下载、检查，缺项按 [Batch 补译流程](#gemini-batch)处理。
- **写回中断**时，保留原任务目录、预览和回执（如 `mv_apply_receipt.json`），按原任务恢复。若提示材料不匹配，停止写入并核对现场。需要回到写回前版本时，另存当前现场，从对应备份恢复完整副本和匹配的存档。运行制品含私有快照，仅保存在本地。

## GUI

1. 在「项目与环境」点击「指定本地目录…」（或在「设置 → 项目列表」切换后返回「项目与环境」）选择独立目标内容目录，通过「准备 MV 项目」或在「设置 → 项目」填写 `rpgmaker_mv`、原始源目录和支持窗口文件。需要时在「设置 → 项目」填写「MV 附加显示字段」与精确位置文件，再保存。
2. 在「项目与环境」使用「导出覆盖材料」，完成独立审阅后用「导入核对结果」导入，再运行环境检查。
3. 需要历史时，在「设置 → 项目 → MV 已审阅双语历史文件」选择上述独立审阅 JSONL。
   在「上下文库」启用所需层，使用「初始化记忆库」「初始化原文索引」调用同一 bootstrap，
   按实际状态确认是否准备完成；「关键词 / 术语 → 同步」生成候选与概要报告。
4. 进入「翻译」，选择可用主模型与「同步」或「Gemini Batch」再启动；预检、运行、继续、检查和应用均调用上述 CLI 合同。

上下文库的状态和预建跟随模型设置中保存的默认执行方式；翻译页临时选择其他方式不会迁移或重建向量库。GUI 标明库的执行范围，诊断命令提供两种策略的预建参考。

项目／配置／材料／模型／库制品／任务代次变化会使相应旧状态回调失效。GUI 不会重新实现 MV 翻译语义。外部 Agent 工作包、旧 `gemini_translate.py` 同步入口、修订和 Ren'Py prepare 当前不支持 MV，会在准备／付费派发前拒绝；不支持的 GUI 模式不能启动。
