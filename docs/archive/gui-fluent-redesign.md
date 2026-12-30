# GUI Fluent Design 外观改造方案

> 归档于 2026-12-30：P0–P4 及后续 Fluent 2 批次已实现并合入主干；保留原设计与基线记录。现行操作见[GUI 工作台](../gui_workbench.md)，当前工作见[计划索引](../plans/README.md)。

状态：**P0（#608）、P1（#610）、P2（#614/#615/#619）、P3（#638）与 P4（P4a 跟随系统强调色 #639、P4b 页面进入动效 #640、P4c Windows 11 Mica 背景）已全部实现**。日期：2026-11-26（2026-12-03 P4c 更新）。
盘点基线：`d7727a9` → `main@526fbaf`（PySide6 6.11.1；[样式模板](../../gui_qt/resources/app_template.qss)约 1600 行，[主题 token](../../gui_qt/appearance/theme_tokens.py)每套约 170 个）。
现行操作仍以 [GUI 工作台](../gui_workbench.md)为准；本方案只约定外观改造的范围、顺序和合同。

## 0. 已定决策

| 议题 | 决定 |
| --- | --- |
| 实施路线 | 在现有 QSS 模板和 token 体系上改成 Fluent 风格（以下称“路线 A”）；不引入第三方 Fluent 控件库 |
| 旧 Slate 配色 | **直接替换**，不保留为可选风格，不新增配置项 |
| 强调色 | **默认固定使用 Windows 默认蓝，并在 P4a 新增可选配置 `gui.accent`（`default` / `system`）支持跟随系统强调色** |
| 字体 | **保留**用户已安装的推荐字体（HarmonyOS Sans SC 优先），只调整其后的回退字体栈 |
| 亮色主题下的日志区 | **保留深色控制台**，改为中性深灰 |
| 开工 | 暂不开工；启动时从 P0 开始，每阶段一个独立 PR |

## 1. 目标与边界

应用壳已有左侧导航（`MainWindow._populate_shell_nav` 中的 `shell_nav`，分“工作流 / 翻译资产 / 系统”三组），
也已有按 `tone` 区分的页面横幅（`task_page_notice`）。因此本方案是**把现有结构改成 Fluent 风格**，不是新建导航或提示结构。

**目标**

- 视觉语言从现在的 Tailwind Slate 后台风换成 Windows 11 的 Fluent 2：中性灰分层、Windows 默认蓝强调色、4px 和 8px 两档圆角、Semibold 字重、细描边。
- 在 Windows 上接近原生应用观感；macOS 和 Linux 上依然一致、可用。

**不做**

- 不引入 `PySide6-Fluent-Widgets`：免费版为 GPLv3，与本仓库的 MIT 分发冲突。
- 不使用 Segoe Fluent Icons 字体：仅 Windows 11 自带，且不允许再分发。
- 不改信息架构、翻译语义或 CLI 行为；不改 Batch `check -> apply` 写回合约，只改其**呈现方式**。
- P0 至 P3 不新增配置项，不新增 Python 依赖。

**原则**

1. **可访问性优先于规范。** Fluent 的 tertiary 和 disabled 文字对比度低于 4.5:1，而本仓库已有[对比度测试](../../tests/gui/application/test_gui_diagnostics_accessibility.py)。这两类颜色保留不低于 4.5:1 的项目值。
2. **token 一律用不透明 hex。** Fluent 的许多颜色是半透明叠加色，先合成到对应底色上再写成实色。原因：[主题表面探针](../../tests/support/gui_theme_surface_probe.py)用 `QColor(token).name()` 逐像素比对，`rgba()` 不能参与比对。
3. **token 键名尽量不变**，只换值；新增 token 遵循 `theme_tokens.py` 头部的命名约定。这样大部分像素测试可原样通过。
4. **紧凑密度。** 这是信息密集的工具：正文保持 13px（Fluent 标准为 14px），控件高度用 32px。

## 2. 阶段总览

```mermaid
flowchart LR
    P0["P0 地基：清理硬编码颜色<br/>（外观不变）"] --> P1["P1 Fluent token<br/>颜色/字体/圆角"]
    P1 --> P2["P2 应用壳与导航<br/>NavigationView 风格 + 图标"]
    P1 --> P3["P3 反馈组件<br/>InfoBar / 写回状态 / Flyout"]
    P2 --> P4["P4 可选探索<br/>系统强调色 / Mica / 动效"]
    P3 --> P4
```

| 阶段 | 规模 | 外观变化 | 主要风险 |
| --- | --- | --- | --- |
| P0 地基 | M（1–2 个 PR） | 无 | 自绘控件改为读取 token 后，主题切换时刷新可能遗漏 |
| P1 Token | M（1 个 PR） | 大 | 控件高度、圆角变化触发响应式布局测试 |
| P2 壳与导航 | M（1–2 个 PR） | 中 | 导航委托绘制与快捷键、焦点行为（#299） |
| P3 反馈组件 | M（2 个 PR） | 中 | 写回状态只能改呈现，不能改判定 |
| P4 探索 | 视结果 | 小 | 涉及平台 API；跟随强调色需新增配置项 |

## 3. P0：地基（外观不变，先把颜色收拢到 token）

基线时 `gui_qt` 中除 `theme_tokens.py` 外还有 **96 处 `#rrggbb` 硬编码颜色，另有 1 处命名色 `QColor("gray")`**。不先清掉，换完主题后会残留一批 Tailwind 色或固定灰。

| 位置 | 现状 | 处理 |
| --- | --- | --- |
| [app.py](../../gui_qt/app.py) `MainWindow._split_status_row_colors` 与当前行高亮 | 拆分状态表两套颜色表（44 处）及当前行高亮（约 L5962–5963，4 处：`#27272a`／`#e4e4e7`／`#ffffff`／`#0f172a`），共 48 处 | 状态色映射到现有 `badge_*`（applied／checked_safe → success；checked_warn／running → warning；checked_block／failed → danger；downloaded／submitted／succeeded → info；unsubmitted → neutral）；当前行高亮改读中性选中底色与 `fg_primary` token |
| [wizard_timeline.py](../../gui_qt/widgets/wizard_timeline.py) | 22 处，自行根据调色板判断深浅色 | 改为读取当前生效主题的 token，不再自行检测 |
| [log_highlighter.py](../../gui_qt/widgets/log_highlighter.py) | 10 处 | 新增 `log_*` token（info／warn／error／success／path／muted） |
| [toast_widget.py](../../gui_qt/widgets/toast_widget.py) | 3 组颜色（6 处），并自行检测深浅色 | 使用 `badge_*` 和 `bg_elevated` |
| [workspace_setup_dialog.py](../../gui_qt/dialogs/workspace_setup_dialog.py)、[game_ingest_dialog.py](../../gui_qt/dialogs/game_ingest_dialog.py) | `setStyleSheet("color: #b91c1c;")`（共 3 处） | 改为设置 objectName 或 `tone` 属性，颜色交给 QSS |
| [empty_state.py](../../gui_qt/widgets/empty_state.py) | 内联 `setStyleSheet` | 移入 QSS |
| project_analysis_review_dialog／keyword_merge_dialog／games_registry_panel／[quality_findings_dialog.py](../../gui_qt/dialogs/quality_findings_dialog.py) | 共 7 处 `#rrggbb`，另含 1 处 `QColor("gray")` | `#rrggbb` 逐个改为读取 token；`QColor("gray")` 改为读取 `fg_muted` token |

**配套改动**

- 在 [theme.py](../../gui_qt/appearance/theme.py) 记录当前生效主题，并提供 `current_theme_tokens()` 供自绘控件读取。`MainWindow._apply_theme()` 目前只刷新图标、日志高亮和拆分状态表，要把时间线、toast 和空状态组件也加入刷新。
- 新增**防回退测试**：`gui_qt/**/*.py` 中除 `theme_tokens.py` 外，不允许再出现 `#rrggbb` 字面量，也不允许出现硬编码命名色 `QColor("...")` 字面量（`"transparent"` 等无色占位除外）。
- 新增 **token 合约测试**：亮色与暗色键集合一致；被像素测试用到的 token 必须是不透明 hex；关键文字与底色组合（正文、muted、按钮文字、各 badge）对比度不低于 4.5:1。
- 把 QSS 文件头的 “Slate Design System” 注释改为中性描述。

## 4. P1：Fluent token（颜色、字体、圆角）

### 4.1 核心 token 对照

取值依据 WinUI 3 主题资源，半透明色已合成到对应底色。**加粗**的是为满足可访问性或项目需要而偏离规范的值。
强调色固定为 Windows 默认蓝的 Fluent 取值。

| token | 当前亮色 | Fluent 亮色 | 当前暗色 | Fluent 暗色 | Fluent 来源 |
| --- | --- | --- | --- | --- | --- |
| `bg_window` | #f8fafc | #F3F3F3 | #0b0f19 | #202020 | SolidBackgroundFillColorBase |
| `bg_surface_alt`（侧栏） | #f8fafc | #F3F3F3 | #0b0f19 | #202020 | 导航窗格与窗口底色融为一体 |
| `bg_surface`（内容层） | #ffffff | #F9F9F9 | #111827 | #272727 | LayerFillColorDefault |
| `bg_card`／`bg_elevated` | #ffffff | #FFFFFF | #161e2e | #2B2B2B | CardBackgroundFillColorDefault |
| `border_card` | #e2e8f0 | #E5E5E5 | #1f2937 | #1D1D1D | CardStrokeColorDefault |
| `bg_input` | #ffffff | #FBFBFB | #0b0f19 | #2D2D2D | ControlFillColorDefault |
| `bg_input_focus` | #fdfdfd | #FFFFFF | #090d16 | #1F1F1F | ControlFillColorInputActive |
| `bg_disabled` | #f1f5f9 | #F5F5F5 | #111827 | #2A2A2A | ControlFillColorDisabled |
| `border_default` | #cbd5e1 | #E5E5E5 | #1f2937 | #303030 | ControlStrokeColorDefault |
| `fg_primary` | #0f172a | #1A1A1A | #f3f4f6 | #FFFFFF | TextFillColorPrimary |
| `fg_secondary` | #475569 | #5D5D5D | #d1d5db | #CFCFCF | TextFillColorSecondary |
| `fg_muted` | #64748b | **#6B6B6B** | #9ca3af | #9E9E9E | Tertiary 为 #8B8B8B，对比度不足，加深 |
| `fg_disabled` | #64748b | **#6B6B6B** | #9ca3af | **#9A9A9A** | Disabled 规范值约 2.5:1，保留不低于 4.5:1 |
| `accent_primary` | #2563eb | #005FB8 | #60a5fa | #60CDFF | AccentFillColorDefault（Windows 默认蓝） |
| `gradient_primary_hover_*` | #1d4ed8 | #196EBE | #2563eb | #5ABCE9 | 强调色 90% 不透明度 |
| `gradient_primary_pressed_*` | #1e40af | **#286EB3** | #1d4ed8 | #55ACD4 | 原 80% 合成色 `#327EC5` 与白字对比度仅 4.26:1，加深至 `#286EB3`（5.29:1）以满足 ≥ 4.5:1 |
| `fg_on_accent` | #ffffff | #FFFFFF | #ffffff | **#000000** | TextOnAccentFillColorPrimary（暗色下仅用于强调色底，不与 Danger／Success 按钮或主按钮焦点框共用） |
| `accent_header` | #1e3a8a | #003E92 | #38bdf8 | #99EBFF | AccentTextFillColorPrimary |
| `badge_success_fg／bg` | #065f46／绿 8% | #0F7B0F／#DFF6DD | #34d399／绿 12% | #6CCB5F／#393D1B | SystemFillColorSuccess(+Background) |
| `badge_warning_fg／bg` | #92400e／琥珀 8% | #9D5D00／#FFF4CE | #fbbf24／琥珀 12% | #FCE100／#433519 | SystemFillColorCaution |
| `badge_danger_fg／bg` | #991b1b／红 8% | #C42B1C／#FDE7E9 | #f87171／红 12% | #FF99A4／#442726 | SystemFillColorCritical |
| `badge_info_fg／bg` | #1e40af／蓝 8% | #005FB8／**#EAF2FA** | #60a5fa／蓝 12% | #60CDFF／**#213240** | Fluent 用中性底色加图标区分；状态胶囊没有图标，改用浅强调色 |
| `gradient_danger_*` | #dc2626 | #C42B1C | #dc2626 | #C42B1C | Critical 实色；QSS（L1234）须从 `fg_on_accent` 改用 `fg_on_semantic`（白字），避免暗色黑字对比度仅 3.71:1 |
| `gradient_success_*`（写回） | #059669 | #0F7B0F | #059669 | #0F7B0F | Success 实色；QSS（L1541）须从 `fg_on_accent` 改用 `fg_on_semantic`（白字），避免暗色黑字对比度仅 3.86:1 |
| `bg_table_selected_solid` | #dbeafe | #E5F0FA | #312e81 | #364B55 | 强调色约 12–20% 叠加 |
| `bg_log` | #0f172a | **#1C1C1C** | #030712 | #1C1C1C | 两套主题都保留深色控制台，改为中性深灰 |

其余 token 按以下规则推导：

- 次要按钮和默认按钮使用 ControlFill 系列；
- 悬停和按下使用 SubtleFill（亮色 #F0F0F0／#EBEBEB，暗色 #323232／#2A2A2A）；
- 表头使用 `bg_surface` 加 `fg_secondary`；
- 分隔线使用 DividerStroke（亮色 #EBEBEB，暗色 #333333）。
- `app_template.qss` L1170 主按钮 `:focus` 边框目前复用 `${fg_on_accent}`，P1 改暗色 `fg_on_accent` 时须同步切到 `focus_stroke_outer`。

### 4.2 新增 token（Fluent 特有细节）

| token | 亮色 | 暗色 | 用途 |
| --- | --- | --- | --- |
| `fg_on_semantic` | #FFFFFF | #FFFFFF | Danger / Success 实色按钮文字（独立于 `fg_on_accent`，避免暗色下随强调色变黑字） |
| `border_control_bottom` | #CCCCCC | #3A3A3A | 按钮底边略深，模拟 Fluent 的立体描边 |
| `border_input_bottom` | #868686 | #9A9A9A | 输入框底边使用强描边，同时满足非文本 3:1 对比度 |
| `bg_subtle_hover`／`bg_subtle_pressed` | #F0F0F0／#EBEBEB | #323232／#2A2A2A | 导航项、透明按钮 |
| `nav_indicator` | 同强调色 | 同强调色 | 导航选中指示条 |
| `focus_stroke_outer` | #1A1A1A | #FFFFFF | 按钮键盘焦点框（Fluent 双层焦点框只取外层） |

### 4.3 字体

- **字体栈**：用户已安装的推荐字体 HarmonyOS Sans SC（保留优先） → `"Segoe UI Variable Text"` → `"Segoe UI"` → `"Microsoft YaHei UI"` → sans-serif。修改 [font_helpers.py](../../gui_qt/appearance/font_helpers.py) 的 `build_font_stylesheet` 和 QSS 中 `QWidget` 的默认字体。等宽字体保持不变。
- **字号阶梯**（紧凑版）：Caption 12／Body 13／Body Strong 13 Semibold／区块标题 14 Semibold／页标题 20 Semibold。
- **字重**：QSS 中的 `font-weight: 700` 统一改为 600（Fluent 不用 Bold）。

### 4.4 圆角与尺寸

| 元素 | 基线 | Fluent |
| --- | --- | --- |
| 按钮、输入框、下拉框、导航项、表格行内按钮、InfoBar、卡片／GroupBox | 6–10px 混用（8px 共 22 处） | **4px**（ControlCornerRadius） |
| 对话框、下拉弹层、toast／flyout | 8–12px | **8px**（OverlayCornerRadius） |
| 状态胶囊 | 胶囊形 | 保持胶囊形（对应 InfoBadge） |
| 控件高度 | 不统一 | 标准 32px；表格行内按钮 24px（compact） |
| 间距 | 不统一 | 4px 栅格：页边距 24、卡片内边距 16、卡片间距 8 |

### 4.5 标题栏跟随主题

在 `apply_theme()` 中调用 `app.styleHints().setColorScheme(...)`（Qt 6.8+ 提供）。主题设为深色或浅色时，Windows 原生标题栏随之变化；设为跟随系统时传 `Qt.ColorScheme.Unknown`。

> [!WARNING]
> `setColorScheme` 会触发 `colorSchemeChanged`，进而调用 `_on_system_color_scheme_changed` 和 `_apply_theme`。
> 需要加防重入保护并补测试，避免循环刷新；另需在 Windows 10 上验证。
> 同时，GUI 测试 `tearDown` 及切换主题的辅助函数须将 `app.styleHints().setColorScheme(...)` 重置回 `Qt.ColorScheme.Unknown`（或恢复原值），避免污染后续用例的 `system_prefers_dark()` 判断。

## 5. P2：应用壳与导航

- **`shell_nav` 改成 NavigationView 风格**：
  - 导航项 4px 圆角，悬停使用 `bg_subtle_hover`；
  - 选中项为 subtle 底色加左侧 **3×16px 圆角强调色指示条**。QSS 画不出短的圆角条，需要为 `shell_nav` 写一个轻量的 `QStyledItemDelegate`；
  - 分组标题使用 Caption 12 Semibold 加 `fg_secondary`；
  - 必须保持现有行为：`NoFocus`、Ctrl+1..7 切换、窗口级上下键切换（#299），以及任务运行时锁定导航。
- **导航图标**：每个路由配一个 20px Regular 图标。
- **替换图标集**：将原有 Tabler SVG 替换为 **Fluent UI System Icons**（Microsoft 官方，MIT 许可），并随库保留 [Fluent UI 图标目录及 LICENSE](../../gui_qt/resources/icons/fluent/LICENSE)。
  - 入库时把 `fill="#212121"` 统一预处理成 `currentColor`，这样 [icon_provider.py](../../gui_qt/appearance/icon_provider.py) 的着色逻辑无需改动；
  - 保持逻辑名不变（例如 `player-play` 在内部映射到 `play_20_regular`），调用方零改动。
- **页头 `page_header`**：标题 20px Semibold；面包屑 12px `fg_secondary`；任务状态胶囊和“运行日志”按钮改用 Fluent subtle 按钮样式。
- **侧栏折叠（P2 补充）**：侧栏顶部设置 Fluent `Navigation` 切换按钮（`Ctrl+B`），支持 `224px` 展开 ↔ `56px` 紧凑图标栏（保留 20px 图标、`3×16px` 指示条与 Tooltip，分组标题收为细分割线）；窗口 `< 1008px` 自动收起，手动切换后以用户选择为准。

## 6. P3：反馈组件

### 6.1 InfoBar

把 `task_page_notice`（QLabel 加 `tone` 属性，在 [task_controls.py](../../gui_qt/workbench/task_controls.py) 中创建）升级为 `gui_qt/widgets/info_bar.py`（基于 `QFrame` 的复合控件）：

- 组成：严重级别图标、标题、正文、可选操作按钮和可选关闭按钮；
- 严重级别：沿用 info／warning／danger，新增 success；
- **保留 objectName 和 `tone` 属性**：同步将 `app_template.qss` L423–443 的 `QLabel#task_page_notice[tone=...]` 选择器改为 `#task_page_notice[tone=...]`（或 `QFrame#task_page_notice[tone=...]`），并保留 `.text()`／`.setText()` 兼容接口或同步迁移 `findChild(QLabel, "task_page_notice")` 调用方与测试；
- 文案统一放入 [user_copy.py](../../gui_qt/user_copy.py)。

### 6.2 写回检查结果的呈现（只改呈现）

| 最近一次检查结果 | InfoBar | 写回按钮 |
| --- | --- | --- |
| `writeback_gate.decision=allow`，无质量报警 | success：“检查通过，可以写回” | 可用（逻辑不变） |
| allow，但有质量报警（`quality_gate`） | warning：列出报警数量和查看入口 | 可用（质量报警默认不阻止写回） |
| 项目配置把某条规则提升为 blocker，或 stale／源快照不符／结构阻断 | error：说明原因，并提示重新检查 | 禁用（逻辑不变） |

> [!IMPORTANT]
> InfoBar 只**读取**现有判定结果，不新增也不放宽任何写回条件，`apply --force` 的语义也不受影响。
> 写回按钮现有的启用／禁用测试保持原样，作为回归保护。

### 6.3 Toast 改为 Fluent flyout

- 卡片底色、8px 圆角、1px 描边，阴影使用 `QGraphicsDropShadowEffect`；
- 严重级别图标着色，颜色全部取自 token；
- `show_toast()` 接口不变。

### 6.4 其他

- [wizard_timeline.py](../../gui_qt/widgets/wizard_timeline.py)：按 Fluent 重新配色（进行中用强调色，完成用 success，失败用 critical）。
- 进度条：Fluent ProgressBar 风格，4px 轨道加强调色填充；复用 [GUI 进度展示统一方案](gui-progress-unification.md)中已共享的进度样式 token。

## 7. P4：可选探索

| 项 | 状态与说明 | 额外代价 |
| --- | --- | --- |
| 跟随系统强调色（P4a） | **已实现（#639）。** 通过 `gui.accent`（`default` / `system`）与 `derive_accent_tokens` 从 `QPalette.ColorRole.Accent`（Qt 6.6+，三端通用）动态推导整套强调色并保证 WCAG 对比度 | 已同步 `translator_config.example.json`、runtime reader、`settings_schema.py`、外观设置页、文档与回归测试 |
| Mica 背景（P4c） | **已实现。** 通过 `gui.backdrop`（`default` / `mica`）与 [backdrop.py](../../gui_qt/appearance/backdrop.py) 在 Windows 11 桌面启用 `DWMWA_SYSTEMBACKDROP_TYPE`（`DWMSBT_MAINWINDOW` / 22000 回退 `DWMWA_MICA_EFFECT`），仅将窗口/侧栏/页头外壳设为透明，保持内容区与所有像素探针完全不透明，非 Windows 11 自动无操作回退 | 已同步 `translator_config.example.json`、`settings_schema.py`、外观设置页（`窗口背景`）、文档与回归测试 |
| 页面进入动效（P4b） | **已实现。** [motion.py](../../gui_qt/appearance/motion.py) 提供 `PageTransitionController`（180ms `OutCubic` 淡入 + 12px 上移，完成后自动卸载 `QGraphicsEffect`），覆盖一级导航与设置分类切换并尊重各端减少动效设置 | 已做离屏切页性能对比与单测回归；不修改 `MainWindow` 冷启动懒加载行为 |

## 8. 测试、文档与验证

**会受影响的测试**

| 测试 | 影响 |
| --- | --- |
| [主题表面探针](../../tests/support/gui_theme_surface_probe.py) | 断言基于 token，换值后应原样通过。它要求列表／表格获得焦点时顶边为 `accent_primary`，**保留这一约定**；Fluent 焦点框只用于按钮 |
| [诊断可访问性测试](../../tests/gui/application/test_gui_diagnostics_accessibility.py) | 禁用文字对比度不低于 4.5:1，已在 token 中保证 |
| `tests/gui/widgets/test_gui_toast_widget.py`、`tests/gui/widgets/test_gui_responsive_layout.py` | P1、P3 可能需要调整 |
| `tests/gui/workbench/test_gui_task_pages.py`、`tests/gui/settings/test_gui_settings_layout.py` | P3 中 InfoBar 结构变化时调整 |
| `tests/gui/appearance/` | P0 补充 token 合约与防回退测试 |

**每个阶段的门禁**

```powershell
python -m unittest discover -s tests/gui/appearance -t .
python -B tests/run_gui_tests.py -q
python scripts/run_quality_gates.py all
git diff --check
```

**视觉对比**：每个阶段用 offscreen 渲染 MainWindow 各页面（960×640、1280×800、1600×900，亮色和暗色各一套），截图放进 PR 描述做前后对比。这只是补充手段，不能替代自动化测试。

**文档同步（已完成）**

- [GUI 工作台](../gui_workbench.md)和 [GUI 快速开始](../quickstart_gui.md)：已更新导航用语并补充 Fluent 2 界面截图（[docs/images/gui/](../images/gui/workbench_light.png)）；
- 新图标集的 LICENSE：[Fluent UI Icons LICENSE](../../gui_qt/resources/icons/fluent/LICENSE)；
- QSS 文件头注释：已标记为 Fluent 2 Token 模板；
- 各阶段状态和[当前工作索引](../plans/README.md)已随 P0–P4 合并同步更新。
