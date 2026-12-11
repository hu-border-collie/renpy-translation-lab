"""Localize the built-in UI of the stock SugarCube 2.37.3 Twine 2 runtime."""

from hashlib import sha256
import json
import re

from quality_review.generation_target import SCHINESE, canonicalize_generation_target

from .sugarcube_markup import read_story

# From the v2.37.3 official Twine 2 release's format.js source template.
# The runtime and its table are checked independently so a previously localized
# export can be rendered again without changing any bytes.
_RUNTIME_SHA256 = "d8d019e401cea5558f6be2acad16ae203c36527dc6ca7437ea3fbe9006c227d4"
_ENGLISH_TABLE_SHA256 = "3b07544179330e324d7cf1c536655754f80c3a53c18eac0fd0cb737101239b62"
_TABLE_PREFIX = ",l10nStrings="
_TABLE_SUFFIX = ",Config=("
# Twine fills this string literal when it publishes the story.
_STORY_NAME = re.compile(r'(?<=_name=generateName\()"(?:[^"\\\r\n]|\\[^\r\n])*"(?=\),_id=function\(name\))')

_SIMPLIFIED_CHINESE = {
    "textAbort": "中止",
    "textAborting": "正在中止",
    "textCancel": "取消",
    "textClear": "清空",
    "textClose": "关闭",
    "textDelete": "删除",
    "textExport": "导出",
    "textIdentity": "游戏",
    "textImport": "导入",
    "textLoad": "读档",
    "textOff": "关闭",
    "textOk": "确定",
    "textOn": "开启",
    "textSave": "存档",
    "textTurn": "回合",
    "errorNonexistentPassage": "段落“{passage}”不存在",
    "warningNoStorage": "所有可用的存储接口均不可用。可能是浏览器禁用了第三方 Cookie，影响了网页存储，也可能是启用了隐私浏览。",
    "warningNoWebStorage": "网页存储接口不可用，{textIdentity}正在受限模式下运行。你可以继续，但部分功能可能无法正常使用。",
    "warningDegraded": "当前环境缺少{textIdentity}所需的部分功能，已进入受限模式。你可以继续，但部分功能可能无法正常使用。",
    "warningNoSaves": "当前环境缺少存档所需的功能，本次会话已禁用存档。",
    "saveErrorDisallowed": "当前无法存档。",
    "saveErrorDecodeFail": "无法解码存档，文件可能已损坏",
    "saveErrorDiskLoadFail": "无法从文件读取存档",
    "saveErrorIdMismatch": "此存档来自其他{textIdentity}",
    "saveErrorInvalidData": "存档缺少必要数据，文件可能已损坏",
    "saveErrorLoadTooEarly": "当前阶段尚无法读档",
    "saveErrorNonexistent": "存档不存在",
    "uiBarLabelToggle": "展开或收起侧栏",
    "uiBarLabelBackward": "在{textIdentity}历史中后退",
    "uiBarLabelForward": "在{textIdentity}历史中前进",
    "uiBarLabelJumpto": "跳到{textIdentity}历史中的指定位置",
    "alertTitle": "提示",
    "restartTitle": "重新开始",
    "restartMesgPrompt": "所有未保存的进度都会丢失。确定要重新开始吗？",
    "continueTitle": "继续",
    "savesTitle": "存档",
    "savesHeaderBrowser": "浏览器存档",
    "savesHeaderDisk": "本地文件存档",
    "savesLabelBrowserClear": "清空所有浏览器存档",
    "savesLabelBrowserExport": "将浏览器存档导出为存档包",
    "savesLabelBrowserImport": "从存档包导入浏览器存档",
    "savesLabelDiskLoad": "从本地文件读档",
    "savesLabelDiskSave": "保存到本地文件",
    "savesTextBrowserAuto": "自动存档",
    "savesTextBrowserSlot": "存档槽",
    "savesTextNoDate": "日期未知",
    "settingsTitle": "设置",
    "settingsTextReset": "恢复默认设置",
    "errorViewTitle": "错误",
    "errorViewLabelToggle": "展开或收起错误面板",
    "debugBarLabelToggle": "展开或收起调试栏",
    "debugBarLabelViewsToggle": "切换调试视图",
    "debugBarLabelWatchAdd": "添加监视项",
    "debugBarLabelWatchAll": "监视全部变量",
    "debugBarLabelWatchClear": "清空监视项",
    "debugBarLabelWatchDelete": "删除监视项",
    "debugBarLabelWatchPlaceholder": "变量名",
    "debugBarLabelPassagePlaceholder": "段落名",
    "debugBarLabelPassagePlay": "进入段落",
    "debugBarLabelWatchToggle": "展开或收起监视面板",
    "debugBarMesgNoWatches": "尚无监视项",
    "debugBarTextAdd": "添加",
    "debugBarTextPassage": "段落",
    "debugBarTextViews": "视图",
    "debugBarTextWatch": "监视",
    "macroBackText": "后退",
    "macroReturnText": "返回",
    "autoloadTitle": "自动读档",
    "autoloadMesgPrompt": "发现自动存档。要读取自动存档还是从头开始？",
    "autoloadTextCancel": "从头开始",
    "autoloadTextOk": "读取自动存档",
    "jumptoTitle": "跳转",
    "jumptoMesgUnavailable": "目前没有可跳转的位置……",
    "shareTitle": "分享",
}

_TRANSLATED_TABLE = "{" + ",".join(
    f"{key}:{json.dumps(value, ensure_ascii=True)}" for key, value in _SIMPLIFIED_CHINESE.items()
) + "}"


def localize_builtin_ui(html: str, target_language: str) -> str:
    """Replace the verified vendor table in memory, or reject an unsupported export."""
    if canonicalize_generation_target(target_language) != SCHINESE:
        raise ValueError("SugarCube built-in UI localization supports Simplified Chinese only.")
    scripts = read_story(html).runtime_scripts
    if len(scripts) != 1 or scripts[0] is None:
        raise ValueError(
            "SugarCube built-in UI localization requires exactly one inline script-sugarcube runtime."
        )
    offset, script_end = scripts[0]
    runtime = html[offset:script_end]
    marker = runtime.find(_TABLE_PREFIX)
    start = marker + len(_TABLE_PREFIX)
    end = runtime.find(_TABLE_SUFFIX, start)
    if marker == -1 or end == -1 or runtime.count(_TABLE_PREFIX) != 1:
        raise ValueError("SugarCube built-in UI localization could not locate the standard l10nStrings table.")
    remainder = (runtime[:start] + runtime[end:]).strip().replace("\r\n", "\n")
    remainder, names = _STORY_NAME.subn('"{{STORY_NAME}}"', remainder)
    if names != 1 or sha256(remainder.encode("utf-8")).hexdigest() != _RUNTIME_SHA256:
        raise ValueError("SugarCube built-in UI localization requires the stock 2.37.3 Twine 2 runtime.")
    current = runtime[start:end]
    if current == _TRANSLATED_TABLE:
        return html
    if sha256(current.encode("utf-8")).hexdigest() != _ENGLISH_TABLE_SHA256:
        raise ValueError("SugarCube built-in UI localization requires the stock English l10nStrings table.")
    return html[:offset + start] + _TRANSLATED_TABLE + html[offset + end:]
