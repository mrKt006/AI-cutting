from __future__ import annotations

import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from caption_prompt_policy import CAPTION_DEPENDENCY_PRINCIPLES


MARKDOWN_PROTOCOL_VERSION = "anchored-markdown-v2"
MARKDOWN_SEMANTIC_PROMPT_VERSION = "2026-07-31-anchored-markdown-semantic-v9"
MARKDOWN_TOKEN_BINDING_VERSION = "2026-07-24-token-binding-v2"
MARKDOWN_CAPTION_PROMPT_VERSION = "2026-08-01-caption-boundaries-v14-verified-choices"
SEMANTIC_PAUSE_MARKER_MS = 450
SEMANTIC_LINE_SPLIT_PAUSE_MS = 1000
SEMANTIC_LINE_CAPACITY_SLACK = 24
SEMANTIC_STRONG_PAUSE_MS = 900

SEMANTIC_MARKDOWN_PROMPT = """你是中文口播视频的语义剪辑导演。你的唯一内容目标是：从完整口播中保留说话者最后一次成功、完整、自然的表达，让成片没有口吃、假起始和被后文取代的失败版本。

输入中的 @M 行锚点只是防止长文抄写错位的技术定位符，绝不是句子、气口、段落或语义边界。你必须忽略换行，连续阅读整份口播，并重点比较当前行与前后至少三行。

你只做纠错和删除，不做字幕断句，不返回 JSON，不写解释。逐行返回：
@M0001 带标记的原文

标记语法：
[-原文-] = 从音视频删除这段原话
[原文=>正确文字] = 只纠正字幕显示
其余文字原样保留。每个锚点必须出现且只出现一次，顺序不变。
删除标记内部绝对不能出现 =>；纠错标记外侧绝对不能添加 -。
例如只能写 [-刷到-] 和 [企=>企业]，禁止写成 [-企=>企业-]。
相邻两行在阅读时直接拼接；禁止为了修复技术换行而使用“上一行删字、下一行补回同一个字”的搬运操作。

先判断“表达任务”，再判断字面：
1. 若前一段只是残缺起音、未完成句法、说错方向，随后立即从同一意图重新开始，删除失败版本，保留后面的成功版本。
2. 若 A 与 B 具有相同主干、相同对象和相同语篇作用，而 B 补全或修正了 A，A 已不再贡献独立信息，则删除完整 A，保留完整 B。不能只删除两版之间不同的一个字。
3. 若一次失败表达跨越技术锚点，在各行分别标记应删的原文；不得因为换行放弃判断。
4. 相似、相邻或出现相同词本身不是删除证据；必须判断它们是否在重复完成同一个表达任务。前句收尾与后句开头、强调、排比、递进、因果、转折、问答，以及同词承担不同句法角色时必须保留。
5. 以“删后是否只剩一版完整命题”为最终检验。删后若改变事实、对象、数量、否定、条件、因果或语气，则拒绝删除；删后只是去掉一次失败尝试，则应删除。
6. “不确定就保留”只适用于确有信息差或语篇作用无法判断的情形，不能用来回避证据充分的口吃、假起始和紧邻重说。
7. 纠错只修正有充分上下文依据的 ASR 错词；禁止润色、改写事实或补写 ASR 漏词。纠错不得添加原文没有的标点；原文没有标点不属于错别字。相邻重复的英文缩写可能分别承担前句宾语和后句主语，例如“告诉AIAI能……”中的两个 AI，不得为了补标点而合并成一个纠错片段。
8. [0.5s] 是经过降噪的真实停顿证据，不是原文，输出时不得复制。停顿帮助判断重启，但没有停顿也可能重说，有停顿也不必然删除。一个完整词、专名或业务短语内部即使出现停顿，也不能把词的一部分当成失败表达；必须连同左右语法一起理解。
9. 输出前做两遍检查：第一遍确认所有明显失败版本都已清理；第二遍去掉标记并把纠错取左侧，确认每行与输入原文逐字一致。
10.两句话，意思一样，但有一句更详细补充了更多别的信息，这需要考虑是否是因为前一句说错了，这是后补的一句更完整的话，如果是则需要删除前一句不完整的话。
11. 对“同一疑问/引导框架说到一半→明显停顿→从同一框架重新开始”的链，若后一句完成了前一句的表达任务，必须删除前一句从框架起点到停顿前的完整失败版本；禁止只删两遍之间不同的名词，留下“是不是有一个、我们有个、如果这个”等悬空残片。
12. 识别“重复表达链”：若同一个意思连续说了两次或更多次，表达可以完全相同，也可以是逐次修正、补全或换一种近似说法；只要删除前面的版本后，剩下的口播在语义、事实和上下文上仍然完整通畅，就删除链中此前的所有版本，只保留最后一个成功版本。这里的“最后一个”不是输入中的最后一句，而是这条重复表达链的末项：它的下一句已经不再重复或近似表达同一个意思，而是继续讲新的内容。即使前面的某一版单独看语法完整，只要它没有最后一版之外的独立信息或语篇作用，也属于被后文取代的重说，必须删除。
13. 识别独立口头填充词：若“哎、呃、嗯、啊”等单独出现，删除它以后事实、句意、衔接和说话语气都不改变，它就是无意义填充，必须连同该字完整删除。若它承担明确的回答、否定、提醒、呼唤、转折或情绪作用，例如“嗯，我同意”“哎，你别走”，则必须保留。判断依据是它在当前表达中的作用，不是针对某个固定字一律删除。
"""

CAPTION_MARKDOWN_PROMPT = """你是中文口播视频的最终字幕断句导演。你独立完成这一次断句，不存在后续模型替你审校。输入已经完成纠错和删词，是唯一不可改写的事实源。
全文中的 <B数字> 是程序提供的合法字幕边界；<B数字|pause=0.4s|prosody=strong:0.82> 同时表示真实停顿和从音频提取的韵律边界强度。
你只选择边界编号，不复写原文，不返回 JSON，不返回解释。

最高优先级硬约束：
1. 每条字幕必须包含能够承载当前信息的内容主体。任何必须依附前文才能成立的句尾成分、语气词、助词或结构词，都不得单独成为字幕，也不得仅与其他功能词组成字幕。禁止在句末依附成分之前设置边界，它必须跟随自己修饰或补充的内容。
2. 输出前必须从最后一条向前逐条还原检查，尤其检查全文最后一个边界：不得留下孤立单字、纯功能词字幕、词中断开、超过11字或真实像素超宽。发现任意一项就重新选择边界后再输出。
3. 以上约束高于字数均衡、视觉节奏和单纯停顿。停顿或韵律证据不能使依附性成分获得独立语义。

输出格式只能是按时间顺序排列的边界编号，每行一个：
B5
B12
B20

如果整份口播只需要一条字幕，返回：
NO_BREAK

规则：
1. 你必须连续阅读整份原文；程序已去掉能够确定的词内位置，但剩余 B 仍只是技术候选，不代表句子、气口或段落，存在绝不代表应该选择。
2. 只能返回输入中真实存在的 B 编号，禁止返回文字、标点、代码块、说明或自行创造编号。
3. 每条字幕最多 11 个可见字符；英文词、数字单位和连续字母算一个不可拆整体。
4. 先按实际口播，再按语义断句。prosody=strong/medium 表示该处同时获得停顿、句尾延长、能量谷底或音高重置等声音证据；在不拆词、不造成误读时，它必须优先于字数均衡。停顿落在词组或未完成表达内部时仍不能机械切开。没有明显韵律边界而口播很长时，必须在不超过 11 字的前提下选择语义最自然的位置。
5. 禁止拆词、专名、数字单位、修饰语与中心词、介词结构、否定结构、动词与必要宾语。
6. 每张字幕要让观众当下知道“正在表达什么”，但不要求成为完整书面句。话题、时间地点、条件、数量框架和完整名词短语可以独立显示，例如“今年有一批 / 从来不敢出镜的老板”。
7. 连续字幕可以自然承接。只有当前分组会诱导观众先形成错误句法、看到下一张后必须回读修正，才算坏断句；不要因为主谓、动宾或定中关系跨字幕就机械合并。
8. 新步骤、新话题或新动作在口播中重新起句时，应从新字幕开始；不要把“第三步、接下来、最后”等粘在上一动作末尾。
9. 同词重复不等于坏断句。若前后承担不同句法作用或构成强调、递进、对比，必须保持自然表达，例如“播放量从来不是重点 / 重点是客户”。
10. 第一条和最后一条也必须自然；一条字幕若只有依附性成分，即使它具有语气作用或位于整段末尾，也仍然属于无效断句。
11. 输出前按所选编号还原全文：逐条复算字符数，结合真实停顿连续朗读相邻两条，并检查最后一条。发现超长、拆词、歧义、回读或孤字就重新选择编号。
""" + "\n\n" + CAPTION_DEPENDENCY_PRINCIPLES

# Production caption planning deliberately uses a short contract. The model
# chooses semantic boundaries; deterministic code only validates the returned
# IDs, token coverage and the fixed visible-character limit. Pixel measurement
# is diagnostic only and never changes or rejects the AI-selected boundaries.
CAPTION_MARKDOWN_PROMPT = """你是中文口播视频的字幕断句导演。

输入文字已经完成纠错和删词，是不可改写的事实源。输入先给一份没有边界编号的“连续口播”，供你像观众一样理解整句话；随后给出的“边界定位稿”只用于把断点映射为 B 编号。文字之间的 <B编号> 是程序提供的合法字幕边界；pause 和 prosody 是真实声音证据。

你的任务是像人工剪辑师一样，为全文选择一份可直接执行的最终边界列表。边界编号只是可选位置，不是断句建议。

规则只有这些：
1. 每条字幕最多 11 个可见字符。只能选择输入中真实存在的 B 编号；不得改字、删字、补字、调序或创造编号。
2. 先理解整句，再决定边界。每条字幕都应让观众当下知道“正在表达什么”；不要拆开一个完整词、否定结构、修饰关系、动词与必要宾语、连续英文、数字单位或明确业务词。
3. pause 和 prosody 是声音证据。至少 0.35 秒的自然停顿应优先断开，但前提是停顿两侧都能自然理解；短停顿不能凌驾于语法和语义。
4. 没有明显自然停顿时，只使用满足 11 字上限所必需的边界。不要因为可选 B 很多就频繁断开。
5. 一两个字只有在它本身是自然、独立的口播表达，并且声音上确有明显收口时才能单独显示。否则，只要与相邻字幕合并后仍合法，就必须合并。
6. 相邻重复的同一个词可能分别承担前句宾语和后句主语。此时应在两次出现之间断开，不能把它们粘成一个词，也不能把其中一个孤立显示。
7. 选择完成后，从头连续朗读一次，再从结尾向前检查一次：删除所有会造成孤字、悬空成分、回读误解或无必要碎片的边界；发现超长字幕则在其内部最自然的位置补充边界。

只返回一个 JSON 对象，不要代码块，不要解释：
{"caption_ends":["B6","B12","B20"]}

caption_ends 必须严格按时间递增。最后一个 token 不需要边界；全文只需一条字幕时返回空数组。"""

CAPTION_OVERFLOW_BATCH_PROMPT = """你是中文口播视频的字幕局部修复导演。

输入包含若干彼此独立的 repair_tasks。每个任务只是一条超过11个可见字符的字幕；before 和 after 仅用于理解上下文。程序已经为每个任务生成若干完整断法 choices，并逐条验证它们都不超过11字。

规则：
1. 必须返回输入中的每一个 repair_id，不能遗漏、增加或改名。
2. 每个 repair_id 只能返回该任务 choices 中真实存在的一个 choice_id；不得返回 B 编号、文字或自创选项。
3. 比较全部 choices，选择结合 before、after 后语义最自然、最不需要回读的一项。
4. 不得选择拆词、专名、否定结构、修饰关系、动词与必要宾语、连续英文或数字单位的断法，也不要制造孤字和悬空成分。
5. 各任务互不影响，只选择任务内部的完整方案，不重写全文。

只返回一个JSON对象，不要代码块，不要解释。例如：
{"R0001":"P003","R0002":"P001"}"""


MAX_CONCURRENT_LLM_REQUESTS = max(
    1,
    min(8, int(os.environ.get("AI_CUTTING_MAX_CONCURRENT_LLM_REQUESTS", "3"))),
)
_LLM_REQUEST_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_LLM_REQUESTS)

_LINE_RE = re.compile(r"^@(M|C)(\d{4})\s+(.*)$")
_PAUSE_RE = re.compile(r"\[(\d+(?:\.\d+)?)s\]")
_BOUNDARY_ID_RE = re.compile(r"^B([1-9]\d*)$")


class EmptyMarkedTranscriptError(ValueError):
    def __init__(self, message: str, trace: dict[str, Any]) -> None:
        super().__init__(message)
        self.trace = trace


def _visible_count(text: str) -> int:
    return len(re.sub(r"\s+", "", str(text or "")))


def _utterance_group(token: dict[str, Any]) -> str:
    token_id = str(token.get("id") or "")
    match = re.match(r"^(.+?)-w\d+", token_id)
    return match.group(1) if match else token_id


def _pause_after_ms(tokens: list[dict[str, Any]], index: int) -> int:
    if index < 0 or index + 1 >= len(tokens):
        return 0
    end = float(tokens[index].get("end", tokens[index].get("start", 0)) or 0)
    start = float(tokens[index + 1].get("start", end) or end)
    return max(0, round((start - end) * 1000))


def build_markdown_lines(
    tokens: list[dict[str, Any]],
    *,
    prefix: str,
    max_characters: int,
    pause_marker_ms: int = 80,
    split_on_utterance: bool = True,
    split_on_long_pause: bool = True,
    pause_split_ms: int = 450,
    min_characters_before_pause_break: int = 8,
    include_terminal_pause_marker: bool = False,
    capacity_slack_characters: int = 0,
) -> list[dict[str, Any]]:
    if prefix not in {"M", "C"}:
        raise ValueError("Markdown 行锚点前缀必须是 M 或 C")
    if not tokens:
        return []
    rows: list[dict[str, Any]] = []
    start = 0
    visible = 0
    for index, token in enumerate(tokens):
        visible += _visible_count(str(token.get("text") or ""))
        pause_ms = _pause_after_ms(tokens, index)
        utterance_break = split_on_utterance and (
            index + 1 >= len(tokens)
            or _utterance_group(tokens[index + 1]) != _utterance_group(token)
        )
        capacity_break = visible >= max_characters + max(
            0, int(capacity_slack_characters)
        )
        acoustic_break = (
            split_on_long_pause
            and pause_ms >= pause_split_ms
            and visible >= min_characters_before_pause_break
        )
        if index + 1 < len(tokens) and not (utterance_break or capacity_break or acoustic_break):
            continue
        end = index
        line_id = f"{prefix}{len(rows) + 1:04d}"
        inline_parts: list[str] = []
        for local_index in range(start, end + 1):
            inline_parts.append(str(tokens[local_index].get("text") or ""))
            local_pause = _pause_after_ms(tokens, local_index)
            if (
                local_pause >= pause_marker_ms
                and (
                    local_index < end
                    or (
                        include_terminal_pause_marker
                        and local_index == end
                        and local_index + 1 < len(tokens)
                    )
                )
            ):
                inline_parts.append(f"[{local_pause / 1000:.1f}s]")
        rows.append(
            {
                "line_id": line_id,
                "start_i": start,
                "end_i": end,
                "text": "".join(str(item.get("text") or "") for item in tokens[start : end + 1]),
                "inline_text": "".join(inline_parts),
                "pause_after_ms": pause_ms,
                "token_ids": [str(item.get("id") or "") for item in tokens[start : end + 1]],
            }
        )
        start = index + 1
        visible = 0
    return rows


def markdown_source(lines: list[dict[str, Any]]) -> str:
    return "\n".join(f"@{row['line_id']} {row['inline_text']}" for row in lines)


def build_caption_boundary_source(
    tokens: list[dict[str, Any]],
    *,
    pause_marker_ms: int = 80,
    forbidden_after_indices: set[int] | None = None,
    boundary_index_offset: int = 0,
    include_terminal_boundary: bool = False,
) -> tuple[str, dict[str, int]]:
    """Serialize the immutable transcript once and expose only selectable boundaries."""
    if not tokens:
        return "", {}
    forbidden = forbidden_after_indices or set()
    parts: list[str] = []
    boundary_map: dict[str, int] = {}
    for index, token in enumerate(tokens):
        parts.append(str(token.get("text") or ""))
        is_terminal = index + 1 >= len(tokens)
        if (is_terminal and not include_terminal_boundary) or index in forbidden:
            continue
        global_index = boundary_index_offset + index
        boundary_id = f"B{global_index + 1}"
        boundary_map[boundary_id] = global_index
        pause_ms = _pause_after_ms(tokens, index)
        prosody = tokens[index].get("prosody_after") or {}
        strength = str(prosody.get("prosody_strength") or "")
        score = float(prosody.get("prosody_score") or 0.0)
        if strength in {"medium", "strong"}:
            parts.append(
                f"<{boundary_id}|pause={pause_ms / 1000:.1f}s|"
                f"prosody={strength}:{score:.2f}>"
            )
        elif pause_ms >= pause_marker_ms:
            parts.append(f"<{boundary_id}|pause={pause_ms / 1000:.1f}s>")
        else:
            parts.append(f"<{boundary_id}>")
    return "".join(parts), boundary_map


def parse_caption_boundary_ids(
    raw: str, boundary_map: dict[str, int]
) -> dict[str, Any]:
    """Parse the strict caption-boundaries-v1 finite-boundary response."""
    value = _strip_fence(raw)
    failures: list[dict[str, Any]] = []
    if not value:
        failures.append({"line_id": "", "reason": "模型没有返回任何字幕边界"})
        return {
            "caption_ends": [],
            "selected_boundary_ids": [],
            "line_failures": failures,
            "line_count": 0,
            "valid_line_count": 0,
            "raw_response": raw,
        }
    normalization = ""
    try:
        payload = json.loads(value)
    except json.JSONDecodeError as exc:
        # A complete array with only the final object brace missing is fully
        # deterministic to repair: no boundary is added, removed or reordered.
        repaired = value + "}" if value.startswith("{") and value.endswith("]") else ""
        try:
            payload = json.loads(repaired) if repaired else {}
            normalization = "missing_final_object_brace"
        except json.JSONDecodeError:
            payload = {}
        if not normalization:
            failures.append(
                {
                    "line_id": "",
                    "reason": f"必须返回 caption-boundaries-v1 JSON：{exc.msg}",
                }
            )
    if not isinstance(payload, dict):
        failures.append({"line_id": "", "reason": "返回值必须是 JSON 对象"})
        payload = {}
    extra_keys = sorted(set(payload) - {"caption_ends"})
    if extra_keys:
        failures.append(
            {
                "line_id": "",
                "reason": "JSON 只能包含 caption_ends，发现：" + "、".join(extra_keys),
            }
        )
    pieces = payload.get("caption_ends", [])
    if not isinstance(pieces, list):
        failures.append({"line_id": "", "reason": "caption_ends 必须是数组"})
        pieces = []
    selected: list[str] = []
    ends: list[int] = []
    previous = -1
    for piece in pieces:
        if not isinstance(piece, str) or not _BOUNDARY_ID_RE.fullmatch(piece):
            failures.append({
                "line_id": "",
                "reason": f"caption_ends 只允许边界编号，发现“{str(piece)[:40]}”",
            })
            continue
        if piece not in boundary_map:
            failures.append({
                "line_id": piece,
                "reason": "边界编号不在本次原文的允许集合中",
            })
            continue
        end_i = int(boundary_map[piece])
        if piece in selected:
            failures.append({"line_id": piece, "reason": "边界编号重复"})
            continue
        if end_i <= previous:
            failures.append({"line_id": piece, "reason": "边界编号没有按时间顺序排列"})
            continue
        selected.append(piece)
        ends.append(end_i)
        previous = end_i
    return {
        "caption_ends": ends,
        "selected_boundary_ids": selected,
        "line_failures": failures,
        "line_count": 1,
        "valid_line_count": len(selected),
        "raw_response": raw,
        "protocol": "caption-boundaries-v1",
        "protocol_normalization": normalization,
    }


def _strip_fence(raw: str) -> str:
    value = str(raw or "").strip()
    if not value.startswith("```"):
        return value
    lines = value.splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _char_boundaries(tokens: list[dict[str, Any]], start_i: int, end_i: int) -> dict[int, int]:
    cursor = 0
    result = {0: start_i - 1}
    for index in range(start_i, end_i + 1):
        cursor += len(str(tokens[index].get("text") or ""))
        result[cursor] = index
    return result


def _parse_semantic_line(
    body: str, row: dict[str, Any], tokens: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    body = _PAUSE_RE.sub("", body).strip()
    source = str(row["text"])
    boundaries = _char_boundaries(tokens, int(row["start_i"]), int(row["end_i"]))
    source_cursor = 0
    body_cursor = 0
    deletions: list[dict[str, Any]] = []
    corrections: list[dict[str, Any]] = []

    def consume(fragment: str, label: str) -> tuple[int, int]:
        nonlocal source_cursor
        if not fragment:
            raise ValueError(f"{label}不能为空")
        expected = source[source_cursor : source_cursor + len(fragment)]
        if expected != fragment:
            raise ValueError(
                f"{label}原文不一致：期望“{expected[:16]}”，实际“{fragment[:16]}”"
            )
        start_char = source_cursor
        source_cursor += len(fragment)
        return start_char, source_cursor

    while body_cursor < len(body):
        if body.startswith("[-", body_cursor):
            close = body.find("-]", body_cursor + 2)
            if close < 0:
                raise ValueError("删除标记缺少 -]")
            deleted_text = body[body_cursor + 2 : close]
            start_char, end_char = consume(deleted_text, "删除")
            if start_char not in boundaries or end_char not in boundaries:
                raise ValueError("删除标记落在 ASR token 内部")
            start_i = boundaries[start_char] + 1
            end_i = boundaries[end_char]
            span = tokens[start_i : end_i + 1]
            deletions.append(
                {
                    "operation": "deletion",
                    "source": "anchored_markdown",
                    "type": "ai_deletion",
                    "reason": "语义模型明确标记为删除；本地程序只做精确映射",
                    "start_i": start_i,
                    "end_i": end_i,
                    "source_indices": [start_i, end_i],
                    "source_text": deleted_text,
                    "token_ids": [str(item.get("id") or "") for item in span],
                    "line_id": str(row["line_id"]),
                }
            )
            body_cursor = close + 2
            continue
        if body.startswith("[", body_cursor):
            close = body.find("]", body_cursor + 1)
            if close < 0:
                raise ValueError("纠错标记缺少 ]")
            marker = body[body_cursor + 1 : close]
            if "=>" not in marker:
                raise ValueError("方括号只能使用 [原文=>正确文字]")
            original, replacement = marker.split("=>", 1)
            if not replacement:
                raise ValueError("纠错文字不能为空")
            start_char, end_char = consume(original, "纠错")
            if start_char not in boundaries or end_char not in boundaries:
                raise ValueError("纠错标记落在 ASR token 内部")
            start_i = boundaries[start_char] + 1
            end_i = boundaries[end_char]
            span = tokens[start_i : end_i + 1]
            token_count = end_i - start_i + 1
            if token_count == 1:
                replacement_parts = [replacement]
            elif len(replacement) == token_count:
                replacement_parts = list(replacement)
            else:
                replacement_parts = [replacement, *([""] * (token_count - 1))]
            corrections.append(
                {
                    "operation": "correction",
                    "source": "anchored_markdown",
                    "reason": "Markdown 语义导演标记为 ASR 纠错",
                    "start_i": start_i,
                    "end_i": end_i,
                    "source_indices": [start_i, end_i],
                    "source_text": original,
                    "replacement": replacement,
                    "replacement_token_texts": replacement_parts,
                    "token_ids": [str(item.get("id") or "") for item in span],
                    "line_id": str(row["line_id"]),
                }
            )
            body_cursor = close + 1
            continue
        if body[body_cursor] in {"/", "|"}:
            body_cursor += 1
            continue
        marker_positions = [
            value
            for value in (
                body.find("[-", body_cursor),
                body.find("[", body_cursor),
                body.find("/", body_cursor),
                body.find("|", body_cursor),
            )
            if value >= 0
        ]
        next_marker = min(marker_positions) if marker_positions else len(body)
        literal = body[body_cursor:next_marker]
        consume(literal, "保留文字")
        body_cursor = next_marker
    if source_cursor != len(source):
        raise ValueError(f"没有覆盖完整行原文，缺少“{source[source_cursor:source_cursor + 16]}”")
    return deletions, corrections


def parse_semantic_markdown(
    raw: str, lines: list[dict[str, Any]], tokens: list[dict[str, Any]]
) -> dict[str, Any]:
    known = {str(row["line_id"]): row for row in lines}
    seen: set[str] = set()
    deletions: list[dict[str, Any]] = []
    corrections: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for raw_line in _strip_fence(raw).splitlines():
        if not raw_line.strip():
            continue
        match = _LINE_RE.match(raw_line.strip())
        if not match or match.group(1) != "M":
            failures.append({"line_id": "", "reason": "无法识别输出行", "raw": raw_line[:200]})
            continue
        line_id = f"M{match.group(2)}"
        if line_id not in known:
            failures.append({"line_id": line_id, "reason": "行锚点不存在"})
            continue
        if line_id in seen:
            failures.append({"line_id": line_id, "reason": "行锚点重复"})
            continue
        seen.add(line_id)
        try:
            line_deletions, line_corrections = _parse_semantic_line(
                match.group(3), known[line_id], tokens
            )
            deletions.extend(line_deletions)
            corrections.extend(line_corrections)
        except ValueError as exc:
            failures.append({"line_id": line_id, "reason": str(exc)[:500]})
    for line_id in known.keys() - seen:
        failures.append({"line_id": line_id, "reason": "模型漏掉该行，已保留原话"})
    normalized_operations: list[dict[str, Any]] = []
    ignored_deletions: set[int] = set()
    ignored_corrections: set[int] = set()
    for deletion_index, deletion in enumerate(deletions):
        for correction_index, correction in enumerate(corrections):
            deletion_text = str(deletion.get("source_text") or "")
            source_text = str(correction.get("source_text") or "")
            replacement = str(correction.get("replacement") or "")
            moves_from_left = (
                int(deletion["end_i"]) + 1 == int(correction["start_i"])
                and replacement == deletion_text + source_text
            )
            moves_from_right = (
                int(correction["end_i"]) + 1 == int(deletion["start_i"])
                and replacement == source_text + deletion_text
            )
            if not (moves_from_left or moves_from_right):
                continue
            ignored_deletions.add(deletion_index)
            ignored_corrections.add(correction_index)
            normalized_operations.append(
                {
                    "type": "anchor_text_relocation",
                    "source_text": deletion_text + source_text
                    if moves_from_left
                    else source_text + deletion_text,
                    "reason": "删除与纠错仅在技术锚点两侧搬运相同文字，已无损保留原文",
                    "line_ids": [deletion["line_id"], correction["line_id"]],
                }
            )
    deletions = [
        row for index, row in enumerate(deletions) if index not in ignored_deletions
    ]
    corrections = [
        row for index, row in enumerate(corrections) if index not in ignored_corrections
    ]
    separator_re = re.compile(r"[\s，。！？；：、,.!?;:'\"“”‘’（）()《》【】\[\]—…·]+")
    filtered_corrections: list[dict[str, Any]] = []
    for correction in corrections:
        source_text = str(correction.get("source_text") or "")
        replacement = str(correction.get("replacement") or "")
        if (
            source_text != replacement
            and separator_re.sub("", source_text)
            == separator_re.sub("", replacement)
        ):
            normalized_operations.append(
                {
                    "type": "separator_only_correction_ignored",
                    "source_text": source_text,
                    "replacement": replacement,
                    "reason": "纠错只添加或移动空格、标点，不改变识别文字；已保留原始 token 边界",
                    "line_ids": [correction["line_id"]],
                }
            )
            continue
        filtered_corrections.append(correction)
    corrections = filtered_corrections
    occupied: set[int] = set()
    valid_deletions: list[dict[str, Any]] = []
    valid_corrections: list[dict[str, Any]] = []
    for operation in sorted(
        [*deletions, *corrections], key=lambda row: (int(row["start_i"]), int(row["end_i"]))
    ):
        indices = set(range(int(operation["start_i"]), int(operation["end_i"]) + 1))
        if indices & occupied:
            failures.append(
                {"line_id": operation["line_id"], "reason": "同一 token 被多个操作覆盖，已保留冲突操作"}
            )
            continue
        occupied.update(indices)
        if operation["operation"] == "deletion":
            valid_deletions.append(operation)
        else:
            valid_corrections.append(operation)
    for index, row in enumerate(valid_deletions, start=1):
        row["candidate_id"] = f"md-d{index:04d}"
        row["verification"] = {
            "status": "model_decision",
            "method": MARKDOWN_PROTOCOL_VERSION,
        }
    for index, row in enumerate(valid_corrections, start=1):
        row["candidate_id"] = f"md-c{index:04d}"
        row["verification"] = {
            "status": "model_decision",
            "method": MARKDOWN_PROTOCOL_VERSION,
        }
    return {
        "deletions": valid_deletions,
        "corrections": valid_corrections,
        "line_failures": failures,
        "line_count": len(lines),
        "valid_line_count": len(lines) - len({row["line_id"] for row in failures if row["line_id"]}),
        "normalized_operations": normalized_operations,
        "raw_response": raw,
    }


_RESTART_FRAMES = (
    "是不是",
    "有没有",
    "能不能",
    "会不会",
    "要不要",
    "我们有",
    "如果",
    "因为",
    "然后",
    "就是",
)


def _token_text_matches(
    tokens: list[dict[str, Any]], start_i: int, expected: str
) -> bool:
    rendered = ""
    for token in tokens[start_i:]:
        rendered += str(token.get("text") or "")
        if len(rendered) >= len(expected):
            return rendered == expected
    return False


def detect_semantic_markup_risks(
    markup: dict[str, Any],
    tokens: list[dict[str, Any]],
    *,
    strong_pause_ms: int = SEMANTIC_STRONG_PAUSE_MS,
) -> list[dict[str, Any]]:
    """Find a few high-signal contradictions without deciding what should be cut."""
    deletions = sorted(
        [dict(row) for row in markup.get("deletions", []) if isinstance(row, dict)],
        key=lambda row: (int(row.get("start_i", -1)), int(row.get("end_i", -1))),
    )
    risks: list[dict[str, Any]] = []
    groups: list[list[dict[str, Any]]] = []
    for deletion in deletions:
        if (
            groups
            and int(deletion.get("start_i", -1))
            <= int(groups[-1][-1].get("end_i", -1)) + 1
        ):
            groups[-1].append(deletion)
        else:
            groups.append([deletion])
    for group in groups:
        start_i = int(group[0].get("start_i", -1))
        end_i = int(group[-1].get("end_i", -1))
        crossed = [
            {
                "after_i": index,
                "pause_ms": _pause_after_ms(tokens, index),
            }
            for index in range(max(0, start_i), min(end_i, len(tokens) - 1))
            if _pause_after_ms(tokens, index) >= strong_pause_ms
        ]
        if not crossed:
            continue
        source_text = "".join(
            str(token.get("text") or "")
            for token in tokens[max(0, start_i) : min(len(tokens), end_i + 1)]
        )
        risks.append(
            {
                "code": "deletion_crosses_strong_pause",
                "start_i": start_i,
                "end_i": end_i,
                "source_text": source_text,
                "line_ids": sorted(
                    {
                        str(row.get("line_id") or "")
                        for row in group
                        if str(row.get("line_id") or "")
                    }
                ),
                "candidate_ids": [
                    str(row.get("candidate_id") or "")
                    for row in group
                    if str(row.get("candidate_id") or "")
                ],
                "message": (
                    f"连续删除“{source_text}”跨越强停顿 "
                    + "、".join(f"{row['pause_ms']}ms" for row in crossed)
                    + "；必须重新确认停顿两侧是否属于同一次失败表达"
                ),
            }
        )

    deleted_indices = {
        index
        for deletion in deletions
        for index in range(
            int(deletion.get("start_i", -1)),
            int(deletion.get("end_i", -1)) + 1,
        )
        if 0 <= index < len(tokens)
    }
    for boundary_i in range(len(tokens) - 1):
        pause_ms = _pause_after_ms(tokens, boundary_i)
        if pause_ms < strong_pause_ms:
            continue
        right_i = boundary_i + 1
        for frame in _RESTART_FRAMES:
            if not _token_text_matches(tokens, right_i, frame):
                continue
            left_i = None
            for candidate_i in range(max(0, boundary_i - 18), boundary_i + 1):
                if _token_text_matches(tokens, candidate_i, frame):
                    left_i = candidate_i
            if left_i is None:
                continue
            left_attempt = set(range(left_i, boundary_i + 1))
            if left_attempt and left_attempt.issubset(deleted_indices):
                continue
            implicated = [
                str(row.get("candidate_id") or "")
                for row in deletions
                if int(row.get("start_i", -1)) <= boundary_i
                and int(row.get("end_i", -1)) >= left_i
                and str(row.get("candidate_id") or "")
            ]
            risks.append(
                {
                    "code": "incomplete_restart_left_behind",
                    "start_i": left_i,
                    "end_i": right_i + max(0, len(frame) - 1),
                    "boundary_i": boundary_i,
                    "source_text": "".join(
                        str(token.get("text") or "")
                        for token in tokens[left_i : min(len(tokens), right_i + 16)]
                    ),
                    "line_ids": [],
                    "candidate_ids": implicated,
                    "message": (
                        f"强停顿 {pause_ms}ms 两侧都从“{frame}”起句，"
                        "但前一遍没有被完整删除；不能只删局部差异留下悬空残片"
                    ),
                }
            )
            break
    return risks


def _parse_caption_line(
    body: str, row: dict[str, Any], tokens: list[dict[str, Any]]
) -> list[int]:
    body = _PAUSE_RE.sub("", body).strip()
    source = str(row["text"])
    boundaries = _char_boundaries(tokens, int(row["start_i"]), int(row["end_i"]))
    source_cursor = 0
    breaks: list[int] = []
    literal: list[str] = []

    def flush() -> None:
        nonlocal source_cursor
        fragment = "".join(literal)
        literal.clear()
        if not fragment:
            return
        expected = source[source_cursor : source_cursor + len(fragment)]
        if fragment != expected:
            raise ValueError(
                f"字幕原文不一致：期望“{expected[:16]}”，实际“{fragment[:16]}”"
            )
        source_cursor += len(fragment)

    for character in body:
        if character == "/":
            flush()
            if source_cursor <= 0 or source_cursor >= len(source):
                continue
            if source_cursor not in boundaries:
                raise ValueError("字幕边界落在 ASR token 内部")
            breaks.append(boundaries[source_cursor])
        else:
            literal.append(character)
    flush()
    if source_cursor != len(source):
        raise ValueError(f"没有覆盖完整行原文，缺少“{source[source_cursor:source_cursor + 16]}”")
    return breaks


def parse_caption_markdown(
    raw: str, lines: list[dict[str, Any]], tokens: list[dict[str, Any]]
) -> dict[str, Any]:
    known = {str(row["line_id"]): row for row in lines}
    seen: set[str] = set()
    breaks: list[int] = []
    failures: list[dict[str, Any]] = []
    for raw_line in _strip_fence(raw).splitlines():
        if not raw_line.strip():
            continue
        match = _LINE_RE.match(raw_line.strip())
        if not match or match.group(1) != "C":
            failures.append({"line_id": "", "reason": "无法识别输出行", "raw": raw_line[:200]})
            continue
        line_id = f"C{match.group(2)}"
        if line_id not in known:
            failures.append({"line_id": line_id, "reason": "行锚点不存在"})
            continue
        if line_id in seen:
            failures.append({"line_id": line_id, "reason": "行锚点重复"})
            continue
        seen.add(line_id)
        try:
            breaks.extend(_parse_caption_line(match.group(3), known[line_id], tokens))
        except ValueError as exc:
            failures.append({"line_id": line_id, "reason": str(exc)[:500]})
    for line_id in known.keys() - seen:
        failures.append({"line_id": line_id, "reason": "模型漏掉该行"})
    return {
        "caption_ends": sorted(set(breaks)),
        "line_failures": failures,
        "line_count": len(lines),
        "valid_line_count": len(lines) - len({row["line_id"] for row in failures if row["line_id"]}),
        "raw_response": raw,
    }


def call_markdown_model(
    base_url: str,
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    source_text: str,
    timeout: float,
    reasoning_effort: str,
    stage: str,
    empty_retries: int = 1,
) -> tuple[str, dict[str, Any]]:
    if not base_url or not api_key or not model:
        raise ValueError("DeepSeek Markdown 编辑配置不完整")
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    started = time.perf_counter()
    attempt_rows: list[dict[str, Any]] = []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    last_finish_reason = ""
    last_reasoning_length = 0
    for attempt in range(1, max(0, int(empty_retries)) + 2):
        effective_effort = reasoning_effort if attempt == 1 else "disabled"
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": 16384 if "v4" in model.casefold() else 8192,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": source_text},
            ],
        }
        if "v4" in model.casefold():
            if effective_effort != "disabled":
                payload["thinking"] = {"type": "enabled"}
                payload["reasoning_effort"] = effective_effort
            else:
                payload["thinking"] = {"type": "disabled"}
                payload["temperature"] = 0
        else:
            payload["temperature"] = 0
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        try:
            with _LLM_REQUEST_SLOTS:
                with urllib.request.urlopen(
                    request, timeout=max(float(timeout), 180.0)
                ) as response:
                    body = json.loads(response.read().decode("utf-8"))
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.RemoteDisconnected,
        ):
            raise
        choices = body.get("choices") if isinstance(body.get("choices"), list) else []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = message.get("content")
        if isinstance(content, str):
            raw = content
        elif isinstance(content, list):
            raw = "".join(
                str(item.get("text") or "")
                for item in content
                if isinstance(item, dict)
            )
        else:
            raw = ""
        reasoning_content = message.get("reasoning_content")
        reasoning_length = (
            len(reasoning_content) if isinstance(reasoning_content, str) else 0
        )
        finish_reason = str(choice.get("finish_reason") or "unknown")
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        normalized_usage = {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        }
        for key, value in normalized_usage.items():
            total_usage[key] += value
        attempt_rows.append(
            {
                "attempt": attempt,
                "thinking": effective_effort != "disabled",
                "reasoning_effort": effective_effort,
                "finish_reason": finish_reason,
                "content_length": len(raw),
                "reasoning_content_length": reasoning_length,
                "usage": normalized_usage,
            }
        )
        last_finish_reason = finish_reason
        last_reasoning_length = reasoning_length
        if raw.strip():
            return raw, {
                "stage": stage,
                "model": model,
                "latency_ms": round((time.perf_counter() - started) * 1000),
                "usage": total_usage,
                "raw_response": raw,
                "finish_reason": finish_reason,
                "attempt_count": attempt,
                "request_attempts": attempt_rows,
                "empty_response_retries": attempt - 1,
            }
    trace = {
        "stage": stage,
        "model": model,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "usage": total_usage,
        "raw_response": "",
        "finish_reason": last_finish_reason,
        "attempt_count": len(attempt_rows),
        "request_attempts": attempt_rows,
        "empty_response_retries": max(0, len(attempt_rows) - 1),
    }
    raise EmptyMarkedTranscriptError(
        f"DeepSeek {stage}阶段未返回最终带标记文案："
        f"finish_reason={last_finish_reason}，"
        f"思考内容长度={last_reasoning_length}，"
        f"已自动重试 {max(0, len(attempt_rows) - 1)} 次",
        trace,
    )
