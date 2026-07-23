from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any


MARKDOWN_PROTOCOL_VERSION = "anchored-markdown-v2"
MARKDOWN_SEMANTIC_PROMPT_VERSION = "2026-07-23-anchored-markdown-semantic-v5"
MARKDOWN_CAPTION_PROMPT_VERSION = "2026-07-23-boundary-id-caption-v9-single-flash"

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
4. 相似、相邻或出现相同词本身不是删除证据。前句收尾与后句开头、强调、排比、递进、因果、转折、问答，以及同词承担不同句法角色时必须保留。
5. 以“删后是否只剩一版完整命题”为最终检验。删后若改变事实、对象、数量、否定、条件、因果或语气，则拒绝删除；删后只是去掉一次失败尝试，则应删除。
6. “不确定就保留”只适用于确有信息差或语篇作用无法判断的情形，不能用来回避证据充分的口吃、假起始和紧邻重说。
7. 纠错只修正有充分上下文依据的 ASR 错词；禁止润色、改写事实或补写 ASR 漏词。
8. [0.4s] 是真实停顿证据，不是原文，输出时不得复制。停顿帮助判断重启，但没有停顿也可能重说，有停顿也不必然删除。
9. 输出前做两遍检查：第一遍确认所有明显失败版本都已清理；第二遍去掉标记并把纠错取左侧，确认每行与输入原文逐字一致。
10.两句话，意思一样，但有一句更详细补充了更多别的信息，这需要考虑是否是因为前一句说错了，这是后补的一句更完整的话，如果是则需要删除前一句不完整的话。
"""

CAPTION_MARKDOWN_PROMPT = """你是中文口播视频的最终字幕断句导演。你独立完成这一次断句，不存在后续模型替你审校。输入已经完成纠错和删词，是唯一不可改写的事实源。
全文中的 <B数字> 是程序提供的合法字幕边界；<B数字|0.4s> 同时表示该位置有真实停顿。
你只选择边界编号，不复写原文，不返回 JSON，不返回解释。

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
4. 先按实际口播，再按语义断句。带秒数的 B 是真实换气证据，应优先考虑；但停顿落在词组或未完成表达内部时不能机械切开。没有明显停顿而口播很长时，必须在不超过 11 字的前提下选择语义最自然的位置。
5. 禁止拆词、专名、数字单位、修饰语与中心词、介词结构、否定结构、动词与必要宾语。
6. 每张字幕要让观众当下知道“正在表达什么”，但不要求成为完整书面句。话题、时间地点、条件、数量框架和完整名词短语可以独立显示，例如“今年有一批 / 从来不敢出镜的老板”。
7. 连续字幕可以自然承接。只有当前分组会诱导观众先形成错误句法、看到下一张后必须回读修正，才算坏断句；不要因为主谓、动宾或定中关系跨字幕就机械合并。
8. 新步骤、新话题或新动作在口播中重新起句时，应从新字幕开始；不要把“第三步、接下来、最后”等粘在上一动作末尾。
9. 同词重复不等于坏断句。若前后承担不同句法作用或构成强调、递进、对比，必须保持自然表达，例如“播放量从来不是重点 / 重点是客户”。
10. 第一条和最后一条也必须自然；禁止留下孤立代词、助词、词根或无法独立理解的单字。
11. 输出前按所选编号还原全文：逐条复算字符数，结合真实停顿连续朗读相邻两条，并检查最后一条。发现超长、拆词、歧义、回读或孤字就重新选择编号。
"""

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
        capacity_break = visible >= max_characters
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
            if local_index < end and local_pause >= pause_marker_ms:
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
) -> tuple[str, dict[str, int]]:
    """Serialize the immutable transcript once and expose only selectable boundaries."""
    if not tokens:
        return "", {}
    forbidden = forbidden_after_indices or set()
    parts: list[str] = []
    boundary_map: dict[str, int] = {}
    for index, token in enumerate(tokens):
        parts.append(str(token.get("text") or ""))
        if index + 1 >= len(tokens) or index in forbidden:
            continue
        boundary_id = f"B{index + 1}"
        boundary_map[boundary_id] = index
        pause_ms = _pause_after_ms(tokens, index)
        if pause_ms >= pause_marker_ms:
            parts.append(f"<{boundary_id}|{pause_ms / 1000:.1f}s>")
        else:
            parts.append(f"<{boundary_id}>")
    return "".join(parts), boundary_map


def parse_caption_boundary_ids(
    raw: str, boundary_map: dict[str, int]
) -> dict[str, Any]:
    """Parse a finite selection of known boundary IDs without accepting transcript text."""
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
    if value == "NO_BREAK":
        return {
            "caption_ends": [],
            "selected_boundary_ids": [],
            "line_failures": [],
            "line_count": 1,
            "valid_line_count": 1,
            "raw_response": raw,
        }
    pieces = [piece for piece in re.split(r"[\s,，]+", value) if piece]
    selected: list[str] = []
    ends: list[int] = []
    previous = -1
    for piece in pieces:
        if not _BOUNDARY_ID_RE.fullmatch(piece):
            failures.append({
                "line_id": "",
                "reason": f"只允许返回边界编号，发现非法内容“{piece[:40]}”",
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
        "line_count": len(pieces),
        "valid_line_count": len(selected),
        "raw_response": raw,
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
