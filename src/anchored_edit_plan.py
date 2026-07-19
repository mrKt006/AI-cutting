from __future__ import annotations

from typing import Any


ANCHORED_PLAN_VERSION = "anchored-edit-plan-v1"

CAPTION_ONLY_PROMPT = """你是中文口播视频的字幕断句规划器。输入已经完成纠错、删词复核和安全编译，只能决定字幕断点。

只返回严格 JSON：
{"version":"anchored-edit-plan-v1","corrections":[],"deletions":[],"caption_ends":["字幕末尾token_id","最后一个token_id"]}

规则：
1. corrections 和 deletions 必须为空；不得再次纠错、删除、补写或改写。
2. caption_ends 必须严格按 token 时间递增并包含最后一个 token。
3. 每条字幕语义自然、可以独立朗读，不拆词、专名、数字单位、英文词、定语与中心词、动词与必要宾语。
4. token_tape 的 u 是真实字体宽度单位。每条字幕尽量不超过 recommended_max_units，绝不能超过 absolute_max_units。
5. p 是真实停顿毫秒，只是断句证据，不是强制段界。输出前检查完整覆盖和硬宽度。
"""


ANCHORED_EDIT_PROMPT = """你是中文口播视频的自动剪辑导演。一次阅读完整 ASR token 时间带，输出最终剪辑指令。

只返回一个严格 JSON 对象，不要代码块、解释或重新抄写完整文案：
{
  "version":"anchored-edit-plan-v1",
  "corrections":[{"start_token_id":"...","end_token_id":"...","source_text":"原文","replacement":"正确文字","confidence":0.97,"reason":"..."}],
  "deletions":[{"start_token_id":"...","end_token_id":"...","source_text":"原文","type":"stutter|false_start|exact_repeat|semantic_repeat|filler|redundant","confidence":0.98,"reason":"..."}],
  "caption_ends":["字幕末尾token_id","最后一个保留token_id"]
}

规则：
1. ASR token 是不可变源数据。只能引用输入中真实存在的 token ID，禁止新增、改写、重排或省略 token。
2. source_text 必须等于 start_token_id 到 end_token_id 连续 token 的逐字拼接。token ID 唯一确定出现位置，source_text 独立验证范围内容；不要返回左右上下文字段。
3. corrections 只修正明确的同音错字、错别字和英文大小写；不得润色或补写 ASR 漏字。replacement 只影响字幕，不删除音视频。
4. deletions 只删除真实口播失败：结巴、填充词、假起始、精确重复、语义重复或无意义赘词。先识别“尝试→停顿/改口→完整重说”链，每条链保留信息最完整的一版。不得删除不可替代的数字、品牌、产品、业务信息和行动指令。
5. caption_ends 是最终字幕末尾 token ID 数组，不是候选。程序不会移动、合并或新增语义断点。先在脑中应用 corrections 和 deletions，再使每条保留字幕语义自然、能独立朗读。
6. token_tape 中 u 是真实字体换算后的宽度单位。每条字幕的 u 累加值尽量不超过 layout.recommended_max_units，绝不能超过 layout.absolute_max_units。不能拆开词语、专名、数字单位、英文词、定语与中心词、状语与谓语、动词与必要宾语；不能让下一条以助词或承接字开头。
7. caption_ends 必须严格按时间递增，不得落在 deletion 内；必须包含最后一个保留 token。删除范围会自然形成字幕边界，不需要在删除内部放 caption end。
8. 相同文字可能出现多次，必须通过 token ID 和左右上下文选择正确的一次。例如两个“每天”只能删除语义上失败的那一遍，不能只删除其中一个“天”。
9. 输出前逐项核对 ID、source_text 和字幕硬上限。宁可不删除，也不要返回无法精确锚定的操作。
"""


def build_anchored_request(
    physical_request: dict[str, Any],
    validation_tokens: list[dict[str, Any]],
) -> dict[str, Any]:
    request_tokens = physical_request.get("tokens", [])
    tape: list[dict[str, Any]] = []
    for index, token in enumerate(validation_tokens):
        constraints = request_tokens[index]
        tape.append(
            {
                "id": str(token.get("id") or ""),
                "t": str(token.get("text") or ""),
                "p": int(constraints.get("pause_after_ms") or 0),
                "u": float(constraints.get("width_units") or 0.0),
            }
        )
    return {
        "version": ANCHORED_PLAN_VERSION,
        "layout": dict(physical_request.get("layout") or {}),
        "token_tape": tape,
    }


def anchored_user_content(request_input: dict[str, Any]) -> str:
    import json

    return (
        "下面是单条视频的完整不可变 ASR token 时间带和当前字幕预设容量。"
        "请输出最终剪辑指令；不要返回完整改写文案。\n"
        + json.dumps(request_input, ensure_ascii=False, separators=(",", ":"))
    )


def normalize_anchored_plan(
    parsed: dict[str, Any],
    tokens: list[dict[str, Any]],
) -> dict[str, Any]:
    if parsed.get("version") != ANCHORED_PLAN_VERSION:
        raise ValueError(f"version 必须是 {ANCHORED_PLAN_VERSION}")
    if not tokens:
        raise ValueError("不可变 ASR 时间带为空")

    token_ids = [str(token.get("id") or "") for token in tokens]
    if not all(token_ids) or len(set(token_ids)) != len(token_ids):
        raise ValueError("ASR token ID 必须非空且全片唯一")
    index_by_id = {token_id: index for index, token_id in enumerate(token_ids)}
    pieces = [str(token.get("text") or "") for token in tokens]

    def require_array(key: str) -> list[Any]:
        value = parsed.get(key)
        if not isinstance(value, list):
            raise ValueError(f"{key} 必须是数组")
        return value

    def resolve_span(item: Any, *, key: str, item_index: int) -> dict[str, Any]:
        if not isinstance(item, dict):
            raise ValueError(f"{key}[{item_index}] 必须是对象")
        start_id = str(item.get("start_token_id") or "")
        end_id = str(item.get("end_token_id") or "")
        if start_id not in index_by_id or end_id not in index_by_id:
            raise ValueError(f"{key}[{item_index}] 引用了不存在的 token ID")
        start_i, end_i = index_by_id[start_id], index_by_id[end_id]
        if end_i < start_i:
            raise ValueError(f"{key}[{item_index}] token 范围顺序错误")
        source_text = "".join(pieces[start_i : end_i + 1])
        if str(item.get("source_text") or "") != source_text:
            raise ValueError(
                f"{key}[{item_index}] source_text 与 token 不一致："
                f"期望“{source_text}”"
            )
        return {**item, "start_i": start_i, "end_i": end_i}

    corrections = [
        resolve_span(item, key="corrections", item_index=index)
        for index, item in enumerate(require_array("corrections"), start=1)
    ]
    deletions = [
        resolve_span(item, key="deletions", item_index=index)
        for index, item in enumerate(require_array("deletions"), start=1)
    ]
    # JSON array order is not semantic. Stable token IDs define the only valid
    # execution order, so normalize harmless model ordering noise locally.
    corrections.sort(key=lambda row: (int(row["start_i"]), int(row["end_i"])))
    deletions.sort(key=lambda row: (int(row["start_i"]), int(row["end_i"])))
    deleted_indices = {
        index
        for row in deletions
        for index in range(int(row["start_i"]), int(row["end_i"]) + 1)
    }

    caption_ends: list[dict[str, int]] = []
    previous_i = -1
    for item_index, item in enumerate(require_array("caption_ends"), start=1):
        token_id = str(item.get("after_token_id") or "") if isinstance(item, dict) else str(item or "")
        if token_id not in index_by_id:
            raise ValueError(f"caption_ends[{item_index}] 引用了不存在的 token ID")
        end_i = index_by_id[token_id]
        if end_i <= previous_i:
            raise ValueError("caption_ends 必须按 token 时间严格递增")
        if end_i in deleted_indices:
            raise ValueError(f"caption_ends[{item_index}] 不能落在 deletion 范围内")
        caption_ends.append({"end_i": end_i})
        previous_i = end_i

    retained_indices = [index for index in range(len(tokens)) if index not in deleted_indices]
    if retained_indices and (not caption_ends or caption_ends[-1]["end_i"] != retained_indices[-1]):
        raise ValueError("caption_ends 必须包含最后一个保留 token")

    return {
        "corrections": corrections,
        "deletions": deletions,
        "caption_ends": caption_ends,
        "allowed_breaks": [],
    }
