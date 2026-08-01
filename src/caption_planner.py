from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from caption_prompt_policy import CAPTION_DEPENDENCY_PRINCIPLES
from llm_json_client import (
    SEMANTIC_PAUSE_MARKER_MS,
    SemanticStageError,
    add_usage as _add_usage,
    call_json_with_retry as _call_json_with_retry,
    empty_usage as _empty_usage,
)
from subtitle_layout import MAX_AUTO_CAPTION_CHARACTERS
from subtitle_layout import build_layout_context, measure_text
from subtitle_layout import visible_caption_character_count


CAPTION_WINDOW_VERSION = "caption-lossless-segments-v6"
CAPTION_WINDOW_PROMPT_VERSION = "2026-07-24-lossless-context-segments-v52-context-first"

BOUNDARY_GRADES = {
    "emergency": 1,
    "acceptable": 2,
    "preferred": 3,
    "mandatory": 4,
}
# A 20-token target was too myopic for natural spoken Chinese: the model often
# saw only half of a long sentence and rated a locally plausible but globally
# awkward boundary.  A larger, overlapping context still keeps every returned
# boundary anchored to immutable ASR tokens, while reducing a four-minute
# monologue from roughly thirty model calls to about ten.
CAPTION_TARGET_TOKENS = 64
CAPTION_CONTEXT_TOKENS = 48
CAPTION_PLANNING_MAX_CHARACTERS = MAX_AUTO_CAPTION_CHARACTERS
# A model may return one slightly overlong semantic phrase so the compiler can
# place a physical wrap inside it. Returning dozens of characters as one
# segment, however, means the window did not perform semantic planning at all.
CAPTION_COARSE_SEGMENT_MAX_CHARACTERS = MAX_AUTO_CAPTION_CHARACTERS * 2

CAPTION_WINDOW_PROMPT = """你只负责规划中文口播字幕边界，不改字、不删字、不纠错。
只返回一个 JSON 对象：
{"version":"caption-lossless-segments-v6","segments":[{"text":"从原文逐字复制的连续片段","grade":"mandatory|preferred|acceptable|emergency"}]}

segments 按原文顺序拼接后必须逐字等于 source.plain_text，不得增字、少字、换字或换序。
不要把 <TARGET>、[0.4s]、<UTTERANCE> 等证据标记写入 text；禁止输出索引、解释或其他字段。

每个 segment 最多 source.hard_max_characters 个可见字符，没有例外。英文词、数字单位和连续字母不可拆。
在自然且不超限的前提下使用尽可能少的 segment；通常保持 6–11 字，短于 4 字只用于本身完整的步骤词、回答或强调，不能连续制造碎片。
每个 segment 单独出现时应有可理解的语义骨架，相邻 segment 连续播放时自然。
“可理解”不等于语法成分绝对完整；主谓、动宾、定中或介词结构必要时可以跨相邻字幕，但不能留下“你的、这个、因为、如果”等明显悬空的半截。
全文上下文决定真实关系；停顿和 <UTTERANCE> 都只是弱证据，落在短语内部时语义优先。
并列项、转折双方、步骤和重新起句优先形成清晰边界；多个并列项共用后置动作时，不能把全部并列项放在上一张而只留下孤立动作。
重复的字不一定是口误，本阶段不得删除任何字。

自然主边界标 preferred；明确句义切换标 mandatory；长度所迫但仍可理解标 acceptable；只有没有更自然方案才标 emergency。
source.readable_transcript 提供带停顿的完整上下文，<TARGET> 只标出本窗口负责区域；仍需对整个 source.plain_text 做无损分组。"""

CAPTION_REPAIR_VERSION = "caption-boundary-repair-v1"
CAPTION_REPAIR_PROMPT = """你是中文口播字幕的局部断点修复器。程序已经定位到首个无法生成字幕的位置，并枚举了附近所有真实 token 边界。你不能重写全文，只能从 source.boundary_candidates 中选择边界 ID。

只返回严格 JSON：
{"version":"caption-boundary-repair-v1","choices":[{"id":"B000123","grade":"mandatory|preferred|acceptable|emergency","reason":"为什么左右两侧都可理解"}]}

规则：
1. 至少选择1个候选；只能使用输入中真实存在且未被 forbidden_boundary_ids 禁止的 id，不得自造编号。
2. 对每个候选同时阅读 left 和 right。左边必须已形成可理解的信息框架，不能停在缺少宾语、补语、中心词的动词/介词/数量骨架；右边不能只是补全左边的宾语、中心词或词根。
3. rejected_feedback 是上轮确定性编译器的失败证据。被点名拒绝的旧断点绝不能换个 grade 再返回，必须选择它左侧或右侧更自然的位置。
4. 停顿只作证据，不能覆盖语法。mandatory 仅用于两侧都完整的句义切换；长度所迫但仍可理解的边界标 acceptable 或 emergency。
5. 这是修复首个死点，不要求规划整段字幕，也不要输出 segments、正文、token 文本或未列出的字段。
6. 如果 target_text 超过11个可见字符，必须一次选择足够多的 choices，使首尾及相邻 choice 之间的每个字幕块都不超过11字；不能只修第一个超长点。choices 按正文顺序输出。
"""

CAPTION_SEQUENCE_AUDIT_VERSION = "caption-sequence-audit-v3"
CAPTION_SEQUENCE_AUDIT_PROMPT = """你是中文口播成片字幕的最终连贯性审计员。输入是已经通过字数、像素、逐字覆盖和词组保护的最终字幕序列。你只检查语义断句，不改字、不删字，也不评价文案内容。

只返回严格 JSON：
{"version":"caption-sequence-audit-v3","issues":[{"type":"misplaced_boundary|missing_boundary","category":"lexical_split|dangling_function|forced_misread|merged_clauses","caption_number":12,"confidence":0.98,"reason":"当前断点会怎样造成明确误读"}]}

规则：
1. 硬上限是11字，连续字幕天然允许语义跨条承接。每条不必是完整书面句，也不要求脱离前后文独立成立。
2. 话题、主语、时间、地点、条件、数量框架、枚举项和名词短语都可以单独成为一张信息卡。仅仅“还缺谓语/宾语/下文”绝不是错误；只要观众按顺序读下一条时不会先形成错误理解，就不要报告。
3. misplaced_boundary 只用于硬断裂：lexical_split=拆开词或数字单位；dangling_function=把“以及、为了、因为、的”等功能成分悬空；forced_misread=当前分组会先诱导出错误句法并迫使回读。不能因为主谓、动宾、定中关系跨字幕就自动判错。
4. missing_boundary 只用于 merged_clauses：一条内粘了两个明确独立的信息或动作；不是为了追求短句。
5. caption_number 从1开始。misplaced_boundary 不能指向最后一条。confidence 只有在确定会误读时才能达到0.97；审美偏好、两可或只是略显不完整必须低于0.97。
6. 如果理由中出现“边界正确、可接受、没问题、不需要调整”等结论，就绝对不能输出该 issue。不得一边说当前正确一边上报。
7. source.captions 包含只读上下文；只报告 caption_number 属于 source.target_caption_numbers 的问题。必须检查所有目标，不得只报前几个问题。
"""

CAPTION_SEQUENCE_REPAIR_VERSION = "caption-sequence-choice-v5"
CAPTION_SEQUENCE_REPAIR_PROMPT = """你是中文口播字幕的局部断句复核员。程序只负责指出当前边界的确定性风险，并枚举所有可执行候选；最终断法由你结合口播上下文选择。每个候选都通过逐字覆盖、11字上限、token边界和词组保护。你不能自己重写字幕，只能选择候选编号。
只返回一个 JSON 对象：
{"version":"caption-sequence-choice-v5","repair_id":"R0027-split","choice_id":"P003|KEEP_CURRENT","confidence":0.98,"reason":"为什么这个选择最不容易让观众误读"}

规则：
1. repair_id 必须逐字复制输入的 repair_id，用于证明回答属于当前修复任务。先通读 source.context_before、current_segments 和 context_after，理解这几张字幕连续播放时的真实表达，再逐个比较 source.candidates。
2. 不得输出列表外的编号或正文。候选中的文字、token、停顿与 prosody_strength 均为只读证据；声音证据不能覆盖语义。
3. 连续字幕允许语义承接；“今年有一批 / 从来不敢出镜的老板”是自然承接，不要求每张成为完整书面句。但每张都必须建立可理解的信息框架，不能切成“这是一 / 段很长的文字”。
4. 优先消除词中断开、数字单位断开、两字以内残片、悬空功能词，以及会让观众先形成错误理解再回读的断法。
5. source.must_change=true 表示当前边界已被确定性验证为不可接受，此时禁止 KEEP_CURRENT，必须选择一个候选。must_change=false 时，如果所有候选都更差才可 KEEP_CURRENT。
6. 选择后逐张朗读候选，并检查它与前后上下文的衔接；不能只是让字数更平均。候选不拆词且两侧可理解时，medium/strong 韵律边界必须优先于无停顿边界。confidence 表示你对该候选优于当前断法的把握，理由必须比较修复前后。
"""


CAPTION_SEQUENCE_BATCH_REPAIR_VERSION = "caption-sequence-batch-choice-v6"
CAPTION_SEQUENCE_BATCH_REPAIR_PROMPT = """你是中文口播字幕的批量断句修复导演。
程序已经一次性找出本片所有确定性断句问题，并为每个问题枚举了可执行候选。你必须在同一个回答里完成全部任务；不要重写原文或边界列表，只能为每个 repair_id 选择一个候选 choice_id。

只返回严格 JSON：
{"version":"caption-sequence-batch-choice-v6","decisions":[{"repair_id":"R0003-split","choice_id":"P002|KEEP_CURRENT","confidence":0.98,"reason":"修复后左右字幕都形成自然的信息单元"}]}

硬规则：
1. decisions 必须与 source.tasks 一一对应：不能漏项、重复、增加任务或改变顺序。
2. repair_id 和 choice_id 必须逐字复制当前任务中真实存在的编号。source.must_change=true 时禁止 KEEP_CURRENT；false 时若当前断法比所有候选更自然，可以选择 KEEP_CURRENT。
3. 先通读 source.full_transcript 和 source.current_captions，再逐题看局部上下文、问题原因及候选。不同任务独立选择，不能因为前面任务多就忽略后面的任务。
4. 候选已经通过逐字覆盖、token 边界、11字上限和真实像素检查；boundary_end_ids 可在 boundary_evidence 中查到停顿和韵律。soft_risks 只是程序发现的语义提醒，不是否决结论。你必须结合全文、停顿与韵律独立判断，不得因为候选带有 soft_risks 就拒绝选择。
5. 必须逐个比较当前任务的全部候选，候选编号和排列顺序不代表质量；禁止默认选择 P001 或第一个候选。
6. 先恢复连续口播的完整句法，再比较边界。禁止拆开动词与完成当前动作所必需的宾语，也禁止把该宾语误接成下一张字幕的主语。例如“你自然而然找到我们 / 很简单”优于“你自然而然找到 / 我们很简单”。
7. 优先选择不会拆词、不会留下孤立语气词或结构词、不会制造错误预读，而且左右两张字幕都自然的方案。真实停顿和韵律是重要证据，但不得压过词义或明显错误的语法结构。
8. 当多个候选语义和句法同样自然时，优先选择 medium/strong 韵律或更长真实停顿所在的边界，不要为了字数平均选择 pause=0ms、prosody=none 的弱边界。
9. 不追求平均字数。长短可以不均，只要每张字幕表达清楚、跟实际口播节奏相配。
10. 输出前按 source.tasks 的顺序逐项点名检查一遍，确保最后一个任务也已回答。""" + "\n\n" + CAPTION_DEPENDENCY_PRINCIPLES


def plan_caption_windows(
    tokens: list[dict[str, Any]],
    *,
    layout: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
    include_debug: bool = False,
    prompt_override: str = "",
    repair_feedback: str = "",
    reasoning_effort: str = "disabled",
) -> dict[str, Any]:
    started = time.perf_counter()
    windows = _build_caption_windows(tokens)
    focus_token = _repair_focus_token(repair_feedback)
    forbidden_repair_boundaries: set[int] = set()
    if focus_token is not None:
        candidate_start = max(0, focus_token)
        candidate_end = min(len(tokens) - 2, focus_token + MAX_AUTO_CAPTION_CHARACTERS - 1)
        context_start = max(0, candidate_start - CAPTION_CONTEXT_TOKENS)
        context_end = min(len(tokens) - 1, candidate_end + 1 + CAPTION_CONTEXT_TOKENS)
        forbidden_repair_boundaries = {
            int(value)
            for value in re.findall(r"token\s+(\d+)：", repair_feedback)
        }
        candidates = _boundary_candidates(
            tokens,
            candidate_start,
            candidate_end,
            context_start_i=context_start,
            context_end_i=context_end,
        )
        windows = [{
            "window_id": "REPAIR001",
            "target_start_i": candidate_start,
            "target_end_i": candidate_end,
            "accepted_start_i": candidate_start,
            "accepted_end_i": candidate_end,
            "context_start_i": context_start,
            "context_end_i": context_end,
            "anchor_map": {},
            "public": {
                "window_id": "REPAIR001",
                "target_text": "".join(
                    str(token.get("text") or "")
                    for token in tokens[candidate_start : candidate_end + 2]
                ),
                "context_before": "".join(
                    str(token.get("text") or "")
                    for token in tokens[context_start:candidate_start]
                ),
                "context_after": "".join(
                    str(token.get("text") or "")
                    for token in tokens[candidate_end + 2 : context_end + 1]
                ),
                "boundary_candidates": candidates,
                "forbidden_boundary_ids": [
                    f"B{index:06d}" for index in sorted(forbidden_repair_boundaries)
                ],
                "rejected_feedback": repair_feedback[:1800],
                "business_terms": [],
            },
        }]
    usage = _empty_usage()
    calls: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    failed_attempts = 0
    fatal_error = ""
    boundaries: dict[int, dict[str, Any]] = {}

    def analyze_window(window: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rating_start_i = int(window["accepted_start_i"])
        rating_end_i = min(int(window["accepted_end_i"]), len(tokens) - 2)
        is_repair = focus_token is not None
        if is_repair:
            source = {
                **window["public"],
                "layout": {
                    "hard_max_characters": MAX_AUTO_CAPTION_CHARACTERS,
                    "hard_width_px": round(float(layout.get("hard_width_px") or 0), 1),
                },
                "repair_feedback": repair_feedback[:2000],
            }
        else:
            source = {
                "window_id": window["window_id"],
                "plain_text": "".join(
                    str(tokens[index].get("text") or "")
                    for index in range(
                        rating_start_i,
                        rating_end_i + 2,
                    )
                ),
                "readable_transcript": str(window["public"].get("readable_transcript") or ""),
                "target_text": str(window["public"].get("target_text") or ""),
                "hard_max_characters": CAPTION_PLANNING_MAX_CHARACTERS,
            }
        system_prompt = (
            CAPTION_REPAIR_PROMPT
            if is_repair
            else (prompt_override.strip() or CAPTION_WINDOW_PROMPT)
        )
        if is_repair:
            validator = lambda value: normalize_caption_repair_response(
                value,
                window["public"].get("boundary_candidates") or [],
                forbidden_repair_boundaries,
                window_id=window["window_id"],
            )
        else:
            validator = lambda value: normalize_caption_window_response(
                value,
                tokens,
                anchors=window["anchor_map"],
                # One extra token is included so the model can express the
                # final accepted boundary after rating_end_i. Surrounding
                # overlap remains available only in readable_transcript.
                allowed_range=(rating_start_i, rating_end_i + 1),
                # Overlap is read-only evidence. Accepting its boundaries makes
                # a context edge look like the end of a word and leaks
                # contradictory duplicate decisions into the global path.
                # Every internal boundary belongs to exactly one target range.
                accepted_range=(rating_start_i, rating_end_i),
                window_id=window["window_id"],
                skip_invalid_breaks=True,
            )
        payload, call = _call_json_with_retry(
            base_url,
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            user_payload={
                "version": CAPTION_REPAIR_VERSION if is_repair else CAPTION_WINDOW_VERSION,
                "source": source,
            },
            timeout=timeout,
            # Keep the production default non-thinking for compatibility, but
            # allow the diagnostics runner to A/B the exact same immutable
            # transcript with thinking enabled.  This isolates model reasoning
            # from ASR, semantic edits, layout and rendering variables.
            reasoning_effort=reasoning_effort,
            validator=validator,
            max_attempts=2 if is_repair else 3,
            retry_feedback_chars=1800,
        )
        return validator(payload), call

    with ThreadPoolExecutor(max_workers=max(1, min(6, len(windows)))) as executor:
        futures = [(window, executor.submit(analyze_window, window)) for window in windows]
    for window, future in futures:
        try:
            rows, call = future.result()
            calls.append(call)
            usage = _add_usage(usage, call.get("usage") or {})
            for row in rows:
                after_i = int(row["after_i"])
                previous = boundaries.get(after_i)
                if previous is None:
                    boundaries[after_i] = {
                        **row,
                        "support_count": 1,
                        "mandatory_votes": 1 if row.get("grade") == "mandatory" else 0,
                    }
                    continue
                previous["support_count"] = int(previous.get("support_count") or 1) + 1
                previous["mandatory_votes"] = int(previous.get("mandatory_votes") or 0) + (
                    1 if row.get("grade") == "mandatory" else 0
                )
                if int(row.get("score", 0)) > int(previous.get("score", 0)):
                    support_count = previous["support_count"]
                    mandatory_votes = previous["mandatory_votes"]
                    previous.update(row)
                    previous["support_count"] = support_count
                    previous["mandatory_votes"] = mandatory_votes
        except SemanticStageError as exc:
            if exc.fatal and not fatal_error:
                fatal_error = str(exc)
            usage = _add_usage(usage, exc.usage)
            failed_attempts += exc.attempt_count
            failures.append({
                "window_id": window["window_id"],
                "reason": str(exc)[:1000],
                "raw_response": str(exc.raw_response)[:4000],
            })

    for row in boundaries.values():
        if row.get("grade") == "mandatory":
            row["model_grade"] = "mandatory"
            if (
                int(row.get("support_count") or 1) >= 2
                and int(row.get("mandatory_votes") or 0) >= 1
            ):
                row["reason"] = "两个以上重叠上下文共同支持，且至少一个确认完整句义切换"
            else:
                # A single context view may overstate a locally attractive
                # boundary. Only overlapping support may make it compulsory.
                row["grade"] = "preferred"
                row["score"] = BOUNDARY_GRADES["preferred"]
                row["reason"] = "单窗口强边界降为高优先候选，等待重叠上下文或确定性证据"

    last_i = len(tokens) - 1

    def overlong_boundary_gaps() -> list[tuple[int, int]]:
        gaps: list[tuple[int, int]] = []
        cursor = 0
        for end_i in sorted({*boundaries.keys(), last_i}):
            if end_i < cursor:
                continue
            text = "".join(str(token.get("text") or "") for token in tokens[cursor : end_i + 1]).strip()
            if visible_caption_character_count(text) > MAX_AUTO_CAPTION_CHARACTERS:
                gaps.append((cursor, end_i))
            cursor = end_i + 1
        return gaps

    def repair_gap(
        gap: tuple[int, int], *, repair_round: int, repair_index: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        start_i, end_i = gap
        context_start = max(0, start_i - CAPTION_CONTEXT_TOKENS)
        context_end = min(len(tokens) - 1, end_i + CAPTION_CONTEXT_TOKENS)
        candidates = _boundary_candidates(
            tokens,
            start_i,
            max(start_i, end_i - 1),
            context_start_i=context_start,
            context_end_i=context_end,
        )
        window_id = f"G{repair_round:02d}-{repair_index:03d}"
        source = {
            "window_id": window_id,
            "target_text": "".join(str(token.get("text") or "") for token in tokens[start_i : end_i + 1]),
            "context_before": "".join(
                str(token.get("text") or "") for token in tokens[context_start:start_i]
            ),
            "context_after": "".join(
                str(token.get("text") or "") for token in tokens[end_i + 1 : context_end + 1]
            ),
            "boundary_candidates": candidates,
            "forbidden_boundary_ids": [],
            "rejected_feedback": (
                f"token {start_i}-{end_i} 之间没有足够边界；必须一次选足够多的断点，"
                f"使每块不超过 {MAX_AUTO_CAPTION_CHARACTERS} 字"
            ),
            "business_terms": [],
        }
        payload, call = _call_json_with_retry(
            base_url,
            api_key=api_key,
            model=model,
            system_prompt=CAPTION_REPAIR_PROMPT,
            user_payload={"version": CAPTION_REPAIR_VERSION, "source": source},
            timeout=timeout,
            reasoning_effort="disabled",
            validator=lambda value: normalize_caption_repair_response(
                value, candidates, set(), window_id=window_id
            ),
        )
        return normalize_caption_repair_response(
            payload, candidates, set(), window_id=window_id
        ), call

    # Repair every overlong AI micro-block together instead of iterating over
    # one global dead point at a time. Two bounded rounds handle a model that
    # supplies only part of the required choices in its first response, while
    # independent gaps run concurrently.
    for repair_round in (range(1, 3) if focus_token is None and not fatal_error else range(0)):
        repair_gaps = overlong_boundary_gaps()
        if not repair_gaps:
            break
        with ThreadPoolExecutor(max_workers=max(1, min(6, len(repair_gaps)))) as executor:
            repair_futures = [
                (gap, executor.submit(repair_gap, gap, repair_round=repair_round, repair_index=index))
                for index, gap in enumerate(repair_gaps, start=1)
            ]
        added = 0
        for gap, future in repair_futures:
            try:
                rows, call = future.result()
                calls.append(call)
                usage = _add_usage(usage, call.get("usage") or {})
                for row in rows:
                    after_i = int(row["after_i"])
                    if after_i in boundaries:
                        continue
                    repair_grade = str(row.get("grade") or "acceptable")
                    if repair_grade == "mandatory":
                        # This call exists because of physical length. Without
                        # independent window consensus it may nominate a useful
                        # boundary, but it must not force an extra caption.
                        repair_grade = "preferred"
                    boundaries[after_i] = {
                        **row,
                        "grade": repair_grade,
                        "score": BOUNDARY_GRADES[repair_grade],
                        "support_count": 1,
                        "mandatory_votes": 0,
                        "proactive_gap_repair": True,
                    }
                    added += 1
            except SemanticStageError as exc:
                if exc.fatal and not fatal_error:
                    fatal_error = str(exc)
                usage = _add_usage(usage, exc.usage)
                failed_attempts += exc.attempt_count
                failures.append({
                    "window_id": f"gap-{gap[0]}-{gap[1]}",
                    "reason": str(exc)[:1000],
                    "raw_response": str(exc.raw_response)[:4000],
                })
        if not added:
            break

    path_error = fatal_error or _caption_path_error(tokens, boundaries)
    allowed_ends = [
        {
            "after_i": after_i,
            "grade": str(boundaries[after_i]["grade"]),
            "score": int(boundaries[after_i]["score"]),
            "reason": str(boundaries[after_i].get("reason") or "")[:300],
            "support_count": int(boundaries[after_i].get("support_count") or 1),
            "mandatory_votes": int(boundaries[after_i].get("mandatory_votes") or 0),
        }
        for after_i in sorted(boundaries)
        if after_i < last_i
    ]
    result = {
        "version": CAPTION_WINDOW_VERSION,
        "status": "failed" if path_error else "ok",
        "reason": path_error,
        "corrections": [],
        "deletions": [],
        # One physical range is intentional. The materializer may split it only
        # at AI-rated semantic boundaries listed in allowed_breaks.
        "caption_ends": [last_i],
        "allowed_breaks": allowed_ends,
        "boundaries": [boundaries[index] for index in sorted(boundaries)],
        "window_failures": failures,
        "usage": usage,
        "api_calls": sum(int(call.get("attempt_count") or 1) for call in calls) + failed_attempts,
        "prompt_version": CAPTION_WINDOW_PROMPT_VERSION,
        "window_count": len(windows),
        "latency_ms": round((time.perf_counter() - started) * 1000),
    }
    if fatal_error:
        result["failure_kind"] = "external_dependency"
    if include_debug:
        result["decision_traces"] = calls
        result["debug_request"] = {
            "version": CAPTION_WINDOW_VERSION,
            "layout": layout,
            "windows": [window["public"] for window in windows],
        }
    return result


def normalize_caption_window_response(
    parsed: dict[str, Any],
    tokens: list[dict[str, Any]],
    *,
    anchors: dict[str, dict[str, Any]],
    allowed_range: tuple[int, int],
    accepted_range: tuple[int, int] | None = None,
    window_id: str,
    skip_invalid_breaks: bool = False,
) -> list[dict[str, Any]]:
    response_version = str(parsed.get("version") or "")
    ratings = parsed.get("ratings")
    if response_version in {"caption-boundary-ratings-v5", "caption-boundary-ratings-v3"} and isinstance(ratings, str):
        rating_start = int((accepted_range or allowed_range)[0])
        candidate_end = min(int((accepted_range or allowed_range)[1]), len(tokens) - 2)
        expected_count = max(0, candidate_end - rating_start + 1)
        if len(ratings) != expected_count:
            raise ValueError(
                f"ratings 长度必须等于 boundary_candidates：期望 {expected_count}，实际 {len(ratings)}"
            )
        allowed_digits = "01234" if response_version == "caption-boundary-ratings-v5" else "0123"
        if any(value not in allowed_digits for value in ratings):
            raise ValueError("ratings 只能包含 " + "、".join(allowed_digits))
        grade_by_digit = {
            "1": "emergency", "2": "acceptable", "3": "preferred", "4": "mandatory",
        }
        return [
            {
                "after_i": rating_start + offset,
                "boundary_id": f"B{rating_start + offset:06d}",
                "grade": grade_by_digit[value],
                "score": int(value),
                "reason": "DeepSeek 目标区间逐边界评级",
                "window_id": window_id,
            }
            for offset, value in enumerate(ratings)
            if value != "0"
        ]

    # The current protocol and v2 both use lossless exact-copy chunks. V2 is
    # kept read-only so historical AI-lab traces remain inspectable.
    if response_version not in {CAPTION_WINDOW_VERSION, "caption-boundary-ratings-v4", "caption-boundary-ratings-v2"}:
        raise ValueError(f"version 必须是 {CAPTION_WINDOW_VERSION}")
    segments = parsed.get("segments")
    if isinstance(segments, list):
        if not segments:
            raise ValueError("segments 不能为空")
        plain_text = "".join(
            str(token.get("text") or "")
            for token in tokens[int(allowed_range[0]) : int(allowed_range[1]) + 1]
        )
        parts: list[tuple[str, str]] = []
        for item_index, item in enumerate(segments, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"segments[{item_index}] 必须是对象")
            text = str(item.get("text") or "")
            grade = str(item.get("grade") or "")
            if not text:
                raise ValueError(f"segments[{item_index}] text 为空")
            if grade not in BOUNDARY_GRADES:
                raise ValueError(f"segments[{item_index}] grade 无效")
            parts.append((text, grade))
        copied = "".join(text for text, _grade in parts)
        if copied != plain_text:
            mismatch = next(
                (index for index, (left, right) in enumerate(zip(copied, plain_text)) if left != right),
                min(len(copied), len(plain_text)),
            )
            raise ValueError(
                f"segments 拼接后必须逐字等于 plain_text：字符 {mismatch} 不一致"
            )
        runaway_segments = [
            (item_index, text, visible_caption_character_count(text))
            for item_index, (text, _grade) in enumerate(parts, start=1)
            if visible_caption_character_count(text) > CAPTION_COARSE_SEGMENT_MAX_CHARACTERS
        ]
        if runaway_segments:
            detail = "、".join(
                f"segments[{item_index}]={count}字"
                for item_index, _text, count in runaway_segments[:3]
            )
            raise ValueError(
                f"字幕语义粗分组上限为 {CAPTION_COARSE_SEGMENT_MAX_CHARACTERS} 字；{detail}。"
                "这表示本窗口没有执行分组，请按完整短语重新拆分"
            )
        # The model owns coarse semantic grouping.  A group may exceed the
        # physical caption capacity by a bounded amount; the deterministic
        # compiler later wraps it at validated token/word boundaries. A small
        # overflow preserves 12-character phrases without accepting an entire
        # failed window as one pseudo-segment.
        token_end_by_char: dict[int, int] = {}
        character_cursor = 0
        for token_index in range(int(allowed_range[0]), int(allowed_range[1]) + 1):
            character_cursor += len(str(tokens[token_index].get("text") or ""))
            token_end_by_char[character_cursor] = token_index
        result: list[dict[str, Any]] = []
        character_cursor = 0
        accepted_start, accepted_end = accepted_range or allowed_range
        for item_index, (text, grade) in enumerate(parts[:-1], start=1):
            character_cursor += len(text)
            if character_cursor not in token_end_by_char:
                raise ValueError(f"segments[{item_index}] 在 ASR token 内部断开")
            after_i = token_end_by_char[character_cursor]
            if not (int(accepted_start) <= after_i <= int(accepted_end)):
                continue
            if after_i >= len(tokens) - 1:
                continue
            result.append({
                "after_i": after_i,
                "grade": grade,
                "score": BOUNDARY_GRADES[grade],
                "reason": (
                    "DeepSeek 微块超过规划上限，已保留其外部边界并等待局部补点"
                    if visible_caption_character_count(text) > CAPTION_PLANNING_MAX_CHARACTERS
                    else "DeepSeek 短窗口逐字语义分块"
                ),
                "planning_overflow": (
                    visible_caption_character_count(text) > CAPTION_PLANNING_MAX_CHARACTERS
                ),
                "window_id": window_id,
            })
        try:
            from llm_analysis import _lexical_protected_breaks

            range_tokens = [
                str(tokens[index].get("text") or "")
                for index in range(int(allowed_range[0]), int(allowed_range[1]) + 1)
            ]
            local_protected, _source = _lexical_protected_breaks(range_tokens)
            protected_breaks = {
                int(allowed_range[0]) + index for index in local_protected
            }
        except (ImportError, AttributeError):
            protected_breaks = set()
        numeric_units = (
            "块", "元", "万", "亿", "家", "个", "条", "次", "年", "月", "日", "号",
            "点", "分", "秒", "岁", "米", "斤", "杯", "张", "台", "套", "份", "名", "位",
            "款", "期", "折", "倍", "%", "％",
        )
        validated_rows: list[dict[str, Any]] = []
        for row_index, row in enumerate(result, start=1):
            after_i = int(row["after_i"])
            left_piece = str(tokens[after_i].get("text") or "")
            right_piece = str(tokens[after_i + 1].get("text") or "")
            invalid_reason = ""
            if after_i in protected_breaks:
                invalid_reason = "在词语或固定短语内部断开"
            elif right_piece[:1] in {"的", "地", "得", "了", "过", "着"}:
                invalid_reason = "使下一条以依附助词开头"
            elif left_piece[-1:].isdigit() and right_piece.startswith(numeric_units):
                invalid_reason = "拆开了数字与单位"
            if invalid_reason:
                if skip_invalid_breaks:
                    continue
                raise ValueError(f"segments[{row_index}] {invalid_reason}")
            validated_rows.append(row)
        return validated_rows

    # Read-only compatibility with responses created while the rated-boundary
    # contract was being introduced.
    values = parsed.get("breaks")
    if not isinstance(values, list):
        raise ValueError("breaks 必须是数组")
    result: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item_index, item in enumerate(values, start=1):
        try:
            if not isinstance(item, dict):
                raise ValueError(f"breaks[{item_index}] 必须是对象")
            anchor_id = str(item.get("anchor") or "")
            if anchor_id not in anchors:
                raise ValueError(f"breaks[{item_index}] anchor 不存在：{anchor_id}")
            end_text = str(item.get("end_text") or "")
            if not end_text:
                raise ValueError(f"breaks[{item_index}] end_text 为空")
            occurrence = int(item.get("occurrence") or 1)
            if occurrence < 1:
                raise ValueError(f"breaks[{item_index}] occurrence 必须从1开始")
            grade = str(item.get("grade") or "")
            # Read-only compatibility for the immediately preceding prompt
            # contract. New production responses must use grade.
            if not grade and str(item.get("strength") or "") in {"strong", "allowed"}:
                grade = "preferred" if item.get("strength") == "strong" else "acceptable"
            if grade not in BOUNDARY_GRADES:
                raise ValueError(f"breaks[{item_index}] grade 无效")
            anchor = anchors[anchor_id]
            matches = _find_spans(
                tokens,
                end_text,
                anchor_start=int(anchor["start_i"]),
                anchor_end=int(anchor["end_i"]),
                search_end=int(allowed_range[1]),
            )
            if occurrence <= len(matches):
                start_i, after_i = matches[occurrence - 1]
            else:
                # 锚点只是压缩后的定位提示。模型偶尔会选择短语跨过的
                # 锚点，而非短语首字所在锚点；只要文字能在同一窗口中
                # 逐字匹配，就可以无歧义地恢复为本地 token 边界。
                global_matches = _find_spans(
                    tokens,
                    end_text,
                    anchor_start=int(allowed_range[0]),
                    anchor_end=int(allowed_range[1]),
                    search_end=int(allowed_range[1]),
                )
                if not global_matches:
                    raise ValueError(f"breaks[{item_index}] 在窗口内找不到逐字匹配：{end_text}")
                anchor_center = (int(anchor["start_i"]) + int(anchor["end_i"])) / 2
                start_i, after_i = min(
                    global_matches,
                    key=lambda span: (abs(span[0] - anchor_center), span[0]),
                )
            if not (int(allowed_range[0]) <= start_i <= after_i <= int(allowed_range[1])):
                raise ValueError(f"breaks[{item_index}] 超出当前窗口")
        except (TypeError, ValueError):
            if skip_invalid_breaks:
                continue
            raise
        if after_i in seen:
            continue
        seen.add(after_i)
        result.append({
            "after_i": after_i,
            "anchor": anchor_id,
            "end_text": end_text,
            "occurrence": occurrence,
            "grade": grade,
            "score": BOUNDARY_GRADES[grade],
            "reason": str(item.get("reason") or "")[:300],
            "window_id": window_id,
        })
    return sorted(result, key=lambda row: int(row["after_i"]))


def normalize_caption_repair_response(
    parsed: dict[str, Any],
    candidates: list[dict[str, Any]],
    forbidden_after_indices: set[int],
    *,
    window_id: str,
) -> list[dict[str, Any]]:
    if str(parsed.get("version") or "") != CAPTION_REPAIR_VERSION:
        raise ValueError(f"version 必须是 {CAPTION_REPAIR_VERSION}")
    values = parsed.get("choices")
    if not isinstance(values, list) or not values:
        raise ValueError("choices 必须是至少包含1项的数组")
    by_id = {str(item.get("id") or ""): item for item in candidates}
    result: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item_index, item in enumerate(values, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"choices[{item_index}] 必须是对象")
        boundary_id = str(item.get("id") or "")
        candidate = by_id.get(boundary_id)
        if candidate is None:
            raise ValueError(f"choices[{item_index}] 引用了未枚举的边界：{boundary_id}")
        after_i = int(boundary_id[1:])
        if after_i in forbidden_after_indices:
            raise ValueError(f"choices[{item_index}] 重复了已被拒绝的边界：{boundary_id}")
        grade = str(item.get("grade") or "")
        if grade not in BOUNDARY_GRADES:
            raise ValueError(f"choices[{item_index}] grade 无效")
        if after_i in seen:
            continue
        seen.add(after_i)
        result.append({
            "after_i": after_i,
            "boundary_id": boundary_id,
            "grade": grade,
            "score": BOUNDARY_GRADES[grade],
            "reason": str(item.get("reason") or "DeepSeek 局部边界修复")[:300],
            "window_id": window_id,
            "repair_choice": True,
        })
    return sorted(result, key=lambda row: int(row["after_i"]))


def normalize_caption_sequence_audit(
    parsed: dict[str, Any], captions: list[dict[str, Any]]
) -> dict[str, Any]:
    if str(parsed.get("version") or "") != CAPTION_SEQUENCE_AUDIT_VERSION:
        raise ValueError(f"version 必须是 {CAPTION_SEQUENCE_AUDIT_VERSION}")
    values = parsed.get("issues")
    if not isinstance(values, list):
        raise ValueError("issues 必须是数组")
    issues: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for item_index, item in enumerate(values, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"issues[{item_index}] 必须是对象")
        issue_type = str(item.get("type") or "")
        if issue_type not in {"misplaced_boundary", "missing_boundary"}:
            raise ValueError(f"issues[{item_index}] type 无效")
        try:
            caption_number = int(item.get("caption_number"))
            confidence = float(item.get("confidence"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"issues[{item_index}] 编号或置信度无效") from exc
        if caption_number < 1 or caption_number > len(captions):
            raise ValueError(f"issues[{item_index}] caption_number 越界")
        if issue_type == "misplaced_boundary" and caption_number >= len(captions):
            raise ValueError(f"issues[{item_index}] 最后一条之后不存在边界")
        if not 0 <= confidence <= 1:
            raise ValueError(f"issues[{item_index}] confidence 越界")
        reason = str(item.get("reason") or "")[:500]
        folded_reason = reason.casefold()
        if any(
            marker in folded_reason
            for marker in (
                "无问题", "没问题", "无需", "不需要", "可接受", "不必要",
                "边界合理", "边界正确", "当前正确", "无需调整", "不应报告", "所以不报", "不报",
                "not an issue", "no issue", "acceptable", "not necessary",
            )
        ):
            continue
        category = str(item.get("category") or "")
        valid_categories = (
            {"lexical_split", "dangling_function", "forced_misread"}
            if issue_type == "misplaced_boundary"
            else {"merged_clauses"}
        )
        if category not in valid_categories:
            raise ValueError(f"issues[{item_index}] category 与 type 不匹配")
        key = (issue_type, caption_number)
        if key in seen:
            continue
        seen.add(key)
        issues.append({
            "type": issue_type,
            "caption_number": caption_number,
            "confidence": confidence,
            "reason": reason,
            "category": category,
        })
    return {
        "version": CAPTION_SEQUENCE_AUDIT_VERSION,
        "issues": issues,
        "actionable_issues": [row for row in issues if float(row["confidence"]) >= 0.97],
    }


def audit_caption_sequence(
    captions: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
    reasoning_effort: str = "disabled",
) -> dict[str, Any]:
    started = time.perf_counter()
    public_captions = [
        {
            "caption_number": index,
            "start_i": int(row.get("source_indices", [0, 0])[0]),
            "end_i": int(row.get("source_indices", [0, 0])[-1]),
            "text": str(row.get("display_text") or row.get("text") or ""),
        }
        for index, row in enumerate(captions, start=1)
    ]
    # The auditor returns only compact issue IDs/categories; twelve targets
    # retain sentence context without turning a long video into one huge call.
    target_size = 12
    context_size = 4
    windows: list[tuple[int, int, list[dict[str, Any]]]] = []
    for target_start in range(0, len(public_captions), target_size):
        target_end = min(len(public_captions), target_start + target_size)
        context_start = max(0, target_start - context_size)
        context_end = min(len(public_captions), target_end + context_size)
        windows.append((target_start, target_end, public_captions[context_start:context_end]))

    def audit_window(
        target_start: int,
        target_end: int,
        context_rows: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        target_numbers = list(range(target_start + 1, target_end + 1))
        payload, call = _call_json_with_retry(
            base_url,
            api_key=api_key,
            model=model,
            system_prompt=CAPTION_SEQUENCE_AUDIT_PROMPT,
            user_payload={
                "version": CAPTION_SEQUENCE_AUDIT_VERSION,
                "source": {
                    "captions": context_rows,
                    "target_caption_numbers": target_numbers,
                },
            },
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            validator=lambda value: normalize_caption_sequence_audit(value, captions),
            max_attempts=2,
            retry_feedback_chars=1000,
        )
        normalized = normalize_caption_sequence_audit(payload, captions)
        normalized["issues"] = [
            row for row in normalized["issues"]
            if int(row["caption_number"]) in target_numbers
        ]
        return normalized, call

    usage = _empty_usage()
    calls: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    issue_map: dict[tuple[str, int], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(6, len(windows)))) as executor:
        futures = [
            (
                target_start,
                target_end,
                executor.submit(audit_window, target_start, target_end, context_rows),
            )
            for target_start, target_end, context_rows in windows
        ]
    for target_start, target_end, future in futures:
        try:
            normalized, call = future.result()
            calls.append(call)
            usage = _add_usage(usage, call.get("usage") or {})
            for row in normalized.get("issues") or []:
                key = (str(row["type"]), int(row["caption_number"]))
                previous = issue_map.get(key)
                if previous is None or float(row["confidence"]) > float(previous["confidence"]):
                    issue_map[key] = row
        except SemanticStageError as exc:
            usage = _add_usage(usage, exc.usage)
            failures.append({
                "target_caption_numbers": [target_start + 1, target_end],
                "reason": str(exc)[:1200],
            })
    issues = sorted(
        issue_map.values(), key=lambda row: (int(row["caption_number"]), str(row["type"]))
    )
    return {
        "version": CAPTION_SEQUENCE_AUDIT_VERSION,
        "issues": issues,
        "actionable_issues": [row for row in issues if float(row["confidence"]) >= 0.97],
        "usage": usage,
        "api_calls": sum(int(call.get("attempt_count") or 1) for call in calls),
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "model": model,
        "decision_traces": calls,
        "window_count": len(windows),
        "window_failures": failures,
        "complete": not failures,
    }


def detect_caption_sequence_risks(
    tokens: list[dict[str, Any]],
    captions: list[dict[str, Any]],
    *,
    ignored_boundary_ends: set[int] | None = None,
    hard_width_px: float = 0.0,
) -> dict[str, Any]:
    """Find only objectively suspicious boundaries; do not rejudge all prose."""
    ignored = ignored_boundary_ends or set()
    token_texts = [str(token.get("text") or "") for token in tokens]
    try:
        from llm_analysis import (
            _is_adverbial_ba_boundary,
            _is_modal_ba_boundary,
            _lexical_protected_breaks,
            _obvious_boundary_dependency_reason,
        )

        protected_breaks, lexical_source = _lexical_protected_breaks(token_texts)
    except (ImportError, AttributeError):
        protected_breaks, lexical_source = set(), "unavailable"
        _obvious_boundary_dependency_reason = None
        _is_modal_ba_boundary = None
        _is_adverbial_ba_boundary = None
    numeric_units = (
        "块", "元", "万", "亿", "家", "个", "条", "次", "年", "月", "日", "号",
        "点", "分", "秒", "岁", "米", "斤", "杯", "张", "台", "套", "份", "名", "位",
        "款", "期", "折", "倍", "%", "％",
    )
    dangling_suffixes = (
        "以及", "并且", "而且", "但是", "因为", "所以", "为了", "如果", "虽然",
        "可是", "不过", "或者", "还是", "于是", "然后", "就是", "不是", "没有",
        "带着", "依旧", "仍然", "正在", "已经", "能够", "需要", "应该", "想要",
    )
    right_suffixes = ("的", "地", "得", "了", "着", "过")
    localizer_prefixes = ("上的", "下的", "里的", "外的", "内的", "前的", "后的", "中的")
    independent_short_utterances = {
        "好的", "谢谢", "没错", "可以", "对的", "是的", "没事", "好吧",
        "行吧", "当然", "真的", "确实", "不是", "没有", "不会", "不行",
        "嗯",
    }
    sentence_particles = {"吗", "呢", "吧", "啊", "呀", "哦", "噢"}
    issues: list[dict[str, Any]] = []
    for caption_number, caption in enumerate(captions, start=1):
        indices = caption.get("source_indices") or []
        if len(indices) < 2:
            continue
        text = str(caption.get("display_text") or caption.get("text") or "")
        visible = visible_caption_character_count(text)
        try:
            measured = float(caption.get("width_px") or 0.0)
        except (TypeError, ValueError):
            measured = 0.0
        problem_codes: list[str] = []
        problem_parts: list[str] = []
        if visible > MAX_AUTO_CAPTION_CHARACTERS:
            problem_codes.append("character_overflow")
            problem_parts.append(
                f"{visible}个可见字符超过{MAX_AUTO_CAPTION_CHARACTERS}字硬上限"
            )
        if hard_width_px and measured > hard_width_px + 0.5:
            problem_codes.append("pixel_overflow")
            problem_parts.append(
                f"真实宽度{measured:.1f}px超过{hard_width_px:.1f}px"
            )
        if not problem_codes:
            collision_boundaries = [
                token_index
                for token_index in range(int(indices[0]), int(indices[-1]))
                if (
                    (
                        left_text := str(
                            tokens[token_index].get("text") or ""
                        ).strip()
                    )
                    and left_text.casefold()
                    == str(
                        tokens[token_index + 1].get("text") or ""
                    ).strip().casefold()
                    and re.fullmatch(
                        r"[A-Za-z][A-Za-z0-9._+-]*",
                        left_text,
                    )
                )
            ]
            if not collision_boundaries:
                continue
            problem_codes.append("ascii_token_collision")
            problem_parts.append(
                "两个分别计时的相同英文缩写被粘在同一条字幕"
            )
            category = "hard_collision"
        else:
            category = "hard_overflow"
        issues.append({
            "repair_id": f"R{caption_number:04d}-split",
            "type": "missing_boundary",
            "category": category,
            "caption_number": caption_number,
            "confidence": 1.0,
            "reason": "；".join(problem_parts),
            "problem_codes": problem_codes,
            "source_range": [int(indices[0]), int(indices[-1])],
            "left": text,
            "right": "",
        })
    for caption_number, caption in enumerate(captions, start=1):
        indices = caption.get("source_indices") or []
        if len(indices) < 2:
            continue
        text = str(caption.get("display_text") or caption.get("text") or "")
        visible = visible_caption_character_count(text)
        if (
            visible > 2
            or text in independent_short_utterances
            or (visible >= 2 and text[-1:] in sentence_particles)
        ):
            continue
        start_i = int(indices[0])
        end_i = int(indices[-1])
        adjacent_pauses: list[int] = []
        if start_i > 0:
            adjacent_pauses.append(_caption_pause_after_ms(tokens, start_i - 1))
        if end_i < len(tokens) - 1:
            adjacent_pauses.append(_caption_pause_after_ms(tokens, end_i))
        if adjacent_pauses and all(pause >= 650 for pause in adjacent_pauses):
            continue
        issues.append({
            "repair_id": f"R{caption_number:04d}-fragment",
            "type": "short_fragment",
            "category": "short_fragment",
            "caption_number": caption_number,
            "confidence": 1.0,
            "reason": "两字以内片段没有独立语气或充分停顿，必须结合左右字幕重新分组",
            "problem_codes": ["short_fragment"],
            "source_range": [start_i, end_i],
            "left": text,
            "right": "",
        })
    seen_ends: set[int] = set()
    for caption_number, caption in enumerate(captions[:-1], start=1):
        indices = caption.get("source_indices") or []
        next_indices = captions[caption_number].get("source_indices") or []
        if len(indices) < 2 or len(next_indices) < 2:
            continue
        end_i = int(indices[-1])
        if end_i in ignored or end_i in seen_ends or not 0 <= end_i < len(tokens) - 1:
            continue
        left = str(caption.get("display_text") or caption.get("text") or "")
        right = str(
            captions[caption_number].get("display_text")
            or captions[caption_number].get("text")
            or ""
        )
        safe_ba_boundary = bool(
            (
                _is_modal_ba_boundary is not None
                and _is_modal_ba_boundary(left, right)
            )
            or (
                _is_adverbial_ba_boundary is not None
                and _is_adverbial_ba_boundary(left, right)
            )
        )
        category = ""
        reason = ""
        if end_i in protected_breaks:
            category = "lexical_split"
            reason = f"本地词组保护器（{lexical_source}）确认当前边界位于一个词或固定短语内部"
        elif _obvious_boundary_dependency_reason is not None and (
            dependency_reason := _obvious_boundary_dependency_reason(tokens, end_i)
        ):
            category = "dangling_function"
            reason = dependency_reason
        elif (
            re.search(r"[零〇一二三四五六七八九十百千万亿两0-9]+(?:个|多|余)?$", left)
            and right.startswith((
                "年", "个月", "月", "天", "小时", "分钟", "秒", "岁", "元", "块",
                "万", "亿", "家", "位", "名", "条", "次", "套", "台", "份", "斤",
                "米", "公里", "平方米", "%", "％",
            ))
        ):
            category = "lexical_split"
            reason = "当前边界拆开了数字/分类词与后续时间或计量单位"
        elif left[-1:].isdigit() and right.startswith(numeric_units):
            category = "lexical_split"
            reason = "当前边界拆开了数字与量词/单位"
        elif (
            re.search(r"(?:必定|一定|肯定|绝对|务必|必须)$", left)
            and right.startswith(("一定", "必须", "要", "会", "能", "得", "应该"))
        ):
            category = "dangling_function"
            reason = "确定性或义务副词链被拆开，左条尚未落到实际谓语"
        elif (
            re.search(r"(?:我|你|您|他|她|它|我们|你们|他们|她们|它们)$", left)
            and re.match(r"(?:最|更|真正|自己|特别|非常|唯一).{0,4}的", right)
        ):
            category = "forced_misread"
            reason = "代词与紧随其后的定语中心结构被拆开，右条会被误读成新话题"
        elif left.endswith(dangling_suffixes) and not safe_ba_boundary:
            category = "dangling_function"
            reason = "当前字幕以需要后接内容的连接或功能成分结束"
        elif re.search(r"(?:后面|后来|接着|随后)(?:我|你|他|她|它|我们|你们|他们)$", left):
            category = "forced_misread"
            reason = "时间推进词与主语单独成卡，尚未建立动作或信息关系"
        elif right.startswith(right_suffixes):
            category = "lexical_split"
            reason = "下一条以依附前文的助词开头"
        elif right.startswith(localizer_prefixes):
            category = "forced_misread"
            reason = "方位结构被拆到下一条开头，容易先把左侧名词读成完整宾语"
        elif left.endswith(("这", "那")) and right[:1].isdigit():
            category = "lexical_split"
            reason = "指示词与后面的数字数量结构被拆开"
        if not category:
            continue
        seen_ends.add(end_i)
        issues.append({
            "repair_id": f"R{caption_number:04d}-boundary",
            "type": "misplaced_boundary",
            "category": category,
            "caption_number": caption_number,
            "confidence": 1.0,
            "reason": reason,
            "boundary_end_i": end_i,
            "left": left,
            "right": right,
        })
    return {
        "version": "caption-deterministic-risk-v1",
        "issues": issues,
        "actionable_issues": issues,
        "usage": _empty_usage(),
        "api_calls": 0,
        "latency_ms": 0,
        "model": "deterministic-risk-detector",
        "decision_traces": [],
        "window_count": 0,
        "window_failures": [],
        "complete": True,
    }


def _normalize_caption_sequence_repair(
    parsed: dict[str, Any],
    tokens: list[dict[str, Any]],
    *,
    global_start_i: int,
    forbidden_end_indices: set[int] | None = None,
    required_internal_ranges: list[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    if str(parsed.get("version") or "") != CAPTION_SEQUENCE_REPAIR_VERSION:
        raise ValueError(f"version 必须是 {CAPTION_SEQUENCE_REPAIR_VERSION}")
    values = parsed.get("segments")
    if not isinstance(values, list) or not values:
        raise ValueError("segments 必须是非空字符串数组")
    segments = [str(value or "") for value in values]
    if any(not value for value in segments):
        raise ValueError("segments 不得包含空字符串")
    plain_text = "".join(str(token.get("text") or "") for token in tokens)
    copied = "".join(segments)
    if copied != plain_text:
        mismatch = next(
            (index for index, (left, right) in enumerate(zip(copied, plain_text)) if left != right),
            min(len(copied), len(plain_text)),
        )
        raise ValueError(f"segments 必须逐字等于 plain_text：字符 {mismatch} 不一致")
    overlong = [
        (index, text, visible_caption_character_count(text))
        for index, text in enumerate(segments, start=1)
        if visible_caption_character_count(text) > MAX_AUTO_CAPTION_CHARACTERS
    ]
    if overlong:
        detail = "；".join(
            f"segments[{index}]=“{text}” {count}字" for index, text, count in overlong
        )
        raise ValueError(
            f"每个 segment 必须不超过 {MAX_AUTO_CAPTION_CHARACTERS} 个可见字符：{detail}"
        )
    token_end_by_char: dict[int, int] = {}
    character_cursor = 0
    for local_i, token in enumerate(tokens):
        character_cursor += len(str(token.get("text") or ""))
        token_end_by_char[character_cursor] = global_start_i + local_i
    result: list[dict[str, Any]] = []
    character_cursor = 0
    for segment_index, text in enumerate(segments, start=1):
        character_cursor += len(text)
        end_i = token_end_by_char.get(character_cursor)
        if end_i is None:
            raise ValueError(f"segments[{segment_index}] 在 ASR token 内部断开")
        result.append({"text": text, "end_i": end_i})
    try:
        from llm_analysis import _lexical_protected_breaks

        protected_breaks, _source = _lexical_protected_breaks(
            [str(token.get("text") or "") for token in tokens]
        )
    except (ImportError, AttributeError):
        protected_breaks = set()
    numeric_units = (
        "块", "元", "万", "亿", "家", "个", "条", "次", "年", "月", "日", "号",
        "点", "分", "秒", "岁", "米", "斤", "杯", "张", "台", "套", "份", "名", "位",
        "款", "期", "折", "倍", "%", "％",
    )
    for segment_index, row in enumerate(result[:-1], start=1):
        local_after_i = int(row["end_i"]) - global_start_i
        if local_after_i in protected_breaks:
            raise ValueError(f"segments[{segment_index}] 在词语或业务词内部断开")
        left_text = str(tokens[local_after_i].get("text") or "")
        right_text = str(tokens[local_after_i + 1].get("text") or "")
        if left_text[-1:].isdigit() and right_text.startswith(numeric_units):
            raise ValueError(f"segments[{segment_index}] 拆开了数字与单位")
    internal_ends = {int(row["end_i"]) for row in result[:-1]}
    retained_bad_ends = internal_ends.intersection(forbidden_end_indices or set())
    if retained_bad_ends:
        raise ValueError("修复后仍保留了已确认错位的旧边界：" + str(sorted(retained_bad_ends)))
    for start_i, end_i in required_internal_ranges or []:
        if not any(start_i <= after_i < end_i for after_i in internal_ends):
            raise ValueError(f"必须在 token {start_i}-{end_i} 内部新增边界")
    return result


def _caption_pause_after_ms(tokens: list[dict[str, Any]], local_end_i: int) -> int:
    if local_end_i >= len(tokens) - 1:
        return 0
    explicit = tokens[local_end_i].get("pause_after_ms")
    if explicit is not None:
        try:
            return max(0, int(float(explicit)))
        except (TypeError, ValueError):
            pass
    try:
        left_end = float(tokens[local_end_i].get("end") or 0)
        right_start = float(tokens[local_end_i + 1].get("start") or left_end)
    except (TypeError, ValueError):
        return 0
    # ASR token timestamps are stored in seconds in the normalized pipeline.
    return max(0, round((right_start - left_end) * 1000))


def _caption_prosody_after(tokens: list[dict[str, Any]], local_end_i: int) -> dict[str, Any]:
    if local_end_i < 0 or local_end_i >= len(tokens):
        return {}
    value = tokens[local_end_i].get("prosody_after")
    return dict(value) if isinstance(value, dict) else {}


def _build_caption_sequence_choices(
    tokens: list[dict[str, Any]],
    *,
    global_start_i: int,
    current_internal_ends: set[int],
    forbidden_end_indices: set[int],
    required_internal_ranges: list[tuple[int, int]],
    limit: int = 24,
) -> list[dict[str, Any]]:
    """Enumerate structurally safe local segmentations for the model to rank."""
    if not tokens:
        return []
    texts = [str(token.get("text") or "") for token in tokens]
    try:
        from llm_analysis import _lexical_protected_breaks

        protected_breaks, _source = _lexical_protected_breaks(texts)
    except (ImportError, AttributeError):
        protected_breaks = set()
    numeric_units = (
        "块", "元", "万", "亿", "家", "个", "条", "次", "年", "月", "日", "号",
        "点", "分", "秒", "岁", "米", "斤", "杯", "张", "台", "套", "份", "名", "位",
        "款", "期", "折", "倍", "%", "％",
    )
    # paths[position] contains (cost, tuple(local end indices)) for the best
    # ways to cover tokens before `position`.  Keeping a bounded beam avoids
    # exponential growth while preserving many semantically different plans.
    paths: dict[int, list[tuple[float, tuple[int, ...]]]] = {0: [(0.0, ())]}
    for start in range(len(tokens)):
        incoming = paths.get(start) or []
        if not incoming:
            continue
        text = ""
        for end in range(start, len(tokens)):
            text += texts[end]
            visible = visible_caption_character_count(text)
            if visible > MAX_AUTO_CAPTION_CHARACTERS:
                break
            is_final = end == len(tokens) - 1
            if not is_final:
                global_end = global_start_i + end
                if end in protected_breaks or global_end in forbidden_end_indices:
                    continue
                if texts[end][-1:].isdigit() and texts[end + 1].startswith(numeric_units):
                    continue
                if (
                    re.search(r"[A-Za-z0-9]$", texts[end])
                    and re.match(r"[A-Za-z0-9]", texts[end + 1])
                ):
                    continue
                if (
                    re.search(
                        r"[零〇一二三四五六七八九十百千万亿两0-9]+(?:个|多|余)?$",
                        text,
                    )
                    and "".join(texts[end + 1 : min(len(texts), end + 4)]).startswith((
                        "年", "个月", "月", "天", "小时", "分钟", "秒", "岁", "元", "块",
                        "万", "亿", "家", "位", "名", "条", "次", "套", "台", "份", "斤",
                        "米", "公里", "平方米", "%", "％",
                    ))
                ):
                    continue
            # Prefer readable 6-10 character cards and real pauses, but retain
            # short emergency choices so the semantic model has alternatives.
            cost = abs(8 - visible) * 0.18
            if visible <= 2:
                cost += 3.5
            elif visible <= 4:
                cost += 0.9
            pause_reward = min(_caption_pause_after_ms(tokens, end), 800) / 500.0
            prosody_reward = float(
                _caption_prosody_after(tokens, end).get("prosody_score") or 0.0
            ) * 1.8
            cost -= max(pause_reward, prosody_reward)
            destination = end + 1
            bucket = paths.setdefault(destination, [])
            for previous_cost, previous_ends in incoming:
                bucket.append((previous_cost + cost, previous_ends + (end,)))
            bucket.sort(key=lambda value: value[0])
            del bucket[160:]

    all_candidates: list[dict[str, Any]] = []
    seen_plans: set[tuple[int, ...]] = set()
    for cost, local_ends in sorted(paths.get(len(tokens)) or [], key=lambda value: value[0]):
        global_internal_ends = {
            global_start_i + value for value in local_ends[:-1]
        }
        if global_internal_ends == current_internal_ends:
            continue
        if global_internal_ends.intersection(forbidden_end_indices):
            continue
        if any(
            not any(range_start <= value < range_end for value in global_internal_ends)
            for range_start, range_end in required_internal_ranges
        ):
            continue
        if local_ends in seen_plans:
            continue
        seen_plans.add(local_ends)
        cursor = 0
        segments: list[dict[str, Any]] = []
        for local_end in local_ends:
            prosody = _caption_prosody_after(tokens, local_end)
            segments.append({
                "text": "".join(texts[cursor : local_end + 1]),
                "end_i": global_start_i + local_end,
                "pause_after_ms": _caption_pause_after_ms(tokens, local_end),
                "prosody_score": round(float(prosody.get("prosody_score") or 0.0), 3),
                "prosody_strength": str(prosody.get("prosody_strength") or "none"),
            })
            cursor = local_end + 1
        all_candidates.append({
            "choice_id": "",
            "segments": segments,
            "structural_cost": round(cost, 3),
        })
    # Preserve genuinely different plans instead of returning only plans with
    # nearly identical structural cost.  This gives the model alternatives
    # with different caption counts and first/last boundaries.
    grouped: dict[int, list[dict[str, Any]]] = {}
    for candidate in all_candidates:
        grouped.setdefault(len(candidate["segments"]), []).append(candidate)
    candidates: list[dict[str, Any]] = []
    group_keys = sorted(grouped)
    while group_keys and len(candidates) < max(1, limit):
        next_keys: list[int] = []
        for key in group_keys:
            bucket = grouped[key]
            if bucket:
                candidate = bucket.pop(0)
                candidate["choice_id"] = f"P{len(candidates) + 1:03d}"
                candidates.append(candidate)
                if len(candidates) >= max(1, limit):
                    break
            if bucket:
                next_keys.append(key)
        group_keys = next_keys
    return candidates


def _normalize_caption_sequence_choice(
    parsed: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    must_change: bool = False,
    expected_repair_id: str = "",
) -> dict[str, Any]:
    if str(parsed.get("version") or "") != CAPTION_SEQUENCE_REPAIR_VERSION:
        raise ValueError(f"version 必须是 {CAPTION_SEQUENCE_REPAIR_VERSION}")
    repair_id = str(parsed.get("repair_id") or "")
    if expected_repair_id and repair_id != expected_repair_id:
        raise ValueError(
            f"repair_id 必须逐字等于当前任务 {expected_repair_id}"
        )
    choice_id = str(parsed.get("choice_id") or "")
    valid_ids = {str(row.get("choice_id") or "") for row in candidates}
    if choice_id != "KEEP_CURRENT" and choice_id not in valid_ids:
        raise ValueError("choice_id 必须是 KEEP_CURRENT 或候选列表中的真实编号")
    if must_change and choice_id == "KEEP_CURRENT":
        raise ValueError("当前边界已被确定性风险门拒绝，choice_id 不能是 KEEP_CURRENT")
    try:
        confidence = float(parsed.get("confidence"))
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence 必须是 0 到 1 的数字") from exc
    if not 0 <= confidence <= 1:
        raise ValueError("confidence 必须是 0 到 1 的数字")
    if must_change and confidence < 0.9:
        raise ValueError("局部重选 confidence 必须至少为 0.90")
    return {
        "version": CAPTION_SEQUENCE_REPAIR_VERSION,
        "repair_id": repair_id,
        "choice_id": choice_id,
        "confidence": round(confidence, 4),
        "reason": str(parsed.get("reason") or "")[:500],
    }


def _normalize_caption_sequence_batch(
    parsed: dict[str, Any],
    tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    if str(parsed.get("version") or "") != CAPTION_SEQUENCE_BATCH_REPAIR_VERSION:
        raise ValueError(
            f"version 必须是 {CAPTION_SEQUENCE_BATCH_REPAIR_VERSION}"
        )
    raw_decisions = parsed.get("decisions")
    if not isinstance(raw_decisions, list):
        raise ValueError("decisions 必须是数组")
    expected_ids = [str(task.get("repair_id") or "") for task in tasks]
    if len(raw_decisions) != len(expected_ids):
        raise ValueError(
            f"decisions 必须恰好回答全部 {len(expected_ids)} 个任务"
        )
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    task_by_id = {
        str(task.get("repair_id") or ""): task
        for task in tasks
    }
    for position, raw in enumerate(raw_decisions):
        if not isinstance(raw, dict):
            raise ValueError(f"decisions[{position}] 必须是对象")
        repair_id = str(raw.get("repair_id") or "")
        expected_id = expected_ids[position]
        if repair_id != expected_id:
            raise ValueError(
                f"decisions[{position}].repair_id 必须是 {expected_id}"
            )
        if repair_id in seen:
            raise ValueError(f"repair_id {repair_id} 重复")
        seen.add(repair_id)
        task = task_by_id[repair_id]
        choice_id = str(raw.get("choice_id") or "")
        valid_ids = {
            str(candidate.get("choice_id") or "")
            for candidate in task.get("candidates") or []
        }
        if choice_id == "KEEP_CURRENT" and bool(task.get("must_change")):
            raise ValueError(
                f"{repair_id}.choice_id 不能是 KEEP_CURRENT"
            )
        if choice_id != "KEEP_CURRENT" and choice_id not in valid_ids:
            raise ValueError(
                f"{repair_id}.choice_id 必须是当前任务中的真实候选编号"
            )
        try:
            confidence = float(raw.get("confidence"))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{repair_id}.confidence 必须是 0 到 1 的数字"
            ) from exc
        if not 0.9 <= confidence <= 1:
            raise ValueError(
                f"{repair_id}.confidence 必须至少为 0.90"
            )
        normalized.append({
            "repair_id": repair_id,
            "choice_id": choice_id,
            "confidence": round(confidence, 4),
            "reason": str(raw.get("reason") or "")[:500],
        })
    return {
        "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
        "decisions": normalized,
    }


def _is_hard_caption_issue(issue: dict[str, Any]) -> bool:
    """Return whether the issue is objectively invalid, not merely awkward."""
    if str(issue.get("category") or "") in {
        "hard_overflow",
        "hard_collision",
    }:
        return True
    if str(issue.get("category") or "") != "lexical_split":
        return False
    reason = str(issue.get("reason") or "")
    return any(
        marker in reason
        for marker in (
            "词组保护器",
            "数字与量词",
            "数字/分类词",
            "连续英文",
            "业务词",
            "计量单位",
        )
    )


def _normalize_caption_sequence_batch_partial(
    parsed: dict[str, Any],
    tasks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Keep valid decisions and report protocol errors per repair task."""
    task_by_id = {
        str(task.get("repair_id") or ""): task
        for task in tasks
    }
    errors = {
        repair_id: "响应遗漏了该任务"
        for repair_id in task_by_id
    }
    if str(parsed.get("version") or "") != CAPTION_SEQUENCE_BATCH_REPAIR_VERSION:
        message = f"version 必须是 {CAPTION_SEQUENCE_BATCH_REPAIR_VERSION}"
        return [], {repair_id: message for repair_id in task_by_id}
    raw_decisions = parsed.get("decisions")
    if not isinstance(raw_decisions, list):
        return [], {
            repair_id: "decisions 必须是数组"
            for repair_id in task_by_id
        }
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_decisions:
        if not isinstance(raw, dict):
            continue
        repair_id = str(raw.get("repair_id") or "")
        task = task_by_id.get(repair_id)
        if task is None or repair_id in seen:
            continue
        seen.add(repair_id)
        choice_id = str(raw.get("choice_id") or "")
        valid_ids = {
            str(candidate.get("choice_id") or "")
            for candidate in task.get("candidates") or []
        }
        if choice_id == "KEEP_CURRENT":
            if bool(task.get("must_change")):
                errors[repair_id] = "硬约束问题禁止 KEEP_CURRENT"
                continue
        elif choice_id not in valid_ids:
            errors[repair_id] = f"不存在的 choice_id：{choice_id or '空'}"
            continue
        try:
            confidence = float(raw.get("confidence"))
        except (TypeError, ValueError):
            errors[repair_id] = "confidence 必须是数字"
            continue
        if confidence < 0.9 or confidence > 1:
            errors[repair_id] = "confidence 必须在 0.90 到 1.00 之间"
            continue
        normalized.append({
            "repair_id": repair_id,
            "choice_id": choice_id,
            "confidence": round(confidence, 4),
            "reason": str(raw.get("reason") or "")[:500],
        })
        errors.pop(repair_id, None)
    return normalized, errors


def repair_caption_sequence(
    tokens: list[dict[str, Any]],
    captions: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
    reasoning_effort: str = "disabled",
    layout: dict[str, Any] | None = None,
    style: dict[str, Any] | None = None,
    width: int | None = None,
    height: int | None = None,
    forbidden_boundary_ends: set[int] | None = None,
) -> dict[str, Any]:
    """Re-segment only adjacent caption ranges named by the final audit."""
    spans: list[tuple[int, int]] = []
    for issue in issues:
        if float(issue.get("confidence") or 0) < 0.97:
            continue
        caption_index = int(issue.get("caption_number") or 0) - 1
        if not 0 <= caption_index < len(captions):
            continue
        issue_type = str(issue.get("type") or "")
        if issue_type == "misplaced_boundary":
            spans.append((
                caption_index,
                min(len(captions) - 1, caption_index + 1),
            ))
        elif issue_type == "short_fragment":
            spans.append((
                max(0, caption_index - 1),
                min(len(captions) - 1, caption_index + 1),
            ))
        else:
            spans.append((caption_index, caption_index))
    merged_spans: list[list[int]] = []
    for start, end in sorted(set(spans)):
        if merged_spans and start <= merged_spans[-1][1]:
            merged_spans[-1][1] = max(merged_spans[-1][1], end)
        else:
            merged_spans.append([start, end])

    started = time.perf_counter()
    usage = _empty_usage()
    calls: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    def repair_span(
        caption_start: int, caption_end: int
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
        start_i = int(captions[caption_start].get("source_indices", [0, 0])[0])
        end_i = int(captions[caption_end].get("source_indices", [0, 0])[-1])
        span_tokens = tokens[start_i : end_i + 1]
        span_issues = [
            issue for issue in issues
            if caption_start + 1 <= int(issue.get("caption_number") or 0) <= caption_end + 1
        ]
        repair_ids = [
            str(
                issue.get("repair_id")
                or f"R{int(issue.get('caption_number') or 0):04d}"
            )
            for issue in span_issues
        ]
        repair_id = "+".join(repair_ids)
        forbidden_end_indices = {
            int(captions[int(issue["caption_number"]) - 1]["source_indices"][1])
            for issue in span_issues
            if str(issue.get("type") or "") == "misplaced_boundary"
        }
        forbidden_end_indices.update(forbidden_boundary_ends or set())
        required_internal_ranges = [
            (
                int(captions[int(issue["caption_number"]) - 1]["source_indices"][0]),
                int(captions[int(issue["caption_number"]) - 1]["source_indices"][1]),
            )
            for issue in span_issues
            if str(issue.get("type") or "") == "missing_boundary"
        ]
        current_internal_ends = {
            int(captions[index].get("source_indices", [0, 0])[-1])
            for index in range(caption_start, caption_end)
        }
        candidates = _build_caption_sequence_choices(
            span_tokens,
            global_start_i=start_i,
            current_internal_ends=current_internal_ends,
            forbidden_end_indices=forbidden_end_indices,
            required_internal_ranges=required_internal_ranges,
            limit=12,
        )
        layout_context = (
            build_layout_context(style, int(width), int(height))
            if style is not None and width and height
            else None
        )
        hard_width = float(
            (layout or {}).get("hard_width_px")
            or (layout_context.hard_width if layout_context is not None else 0.0)
            or 0.0
        )
        if hard_width and layout_context is not None:
            renderable_candidates: list[dict[str, Any]] = []
            for candidate in candidates:
                measured_segments: list[dict[str, Any]] = []
                for segment in candidate.get("segments") or []:
                    measured = measure_text(
                        str(segment.get("text") or ""),
                        layout_context,
                    )
                    if measured > hard_width + 0.5:
                        break
                    measured_segments.append({
                        **segment,
                        "width_px": round(measured, 1),
                    })
                else:
                    renderable_candidates.append({
                        **candidate,
                        "segments": measured_segments,
                    })
            candidates = renderable_candidates
        if not candidates:
            return None, {
                "repair_ids": repair_ids,
                "repair_id": repair_id,
                "caption_range": [caption_start + 1, caption_end + 1],
                "validated_boundary_ends": sorted(current_internal_ends),
                "decision": "KEEP_CURRENT",
                "confidence": 1.0,
                "validated": False,
                "reason": "程序没有枚举到同时满足全部硬约束的替代断法",
            }, None
        must_change = bool(span_issues)
        context_before = [
            {
                "caption_number": index + 1,
                "text": str(
                    captions[index].get("display_text")
                    or captions[index].get("text")
                    or ""
                ),
            }
            for index in range(max(0, caption_start - 2), caption_start)
        ]
        context_after = [
            {
                "caption_number": index + 1,
                "text": str(
                    captions[index].get("display_text")
                    or captions[index].get("text")
                    or ""
                ),
            }
            for index in range(
                caption_end + 1,
                min(len(captions), caption_end + 3),
            )
        ]
        user_payload = {
            "version": CAPTION_SEQUENCE_REPAIR_VERSION,
            "repair_id": repair_id,
            "repair_ids": repair_ids,
            "source": {
                "repair_id": repair_id,
                "repair_ids": repair_ids,
                "context_before": context_before,
                "current_segments": [
                    {
                        "caption_number": index + 1,
                        "text": str(
                            captions[index].get("display_text")
                            or captions[index].get("text")
                            or ""
                        ),
                        "pause_after_ms": _caption_pause_after_ms(
                            tokens,
                            int(captions[index].get("source_indices", [0, 0])[-1]),
                        ),
                        "prosody": _caption_prosody_after(
                            tokens,
                            int(captions[index].get("source_indices", [0, 0])[-1]),
                        ),
                    }
                    for index in range(caption_start, caption_end + 1)
                ],
                "context_after": context_after,
                "issues": span_issues,
                "candidates": candidates,
                "must_change": must_change,
            },
        }
        payload, call = _call_json_with_retry(
            base_url,
            api_key=api_key,
            model=model,
            system_prompt=CAPTION_SEQUENCE_REPAIR_PROMPT,
            user_payload=user_payload,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            validator=lambda value: _normalize_caption_sequence_choice(
                value,
                candidates,
                must_change=must_change,
                expected_repair_id=repair_id,
            ),
            max_attempts=2,
            retry_feedback_chars=800,
        )
        decision = _normalize_caption_sequence_choice(
            payload,
            candidates,
            must_change=must_change,
            expected_repair_id=repair_id,
        )
        choice_id = str(decision["choice_id"])
        if choice_id == "KEEP_CURRENT":
            validated_keep = (
                choice_id == "KEEP_CURRENT"
                and float(decision["confidence"]) >= 0.95
                and not re.search(r"P\d{3}", str(decision["reason"]), flags=re.IGNORECASE)
            )
            return None, {
                "repair_ids": repair_ids,
                "repair_id": repair_id,
                "caption_range": [caption_start + 1, caption_end + 1],
                "validated_boundary_ends": sorted(current_internal_ends),
                "decision": "KEEP_CURRENT",
                "confidence": float(decision["confidence"]),
                "validated": validated_keep,
                "reason": str(decision["reason"]),
            }, call
        selected = next(row for row in candidates if row["choice_id"] == choice_id)
        return {
            "repair_ids": repair_ids,
            "repair_id": repair_id,
            "caption_range": [caption_start + 1, caption_end + 1],
            "source_indices": [start_i, end_i],
            "segments": [
                {"text": segment["text"], "end_i": int(segment["end_i"])}
                for segment in selected["segments"]
            ],
            "choice_id": choice_id,
            "confidence": float(decision["confidence"]),
            "reason": str(decision["reason"]),
            "decision_source": "ai_local_risk_reselection",
            "request_source": user_payload["source"],
        }, None, call

    repairs: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(6, len(merged_spans)))) as executor:
        futures = [
            (span, executor.submit(repair_span, span[0], span[1])) for span in merged_spans
        ]
    for span, future in futures:
        try:
            repair, rejection, call = future.result()
            if repair is not None:
                repairs.append(repair)
            if rejection is not None:
                rejections.append(rejection)
            if call is not None:
                calls.append(call)
                usage = _add_usage(usage, call.get("usage") or {})
        except SemanticStageError as exc:
            failures.append({"caption_range": [span[0] + 1, span[1] + 1], "reason": str(exc)[:1200]})
            usage = _add_usage(usage, exc.usage)
    repairs.sort(key=lambda row: int(row["caption_range"][0]))
    rejections.sort(key=lambda row: int(row["caption_range"][0]))
    return {
        "version": CAPTION_SEQUENCE_REPAIR_VERSION,
        "repairs": repairs,
        "rejections": rejections,
        "complete": not failures,
        "failures": failures,
        "usage": usage,
        "api_calls": sum(int(call.get("attempt_count") or 1) for call in calls),
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "model": model,
        "decision_traces": calls,
    }


def _repair_caption_sequence_batch_legacy(
    tokens: list[dict[str, Any]],
    captions: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
    reasoning_effort: str = "disabled",
    layout: dict[str, Any] | None = None,
    style: dict[str, Any] | None = None,
    width: int | None = None,
    height: int | None = None,
    forbidden_boundary_ends: set[int] | None = None,
) -> dict[str, Any]:
    """Resolve every deterministic caption risk in one model request."""
    started = time.perf_counter()
    spans: list[tuple[int, int]] = []
    for issue in issues:
        if float(issue.get("confidence") or 0) < 0.97:
            continue
        caption_index = int(issue.get("caption_number") or 0) - 1
        if not 0 <= caption_index < len(captions):
            continue
        issue_type = str(issue.get("type") or "")
        if issue_type == "misplaced_boundary":
            spans.append((caption_index, min(len(captions) - 1, caption_index + 1)))
        elif issue_type == "short_fragment":
            spans.append((
                max(0, caption_index - 1),
                min(len(captions) - 1, caption_index + 1),
            ))
        else:
            spans.append((caption_index, caption_index))
    merged_spans: list[list[int]] = []
    for start, end in sorted(set(spans)):
        if merged_spans and start <= merged_spans[-1][1]:
            merged_spans[-1][1] = max(merged_spans[-1][1], end)
        else:
            merged_spans.append([start, end])

    layout_context = (
        build_layout_context(style, int(width), int(height))
        if style is not None and width and height
        else None
    )
    hard_width = float(
        (layout or {}).get("hard_width_px")
        or (layout_context.hard_width if layout_context is not None else 0.0)
        or 0.0
    )
    task_specs: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    def unbreakable_conflict(start_i: int, end_i: int) -> dict[str, Any] | None:
        local_tokens = tokens[start_i : end_i + 1]
        texts = [str(token.get("text") or "") for token in local_tokens]
        try:
            from llm_analysis import _lexical_protected_breaks

            protected_breaks, protected_source = _lexical_protected_breaks(texts)
        except (ImportError, AttributeError):
            protected_breaks, protected_source = set(), "unavailable"
        protected_breaks = set(protected_breaks)
        numeric_units = (
            "年", "个月", "月", "天", "小时", "分钟", "秒", "岁", "元", "块",
            "万", "亿", "家", "位", "名", "条", "次", "套", "台", "份", "斤",
            "米", "公里", "平方米", "%", "％",
        )
        for local_i in range(len(texts) - 1):
            if (
                re.search(r"[A-Za-z0-9]$", texts[local_i])
                and re.match(r"[A-Za-z0-9]", texts[local_i + 1])
            ):
                protected_breaks.add(local_i)
            if (
                re.search(r"[零〇一二三四五六七八九十百千万亿两0-9]+$", texts[local_i])
                and texts[local_i + 1].startswith(numeric_units)
            ):
                protected_breaks.add(local_i)
        unit_start = 0
        for local_i in range(len(texts)):
            if local_i < len(texts) - 1 and local_i in protected_breaks:
                continue
            unit_text = "".join(texts[unit_start : local_i + 1])
            visible = visible_caption_character_count(unit_text)
            measured = (
                measure_text(unit_text, layout_context)
                if layout_context is not None
                else 0.0
            )
            if (
                visible > MAX_AUTO_CAPTION_CHARACTERS
                or (hard_width and measured > hard_width + 0.5)
            ):
                return {
                    "text": unit_text,
                    "source": protected_source,
                    "visible_characters": visible,
                    "width_px": round(measured, 1),
                    "hard_width_px": round(hard_width, 1),
                }
            unit_start = local_i + 1
        return None

    for caption_start, caption_end in merged_spans:
        start_i = int(captions[caption_start].get("source_indices", [0, 0])[0])
        end_i = int(captions[caption_end].get("source_indices", [0, 0])[-1])
        span_tokens = tokens[start_i : end_i + 1]
        span_issues = [
            issue
            for issue in issues
            if caption_start + 1
            <= int(issue.get("caption_number") or 0)
            <= caption_end + 1
        ]
        repair_ids = [
            str(
                issue.get("repair_id")
                or f"R{int(issue.get('caption_number') or 0):04d}"
            )
            for issue in span_issues
        ]
        repair_id = "+".join(repair_ids)
        forbidden_end_indices = {
            int(captions[int(issue["caption_number"]) - 1]["source_indices"][1])
            for issue in span_issues
            if str(issue.get("type") or "") == "misplaced_boundary"
        }
        forbidden_end_indices.update(forbidden_boundary_ends or set())
        required_internal_ranges = [
            (
                int(captions[int(issue["caption_number"]) - 1]["source_indices"][0]),
                int(captions[int(issue["caption_number"]) - 1]["source_indices"][1]),
            )
            for issue in span_issues
            if str(issue.get("type") or "") == "missing_boundary"
        ]
        current_internal_ends = {
            int(captions[index].get("source_indices", [0, 0])[-1])
            for index in range(caption_start, caption_end)
        }
        candidates = _build_caption_sequence_choices(
            span_tokens,
            global_start_i=start_i,
            current_internal_ends=current_internal_ends,
            forbidden_end_indices=forbidden_end_indices,
            required_internal_ranges=required_internal_ranges,
            limit=24,
        )
        if hard_width and layout_context is not None:
            renderable_candidates: list[dict[str, Any]] = []
            for candidate in candidates:
                measured_segments: list[dict[str, Any]] = []
                for segment in candidate.get("segments") or []:
                    measured = measure_text(str(segment.get("text") or ""), layout_context)
                    if measured > hard_width + 0.5:
                        break
                    measured_segments.append({
                        **segment,
                        "width_px": round(measured, 1),
                    })
                else:
                    renderable_candidates.append({
                        **candidate,
                        "segments": measured_segments,
                    })
            candidates = renderable_candidates
        baseline_risk_signatures = {
            (
                str(risk.get("type") or ""),
                str(risk.get("category") or ""),
                tuple(int(value) for value in (risk.get("source_range") or [])),
                str(risk.get("left") or ""),
                str(risk.get("right") or ""),
            )
            for risk in detect_caption_sequence_risks(
                tokens,
                captions,
                hard_width_px=hard_width,
            ).get("actionable_issues")
            or []
        }
        semantically_safe_candidates: list[dict[str, Any]] = []
        for candidate in candidates:
            replacement: list[dict[str, Any]] = []
            cursor_i = start_i
            for segment in candidate.get("segments") or []:
                segment_end_i = int(segment["end_i"])
                segment_tokens = tokens[cursor_i : segment_end_i + 1]
                segment_text = "".join(
                    str(token.get("display_text") or token.get("text") or "")
                    for token in segment_tokens
                )
                replacement.append({
                    "token_ids": [
                        str(token.get("id") or "")
                        for token in segment_tokens
                    ],
                    "text": segment_text,
                    "display_text": segment_text,
                    "source_indices": [cursor_i, segment_end_i],
                    "width_px": float(segment.get("width_px") or 0.0),
                })
                cursor_i = segment_end_i + 1
            trial_captions = [
                *[dict(caption) for caption in captions[:caption_start]],
                *replacement,
                *[dict(caption) for caption in captions[caption_end + 1 :]],
            ]
            trial_audit = detect_caption_sequence_risks(
                tokens,
                trial_captions,
                hard_width_px=hard_width,
            )
            local_risks = []
            for risk in trial_audit.get("actionable_issues") or []:
                risk_signature = (
                    str(risk.get("type") or ""),
                    str(risk.get("category") or ""),
                    tuple(
                        int(value)
                        for value in (risk.get("source_range") or [])
                    ),
                    str(risk.get("left") or ""),
                    str(risk.get("right") or ""),
                )
                if risk_signature in baseline_risk_signatures:
                    continue
                source_range = risk.get("source_range") or []
                risk_caption_index = int(risk.get("caption_number") or 0) - 1
                touches_replacement = (
                    max(0, caption_start - 1)
                    <= risk_caption_index
                    <= min(
                        len(trial_captions) - 1,
                        caption_start + len(replacement),
                    )
                )
                touches_source = False
                if len(source_range) == 2:
                    risk_start = int(source_range[0])
                    risk_end = int(source_range[1])
                    touches_source = (
                        risk_end >= max(0, start_i - 1)
                        and risk_start
                        <= min(len(tokens) - 1, end_i + 1)
                    )
                if touches_replacement or touches_source:
                    local_risks.append(risk)
            if not local_risks:
                semantically_safe_candidates.append({
                    **candidate,
                    "deterministic_validation": "passed",
                })
        candidates = semantically_safe_candidates
        if not candidates:
            failures.append({
                "repair_id": repair_id,
                "caption_range": [caption_start + 1, caption_end + 1],
                "reason": "程序没有生成同时满足全部硬约束的候选",
            })
            continue
        context_before = [
            {
                "caption_number": index + 1,
                "text": str(
                    captions[index].get("display_text")
                    or captions[index].get("text")
                    or ""
                ),
            }
            for index in range(max(0, caption_start - 2), caption_start)
        ]
        context_after = [
            {
                "caption_number": index + 1,
                "text": str(
                    captions[index].get("display_text")
                    or captions[index].get("text")
                    or ""
                ),
            }
            for index in range(caption_end + 1, min(len(captions), caption_end + 3))
        ]
        task_specs.append({
            "repair_id": repair_id,
            "repair_ids": repair_ids,
            "caption_range": [caption_start + 1, caption_end + 1],
            "source_indices": [start_i, end_i],
            "context_before": context_before,
            "current_segments": [
                {
                    "caption_number": index + 1,
                    "text": str(
                        captions[index].get("display_text")
                        or captions[index].get("text")
                        or ""
                    ),
                    "pause_after_ms": _caption_pause_after_ms(
                        tokens,
                        int(captions[index].get("source_indices", [0, 0])[-1]),
                    ),
                    "prosody": _caption_prosody_after(
                        tokens,
                        int(captions[index].get("source_indices", [0, 0])[-1]),
                    ),
                }
                for index in range(caption_start, caption_end + 1)
            ],
            "context_after": context_after,
            "issues": span_issues,
            "candidates": candidates,
            "must_change": True,
        })

    if failures or not task_specs:
        return {
            "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
            "repairs": [],
            "rejections": [],
            "complete": not failures,
            "failures": failures,
            "usage": _empty_usage(),
            "api_calls": 0,
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "model": model,
            "decision_traces": [],
            "request_source": {},
        }

    readable_parts: list[str] = []
    for token_index, token in enumerate(tokens):
        readable_parts.append(str(token.get("display_text") or token.get("text") or ""))
        pause_ms = _caption_pause_after_ms(tokens, token_index)
        if pause_ms >= 100:
            readable_parts.append(f"[{pause_ms / 1000:.1f}s]")
    user_payload = {
        "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
        "source": {
            "full_transcript": "".join(readable_parts),
            "current_captions": [
                {
                    "caption_number": index + 1,
                    "text": str(
                        caption.get("display_text")
                        or caption.get("text")
                        or ""
                    ),
                }
                for index, caption in enumerate(captions)
            ],
            "tasks": task_specs,
        },
    }
    try:
        payload, call = _call_json_with_retry(
            base_url,
            api_key=api_key,
            model=model,
            system_prompt=CAPTION_SEQUENCE_BATCH_REPAIR_PROMPT,
            user_payload=user_payload,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            validator=lambda value: _normalize_caption_sequence_batch(
                value,
                task_specs,
            ),
            max_attempts=2,
            retry_feedback_chars=1200,
        )
        normalized = _normalize_caption_sequence_batch(payload, task_specs)
    except SemanticStageError as exc:
        return {
            "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
            "repairs": [],
            "rejections": [],
            "complete": False,
            "failures": [{"caption_range": [1, len(captions)], "reason": str(exc)[:1200]}],
            "usage": exc.usage,
            "api_calls": int(exc.attempt_count or 0),
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "model": model,
            "decision_traces": [],
            "request_source": user_payload["source"],
        }

    decisions = {
        str(decision["repair_id"]): decision
        for decision in normalized["decisions"]
    }
    repairs: list[dict[str, Any]] = []
    for task in task_specs:
        decision = decisions[str(task["repair_id"])]
        selected = next(
            candidate
            for candidate in task["candidates"]
            if str(candidate.get("choice_id") or "") == decision["choice_id"]
        )
        repairs.append({
            "repair_ids": task["repair_ids"],
            "repair_id": task["repair_id"],
            "caption_range": task["caption_range"],
            "source_indices": task["source_indices"],
            "segments": [
                {"text": segment["text"], "end_i": int(segment["end_i"])}
                for segment in selected["segments"]
            ],
            "choice_id": decision["choice_id"],
            "confidence": float(decision["confidence"]),
            "reason": str(decision["reason"]),
            "decision_source": "ai_batched_risk_reselection",
            "request_source": task,
        })
    return {
        "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
        "repairs": repairs,
        "rejections": [],
        "complete": True,
        "failures": [],
        "usage": call.get("usage") or _empty_usage(),
        "api_calls": int(call.get("attempt_count") or 1),
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "model": model,
        "decision_traces": [call],
        "request_source": user_payload["source"],
    }


def _unbreakable_caption_conflict(
    tokens: list[dict[str, Any]],
    start_i: int,
    end_i: int,
    *,
    layout_context: Any,
    hard_width: float,
) -> dict[str, Any] | None:
    local_tokens = tokens[start_i : end_i + 1]
    texts = [str(token.get("text") or "") for token in local_tokens]
    try:
        from llm_analysis import _lexical_protected_breaks

        protected_breaks, protected_source = _lexical_protected_breaks(texts)
    except (ImportError, AttributeError):
        protected_breaks, protected_source = set(), "unavailable"
    protected_breaks = set(protected_breaks)
    numeric_units = (
        "年", "个月", "月", "天", "小时", "分钟", "秒", "岁", "元", "块",
        "万", "亿", "家", "位", "名", "条", "次", "套", "台", "份", "斤",
        "米", "公里", "平方米", "%", "％",
    )
    for local_i in range(len(texts) - 1):
        if (
            re.search(r"[A-Za-z0-9]$", texts[local_i])
            and re.match(r"[A-Za-z0-9]", texts[local_i + 1])
        ):
            protected_breaks.add(local_i)
        if (
            re.search(r"[零〇一二三四五六七八九十百千万亿两0-9]+$", texts[local_i])
            and texts[local_i + 1].startswith(numeric_units)
        ):
            protected_breaks.add(local_i)
    unit_start = 0
    for local_i in range(len(texts)):
        if local_i < len(texts) - 1 and local_i in protected_breaks:
            continue
        unit_text = "".join(texts[unit_start : local_i + 1])
        visible = visible_caption_character_count(unit_text)
        measured = (
            measure_text(unit_text, layout_context)
            if layout_context is not None
            else 0.0
        )
        if (
            visible > MAX_AUTO_CAPTION_CHARACTERS
            or (hard_width and measured > hard_width + 0.5)
        ):
            return {
                "text": unit_text,
                "source": protected_source,
                "visible_characters": visible,
                "width_px": round(measured, 1),
                "hard_width_px": round(hard_width, 1),
            }
        unit_start = local_i + 1
    return None


def repair_caption_sequence_batch(
    tokens: list[dict[str, Any]],
    captions: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
    reasoning_effort: str = "disabled",
    reasoning_model: str | None = None,
    layout: dict[str, Any] | None = None,
    style: dict[str, Any] | None = None,
    width: int | None = None,
    height: int | None = None,
    forbidden_boundary_ends: set[int] | None = None,
) -> dict[str, Any]:
    """Let models choose among physical plans; semantic risks stay advisory."""
    started = time.perf_counter()
    layout_context = (
        build_layout_context(style, int(width), int(height))
        if style is not None and width and height
        else None
    )
    hard_width = float(
        (layout or {}).get("hard_width_px")
        or (layout_context.hard_width if layout_context is not None else 0.0)
        or 0.0
    )
    diagnostics: dict[str, Any] = {
        "initial_physical_issue_count": sum(
            1 for issue in issues if _is_hard_caption_issue(issue)
        ),
        "initial_soft_risk_count": sum(
            1 for issue in issues if not _is_hard_caption_issue(issue)
        ),
        "original_candidate_count": 0,
        "pixel_valid_candidate_count": 0,
        "physical_valid_candidate_count": 0,
        "candidate_soft_risk_count": 0,
        "window_expansion_count": 0,
        "flash_retry_count": 0,
        "pro_escalation_count": 0,
        "physical_failures": [],
        "task_count": 0,
        "batch_count": 0,
    }

    spans: list[tuple[int, int]] = []
    for issue in issues:
        if float(issue.get("confidence") or 0) < 0.97:
            continue
        caption_index = int(issue.get("caption_number") or 0) - 1
        if not 0 <= caption_index < len(captions):
            continue
        issue_type = str(issue.get("type") or "")
        if issue_type == "misplaced_boundary":
            spans.append((caption_index, min(len(captions) - 1, caption_index + 1)))
        elif issue_type == "short_fragment":
            spans.append((
                max(0, caption_index - 1),
                min(len(captions) - 1, caption_index + 1),
            ))
        else:
            spans.append((caption_index, caption_index))

    def merge_spans(values: list[tuple[int, int]]) -> list[list[int]]:
        merged: list[list[int]] = []
        for start, end in sorted(set(values)):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return merged

    merged_spans = merge_spans(spans)

    def split_span_limits(values: list[list[int]]) -> list[list[int]]:
        limited: list[list[int]] = []
        for original_start, original_end in values:
            cursor = original_start
            while cursor <= original_end:
                next_end = min(original_end, cursor + 4)
                while next_end > cursor:
                    token_start, token_end = (
                        int(captions[cursor].get("source_indices", [0, 0])[0]),
                        int(captions[next_end].get("source_indices", [0, 0])[-1]),
                    )
                    if token_end - token_start + 1 <= 64:
                        break
                    next_end -= 1
                limited.append([cursor, next_end])
                cursor = next_end + 1
        return limited

    merged_spans = split_span_limits(merged_spans)

    def span_source_range(caption_start: int, caption_end: int) -> tuple[int, int]:
        return (
            int(captions[caption_start].get("source_indices", [0, 0])[0]),
            int(captions[caption_end].get("source_indices", [0, 0])[-1]),
        )

    def trial_captions_for(
        candidate: dict[str, Any],
        caption_start: int,
        caption_end: int,
        start_i: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        replacement: list[dict[str, Any]] = []
        cursor_i = start_i
        for segment in candidate.get("segments") or []:
            segment_end_i = int(segment["end_i"])
            segment_tokens = tokens[cursor_i : segment_end_i + 1]
            segment_text = "".join(
                str(token.get("display_text") or token.get("text") or "")
                for token in segment_tokens
            )
            replacement.append({
                "token_ids": [str(token.get("id") or "") for token in segment_tokens],
                "text": segment_text,
                "display_text": segment_text,
                "source_indices": [cursor_i, segment_end_i],
                "width_px": float(segment.get("width_px") or 0.0),
            })
            cursor_i = segment_end_i + 1
        trial = [
            *[dict(caption) for caption in captions[:caption_start]],
            *replacement,
            *[dict(caption) for caption in captions[caption_end + 1 :]],
        ]
        return trial, replacement

    def candidate_bundle(
        caption_start: int,
        caption_end: int,
    ) -> dict[str, Any]:
        start_i, end_i = span_source_range(caption_start, caption_end)
        span_issues = [
            issue
            for issue in issues
            if caption_start + 1
            <= int(issue.get("caption_number") or 0)
            <= caption_end + 1
        ]
        hard_issues = [issue for issue in span_issues if _is_hard_caption_issue(issue)]
        forbidden_end_indices = set(forbidden_boundary_ends or set())
        forbidden_end_indices.update(
            int(captions[int(issue["caption_number"]) - 1]["source_indices"][1])
            for issue in hard_issues
            if str(issue.get("type") or "") == "misplaced_boundary"
        )
        required_internal_ranges = [
            (
                int(captions[int(issue["caption_number"]) - 1]["source_indices"][0]),
                int(captions[int(issue["caption_number"]) - 1]["source_indices"][1]),
            )
            for issue in hard_issues
            if str(issue.get("type") or "") == "missing_boundary"
        ]
        current_internal_ends = {
            int(captions[index].get("source_indices", [0, 0])[-1])
            for index in range(caption_start, caption_end)
        }
        raw_candidates = _build_caption_sequence_choices(
            tokens[start_i : end_i + 1],
            global_start_i=start_i,
            current_internal_ends=current_internal_ends,
            forbidden_end_indices=forbidden_end_indices,
            required_internal_ranges=required_internal_ranges,
            limit=32,
        )
        renderable: list[dict[str, Any]] = []
        for candidate in raw_candidates:
            measured_segments: list[dict[str, Any]] = []
            for segment in candidate.get("segments") or []:
                measured = (
                    measure_text(str(segment.get("text") or ""), layout_context)
                    if layout_context is not None
                    else 0.0
                )
                if hard_width and measured > hard_width + 0.5:
                    break
                measured_segments.append({
                    **segment,
                    "width_px": round(measured, 1),
                })
            else:
                renderable.append({
                    **candidate,
                    "segments": measured_segments,
                })

        physical_candidates: list[dict[str, Any]] = []
        for candidate in renderable:
            trial, replacement = trial_captions_for(
                candidate, caption_start, caption_end, start_i
            )
            trial_risks = list(
                detect_caption_sequence_risks(
                    tokens,
                    trial,
                    hard_width_px=hard_width,
                ).get("actionable_issues")
                or []
            )
            local_risks: list[dict[str, Any]] = []
            hard_risks: list[dict[str, Any]] = []
            for risk in trial_risks:
                source_range = risk.get("source_range") or []
                boundary_end = risk.get("boundary_end_i")
                touches_boundary = (
                    boundary_end is not None
                    and start_i - 1 <= int(boundary_end) <= end_i
                )
                touches_source = False
                hard_touches_source = False
                if len(source_range) == 2:
                    touches_source = (
                        int(source_range[1]) >= max(0, start_i - 1)
                        and int(source_range[0]) <= min(len(tokens) - 1, end_i + 1)
                    )
                    hard_touches_source = (
                        int(source_range[1]) >= start_i
                        and int(source_range[0]) <= end_i
                    )
                touches = touches_boundary or touches_source
                if not touches:
                    continue
                if _is_hard_caption_issue(risk):
                    # A neighboring caption may already have its own hard
                    # overflow task. It must not invalidate every candidate in
                    # this disjoint window.
                    if touches_boundary or hard_touches_source:
                        hard_risks.append(risk)
                else:
                    local_risks.append({
                        "type": str(risk.get("type") or ""),
                        "category": str(risk.get("category") or ""),
                        "left": str(risk.get("left") or ""),
                        "right": str(risk.get("right") or ""),
                        "reason": str(risk.get("reason") or "")[:300],
                    })
            if hard_risks:
                continue
            physical_candidates.append({
                **candidate,
                "physical_validation": "passed",
                "soft_risks": local_risks,
            })
        return {
            "caption_start": caption_start,
            "caption_end": caption_end,
            "start_i": start_i,
            "end_i": end_i,
            "span_issues": span_issues,
            "hard_issues": hard_issues,
            "raw_count": len(raw_candidates),
            "pixel_count": len(renderable),
            "candidates": physical_candidates,
        }

    def expanded_range(
        caption_start: int,
        caption_end: int,
        *,
        minimum_start: int,
        maximum_end: int,
    ) -> tuple[int, int, int]:
        expansion_count = 0
        while True:
            bundle = candidate_bundle(caption_start, caption_end)
            candidates = bundle["candidates"]
            needs_more_context = (
                not candidates
                or all(candidate.get("soft_risks") for candidate in candidates)
            )
            if not needs_more_context:
                return caption_start, caption_end, expansion_count
            options = [
                (
                    max(minimum_start, caption_start - 1),
                    min(maximum_end, caption_end + 1),
                ),
                (max(minimum_start, caption_start - 1), caption_end),
                (caption_start, min(maximum_end, caption_end + 1)),
            ]
            selected: tuple[int, int] | None = None
            for next_start, next_end in options:
                if (next_start, next_end) == (caption_start, caption_end):
                    continue
                if next_end - next_start + 1 > 5:
                    continue
                token_start, token_end = span_source_range(next_start, next_end)
                if token_end - token_start + 1 > 64:
                    continue
                selected = (next_start, next_end)
                break
            if selected is None:
                return caption_start, caption_end, expansion_count
            caption_start, caption_end = selected
            expansion_count += 1

    # Each task may expand only into the unused gap before the next task. This
    # keeps windows disjoint and preserves the 5-caption/64-token ceiling.
    base_spans = [list(span) for span in merged_spans]
    expanded_spans: list[list[int]] = []
    for span_index, (caption_start, caption_end) in enumerate(base_spans):
        minimum_start = (
            base_spans[span_index - 1][1] + 1 if span_index else 0
        )
        maximum_end = (
            base_spans[span_index + 1][0] - 1
            if span_index + 1 < len(base_spans)
            else len(captions) - 1
        )
        next_start, next_end, count = expanded_range(
            caption_start,
            caption_end,
            minimum_start=minimum_start,
            maximum_end=maximum_end,
        )
        expanded_spans.append([next_start, next_end])
        diagnostics["window_expansion_count"] += count
    merged_spans = expanded_spans

    task_specs: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for caption_start, caption_end in merged_spans:
        bundle = candidate_bundle(caption_start, caption_end)
        candidates = list(bundle["candidates"])
        diagnostics["original_candidate_count"] += int(bundle["raw_count"])
        diagnostics["pixel_valid_candidate_count"] += int(bundle["pixel_count"])
        diagnostics["physical_valid_candidate_count"] += len(candidates)
        diagnostics["candidate_soft_risk_count"] += sum(
            1 for candidate in candidates if candidate.get("soft_risks")
        )
        span_issues = list(bundle["span_issues"])
        hard_issues = list(bundle["hard_issues"])
        repair_ids = [
            str(
                issue.get("repair_id")
                or f"R{int(issue.get('caption_number') or 0):04d}"
            )
            for issue in span_issues
        ]
        repair_id = "+".join(repair_ids)
        if hard_issues and not candidates:
            text = "".join(
                str(token.get("display_text") or token.get("text") or "")
                for token in tokens[bundle["start_i"] : bundle["end_i"] + 1]
            )
            conflict = _unbreakable_caption_conflict(
                tokens,
                bundle["start_i"],
                bundle["end_i"],
                layout_context=layout_context,
                hard_width=hard_width,
            )
            if conflict:
                reason = (
                    "无物理路径：单个不可拆单元"
                    f"“{conflict['text']}”本身为{conflict['visible_characters']}字/"
                    f"{conflict['width_px']:.1f}px，超过"
                    f"{MAX_AUTO_CAPTION_CHARACTERS}字/{hard_width:.1f}px；"
                    f"保护来源={conflict['source']}"
                )
            else:
                reason = (
                    "无物理路径：候选图无法在不拆 ASR token、业务词、连续英文或"
                    f"数字单位的条件下完整覆盖“{text[:80]}”；"
                    "这不是语义风险，请检查token或预设容量冲突"
                )
            failure = {
                "error_type": "physical_path_unavailable",
                "repair_id": repair_id,
                "caption_range": [caption_start + 1, caption_end + 1],
                "source_indices": [bundle["start_i"], bundle["end_i"]],
                "reason": reason,
            }
            failures.append(failure)
            diagnostics["physical_failures"].append(failure)
            continue
        if not candidates and not hard_issues:
            # A physically valid current plan with only advisory risks needs no
            # alternate plan in order for Flash to choose KEEP_CURRENT.
            candidates = []
        context_before = [
            {
                "caption_number": index + 1,
                "text": str(
                    captions[index].get("display_text")
                    or captions[index].get("text")
                    or ""
                ),
            }
            for index in range(max(0, caption_start - 2), caption_start)
        ]
        context_after = [
            {
                "caption_number": index + 1,
                "text": str(
                    captions[index].get("display_text")
                    or captions[index].get("text")
                    or ""
                ),
            }
            for index in range(caption_end + 1, min(len(captions), caption_end + 3))
        ]
        task_specs.append({
            "repair_id": repair_id,
            "repair_ids": repair_ids,
            "caption_range": [caption_start + 1, caption_end + 1],
            "source_indices": [bundle["start_i"], bundle["end_i"]],
            "context_before": context_before,
            "current_segments": [
                {
                    "caption_number": index + 1,
                    "text": str(
                        captions[index].get("display_text")
                        or captions[index].get("text")
                        or ""
                    ),
                    "pause_after_ms": _caption_pause_after_ms(
                        tokens,
                        int(captions[index].get("source_indices", [0, 0])[-1]),
                    ),
                    "prosody": _caption_prosody_after(
                        tokens,
                        int(captions[index].get("source_indices", [0, 0])[-1]),
                    ),
                }
                for index in range(caption_start, caption_end + 1)
            ],
            "context_after": context_after,
            "issues": span_issues,
            "candidates": candidates,
            "must_change": bool(hard_issues),
        })

    diagnostics["task_count"] = len(task_specs)
    if failures or not task_specs:
        return {
            "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
            "repairs": [],
            "rejections": [],
            "complete": not failures,
            "failures": failures,
            "usage": _empty_usage(),
            "api_calls": 0,
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "model": model,
            "decision_traces": [],
            "request_source": {},
            "diagnostics": diagnostics,
        }

    readable_parts: list[str] = []
    for token_index, token in enumerate(tokens):
        readable_parts.append(str(token.get("display_text") or token.get("text") or ""))
        pause_ms = _caption_pause_after_ms(tokens, token_index)
        if pause_ms >= 100:
            readable_parts.append(f"[{pause_ms / 1000:.1f}s]")
    common_source = {
        "full_transcript": "".join(readable_parts),
        "current_captions": [
            {
                "caption_number": index + 1,
                "text": str(
                    caption.get("display_text")
                    or caption.get("text")
                    or ""
                ),
            }
            for index, caption in enumerate(captions)
        ],
    }

    def public_task(task: dict[str, Any]) -> dict[str, Any]:
        public_candidates: list[dict[str, Any]] = []
        boundary_evidence: dict[str, dict[str, Any]] = {}
        for candidate in task.get("candidates") or []:
            risk_codes: list[str] = []
            for risk in candidate.get("soft_risks") or []:
                code = str(
                    risk.get("category") or risk.get("type") or "semantic"
                )
                if code not in risk_codes:
                    risk_codes.append(code)
                if len(risk_codes) >= 4:
                    break
            segments = list(candidate.get("segments") or [])
            for segment in segments[:-1]:
                end_key = str(int(segment.get("end_i") or 0))
                boundary_evidence[end_key] = {
                    "pause_after_ms": int(segment.get("pause_after_ms") or 0),
                    "prosody_strength": str(
                        segment.get("prosody_strength") or "none"
                    ),
                }
            public_candidates.append({
                "choice_id": str(candidate.get("choice_id") or ""),
                "segments": [
                    {"text": str(segment.get("text") or "")}
                    for segment in segments
                ],
                "boundary_end_ids": [
                    int(segment.get("end_i") or 0)
                    for segment in segments[:-1]
                ],
                "soft_risks": risk_codes,
            })
        return {
            "repair_id": str(task.get("repair_id") or ""),
            "repair_ids": list(task.get("repair_ids") or []),
            "caption_range": list(task.get("caption_range") or []),
            "context_before": list(task.get("context_before") or []),
            "current_segments": list(task.get("current_segments") or []),
            "context_after": list(task.get("context_after") or []),
            "issues": [
                {
                    "type": str(issue.get("type") or ""),
                    "category": str(issue.get("category") or ""),
                    "reason": str(issue.get("reason") or "")[:300],
                }
                for issue in task.get("issues") or []
            ],
            "boundary_evidence": boundary_evidence,
            "candidates": public_candidates,
            "must_change": bool(task.get("must_change")),
        }

    def chunk_tasks(values: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        chunks: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        base_chars = len(json.dumps(
            common_source,
            ensure_ascii=False,
            separators=(",", ":"),
        ))
        current_chars = base_chars
        for task in values:
            # Chinese JSON averages roughly 3-4 characters per input token.
            task_chars = len(json.dumps(
                public_task(task),
                ensure_ascii=False,
                separators=(",", ":"),
            ))
            if current and (len(current) >= 20 or current_chars + task_chars > 42000):
                chunks.append(current)
                current = []
                current_chars = base_chars
            current.append(task)
            current_chars += task_chars
        if current:
            chunks.append(current)
        return chunks

    usage = _empty_usage()
    decision_traces: list[dict[str, Any]] = []
    decisions: dict[str, dict[str, Any]] = {}
    protocol_errors: dict[str, str] = {}
    api_calls = 0

    def call_task_chunk(
        task_chunk: list[dict[str, Any]],
        *,
        selected_model: str,
        stage: str,
        previous_errors: dict[str, str] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, str], SemanticStageError | None]:
        nonlocal usage, api_calls
        source = {
            **common_source,
            "tasks": [public_task(task) for task in task_chunk],
            "stage": stage,
        }
        if previous_errors:
            source["validation_feedback"] = previous_errors
        try:
            payload, trace = _call_json_with_retry(
                base_url,
                api_key=api_key,
                model=selected_model,
                system_prompt=(
                    CAPTION_SEQUENCE_BATCH_REPAIR_PROMPT
                    + (
                        "\n这是 Flash 连续两次未能合法回答后的疑难升级。"
                        "请逐项从同一候选中作出合法选择，不得重写文字。"
                        if stage == "pro_escalation"
                        else ""
                    )
                ),
                user_payload={
                    "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
                    "source": source,
                },
                timeout=timeout,
                reasoning_effort=(
                    reasoning_effort if stage == "pro_escalation" else "disabled"
                ),
                validator=lambda value: (
                    None
                    if isinstance(value, dict)
                    else (_ for _ in ()).throw(ValueError("响应必须是 JSON 对象"))
                ),
                max_attempts=1,
            )
        except SemanticStageError as exc:
            usage = _add_usage(usage, exc.usage)
            api_calls += int(exc.attempt_count or 1)
            return [], {
                str(task["repair_id"]): str(exc)[:800]
                for task in task_chunk
            }, exc
        trace["stage"] = stage
        decision_traces.append(trace)
        usage = _add_usage(usage, trace.get("usage") or {})
        api_calls += int(trace.get("attempt_count") or 1)
        valid, errors = _normalize_caption_sequence_batch_partial(payload, task_chunk)
        return valid, errors, None

    diagnostics["batch_count"] = len(chunk_tasks(task_specs))
    unresolved: dict[str, dict[str, Any]] = {
        str(task["repair_id"]): task for task in task_specs
    }
    fatal_error: SemanticStageError | None = None
    for chunk in chunk_tasks(task_specs):
        valid, errors, call_error = call_task_chunk(
            chunk, selected_model=model, stage="flash_initial"
        )
        for decision in valid:
            decision["_decision_stage"] = "flash_initial"
            decisions[str(decision["repair_id"])] = decision
            unresolved.pop(str(decision["repair_id"]), None)
        protocol_errors.update(errors)
        if call_error is not None and call_error.fatal:
            fatal_error = call_error
            break

    if fatal_error is None and unresolved:
        diagnostics["flash_retry_count"] = 1
        retry_tasks = list(unresolved.values())
        for chunk in chunk_tasks(retry_tasks):
            feedback = {
                str(task["repair_id"]): protocol_errors.get(
                    str(task["repair_id"]), "上次响应未通过协议"
                )
                for task in chunk
            }
            valid, errors, call_error = call_task_chunk(
                chunk,
                selected_model=model,
                stage="flash_retry",
                previous_errors=feedback,
            )
            for decision in valid:
                decision["_decision_stage"] = "flash_retry"
                decisions[str(decision["repair_id"])] = decision
                unresolved.pop(str(decision["repair_id"]), None)
                protocol_errors.pop(str(decision["repair_id"]), None)
            protocol_errors.update(errors)
            if call_error is not None and call_error.fatal:
                fatal_error = call_error
                break

    pro_model = str(reasoning_model or "").strip()
    if fatal_error is None and unresolved and pro_model:
        diagnostics["pro_escalation_count"] = len(unresolved)
        escalation_tasks = list(unresolved.values())
        for chunk in chunk_tasks(escalation_tasks):
            feedback = {
                str(task["repair_id"]): protocol_errors.get(
                    str(task["repair_id"]), "Flash 两次响应均不合法"
                )
                for task in chunk
            }
            valid, errors, call_error = call_task_chunk(
                chunk,
                selected_model=pro_model,
                stage="pro_escalation",
                previous_errors=feedback,
            )
            for decision in valid:
                decision["_decision_stage"] = "pro_escalation"
                decisions[str(decision["repair_id"])] = decision
                unresolved.pop(str(decision["repair_id"]), None)
                protocol_errors.pop(str(decision["repair_id"]), None)
            protocol_errors.update(errors)
            if call_error is not None and call_error.fatal:
                fatal_error = call_error
                break

    if unresolved:
        error_type = (
            "external_dependency_failure"
            if fatal_error is not None
            else "pro_escalation_failure"
            if pro_model
            else "flash_protocol_failure"
        )
        failures.extend({
            "error_type": error_type,
            "repair_id": repair_id,
            "caption_range": task["caption_range"],
            "reason": protocol_errors.get(
                repair_id,
                "Flash 连续两次未合法选择，且未配置 Pro 疑难模型",
            ),
        } for repair_id, task in unresolved.items())

    repairs: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    for task in task_specs:
        decision = decisions.get(str(task["repair_id"]))
        if decision is None:
            continue
        if decision["choice_id"] == "KEEP_CURRENT":
            rejections.append({
                "repair_ids": task["repair_ids"],
                "repair_id": task["repair_id"],
                "caption_range": task["caption_range"],
                "choice_id": "KEEP_CURRENT",
                "confidence": float(decision["confidence"]),
                "reason": str(decision["reason"]),
                "decision_source": "ai_kept_soft_risk",
                "request_source": task,
            })
            continue
        selected = next(
            candidate
            for candidate in task["candidates"]
            if str(candidate.get("choice_id") or "") == decision["choice_id"]
        )
        repairs.append({
            "repair_ids": task["repair_ids"],
            "repair_id": task["repair_id"],
            "caption_range": task["caption_range"],
            "source_indices": task["source_indices"],
            "segments": [
                {"text": segment["text"], "end_i": int(segment["end_i"])}
                for segment in selected["segments"]
            ],
            "choice_id": decision["choice_id"],
            "confidence": float(decision["confidence"]),
            "reason": str(decision["reason"]),
            "decision_source": (
                "pro_difficult_reselection"
                if decision.get("_decision_stage") == "pro_escalation"
                else "flash_batched_reselection"
            ),
            "request_source": task,
        })
    return {
        "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
        "repairs": repairs,
        "rejections": rejections,
        "complete": not failures,
        "failures": failures,
        "usage": usage,
        "api_calls": api_calls,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "model": model,
        "reasoning_model": pro_model,
        "decision_traces": decision_traces,
        "request_source": {
            **common_source,
            "tasks": [public_task(task) for task in task_specs],
        },
        "diagnostics": diagnostics,
    }


def apply_caption_sequence_repairs(
    tokens: list[dict[str, Any]],
    captions: list[dict[str, Any]],
    repair_result: dict[str, Any],
    *,
    layout: dict[str, Any],
    style: dict[str, Any] | None,
    width: int | None,
    height: int | None,
    allow_partial: bool = False,
) -> list[dict[str, Any]]:
    if not repair_result.get("complete") and not allow_partial:
        raise ValueError("字幕连贯性修复未完整通过")
    repairs = [row for row in repair_result.get("repairs") or [] if isinstance(row, dict)]
    by_start: dict[int, dict[str, Any]] = {}
    occupied_caption_indices: set[int] = set()
    for repair_index, repair in enumerate(repairs, start=1):
        caption_range = repair.get("caption_range") or []
        if len(caption_range) != 2:
            raise ValueError(f"repairs[{repair_index}] caption_range 无效")
        caption_start = int(caption_range[0]) - 1
        caption_end = int(caption_range[1]) - 1
        if not 0 <= caption_start <= caption_end < len(captions):
            raise ValueError(f"repairs[{repair_index}] caption_range 越界")
        claimed = set(range(caption_start, caption_end + 1))
        if claimed & occupied_caption_indices:
            raise ValueError("字幕连贯性修复范围重叠")
        occupied_caption_indices.update(claimed)
        by_start[caption_start] = repair

    context = (
        build_layout_context(style, int(width), int(height))
        if style is not None and width and height
        else None
    )
    hard_width = float(
        layout.get("hard_width_px")
        or (context.hard_width if context is not None else 0.0)
    )
    result: list[dict[str, Any]] = []
    caption_index = 0
    while caption_index < len(captions):
        repair = by_start.get(caption_index)
        if repair is None:
            result.append(dict(captions[caption_index]))
            caption_index += 1
            continue
        caption_end = int(repair["caption_range"][1]) - 1
        cursor = int(captions[caption_index].get("source_indices", [0, 0])[0])
        expected_end = int(captions[caption_end].get("source_indices", [0, 0])[-1])
        for segment_index, segment in enumerate(repair.get("segments") or [], start=1):
            end_i = int(segment.get("end_i"))
            if not cursor <= end_i <= expected_end:
                raise ValueError("字幕连贯性修复 token 范围越界")
            span = tokens[cursor : end_i + 1]
            text = "".join(str(token.get("text") or "") for token in span).strip()
            if text != str(segment.get("text") or ""):
                raise ValueError("字幕连贯性修复本地重建文本不一致")
            visible_characters = visible_caption_character_count(text)
            if visible_characters > MAX_AUTO_CAPTION_CHARACTERS:
                raise ValueError(f"修复字幕[{segment_index}] 超过 {MAX_AUTO_CAPTION_CHARACTERS} 字")
            measured = measure_text(text, context) if context is not None else 0.0
            if hard_width and measured > hard_width + 0.5:
                raise ValueError(
                    f"修复字幕[{segment_index}]“{text}” {measured:.1f}px 超过 {hard_width:.1f}px"
                )
            result.append({
                "token_ids": [str(token.get("id") or "") for token in span],
                "text": text,
                "display_text": text,
                "model_display_text": None,
                "source_indices": [cursor, end_i],
                "width_px": round(measured, 1) if context is not None else None,
                "sequence_repair": True,
            })
            cursor = end_i + 1
        if cursor != expected_end + 1:
            raise ValueError("字幕连贯性修复没有完整覆盖目标范围")
        caption_index = caption_end + 1

    expected_indices = [
        index
        for caption in captions
        for index in range(int(caption["source_indices"][0]), int(caption["source_indices"][1]) + 1)
    ]
    actual_indices = [
        index
        for caption in result
        for index in range(int(caption["source_indices"][0]), int(caption["source_indices"][1]) + 1)
    ]
    if actual_indices != expected_indices:
        raise ValueError("字幕连贯性修复后 token 覆盖或顺序发生变化")
    return result


def _boundary_candidates(
    tokens: list[dict[str, Any]],
    start_i: int,
    end_i: int,
    *,
    context_start_i: int | None = None,
    context_end_i: int | None = None,
) -> list[dict[str, Any]]:
    context_start = start_i if context_start_i is None else context_start_i
    context_end = end_i + 1 if context_end_i is None else context_end_i
    result: list[dict[str, Any]] = []
    for after_i in range(start_i, end_i + 1):
        if after_i >= len(tokens) - 1:
            break
        token_end = float(tokens[after_i].get("end", tokens[after_i].get("start", 0)) or 0)
        next_start = float(tokens[after_i + 1].get("start", token_end) or token_end)
        result.append({
            "id": f"B{after_i:06d}",
            "left": "".join(
                str(token.get("text") or "")
                for token in tokens[max(context_start, after_i - 7) : after_i + 1]
            ),
            "right": "".join(
                str(token.get("text") or "")
                for token in tokens[after_i + 1 : min(context_end + 1, after_i + 9)]
            ),
            "pause_ms": max(0, round((next_start - token_end) * 1000)),
        })
    return result


def _caption_source_group(token: dict[str, Any]) -> str:
    value = str(token.get("id") or "")
    match = re.match(r"^(u\d+|s\d+)", value)
    return match.group(1) if match else re.split(r"-(?:w|edit)-?", value, maxsplit=1)[0]


def _build_caption_windows(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign every internal boundary to one short target with surrounding context.

    Target ranges never overlap, so an arbitrary model-window edge cannot leak into
    the final subtitle path. Context overlaps freely and is read-only evidence.
    """
    if len(tokens) < 2:
        return []
    windows: list[dict[str, Any]] = []
    candidate_last_i = len(tokens) - 2
    for window_index, target_start_i in enumerate(
        range(0, candidate_last_i + 1, CAPTION_TARGET_TOKENS), start=1
    ):
        target_end_i = min(candidate_last_i, target_start_i + CAPTION_TARGET_TOKENS - 1)
        context_start_i = max(0, target_start_i - CAPTION_CONTEXT_TOKENS)
        context_end_i = min(len(tokens) - 1, target_end_i + 1 + CAPTION_CONTEXT_TOKENS)
        accepted_start_i = target_start_i
        accepted_end_i = target_end_i
        window_id = f"W{window_index:03d}"
        readable_parts: list[str] = []
        for index in range(context_start_i, context_end_i + 1):
            if index == target_start_i:
                readable_parts.append("<TARGET>")
            readable_parts.append(str(tokens[index].get("text") or ""))
            if index == min(len(tokens) - 1, target_end_i + 1):
                readable_parts.append("</TARGET>")
            if index < context_end_i:
                token_end = float(tokens[index].get("end", tokens[index].get("start", 0)) or 0)
                next_start = float(tokens[index + 1].get("start", token_end) or token_end)
                pause_ms = max(0, round((next_start - token_end) * 1000))
                if pause_ms >= SEMANTIC_PAUSE_MARKER_MS:
                    readable_parts.append(f"[{pause_ms / 1000:.1f}s]")
                if _caption_source_group(tokens[index]) != _caption_source_group(tokens[index + 1]):
                    readable_parts.append("<UTTERANCE>")
        public = {
            "window_id": window_id,
            "start_seconds": round(float(tokens[target_start_i].get("start", 0) or 0), 3),
            "end_seconds": round(float(tokens[target_end_i].get("end", 0) or 0), 3),
            "context_before": "".join(
                str(token.get("text") or "")
                for token in tokens[context_start_i:target_start_i]
            ),
            "target_text": "".join(
                str(token.get("text") or "")
                for token in tokens[target_start_i : target_end_i + 2]
            ),
            "context_after": "".join(
                str(token.get("text") or "")
                for token in tokens[target_end_i + 2 : context_end_i + 1]
            ),
            "readable_transcript": "".join(readable_parts),
            "business_terms": [],
        }
        windows.append({
            "window_id": window_id,
            "target_start_i": target_start_i,
            "target_end_i": target_end_i,
            "accepted_start_i": accepted_start_i,
            "accepted_end_i": accepted_end_i,
            "context_start_i": context_start_i,
            "context_end_i": context_end_i,
            "anchor_map": {},
            "public": public,
        })
    return windows


def _caption_path_error(tokens: list[dict[str, Any]], boundaries: dict[int, dict[str, Any]]) -> str:
    """Require AI-rated boundaries to cover the whole transcript under 11 chars."""
    if not tokens:
        return "字幕规划没有输入 token"
    last_i = len(tokens) - 1
    candidate_ends = sorted({*boundaries.keys(), last_i})
    reachable: set[int] = {0}
    furthest = 0
    for cursor in range(len(tokens)):
        if cursor not in reachable:
            continue
        furthest = max(furthest, cursor)
        for end_i in candidate_ends:
            if end_i < cursor:
                continue
            text = "".join(str(token.get("text") or "") for token in tokens[cursor : end_i + 1]).strip()
            if visible_caption_character_count(text) > MAX_AUTO_CAPTION_CHARACTERS:
                break
            reachable.add(end_i + 1)
    if len(tokens) in reachable:
        return ""
    conflict_end = min(last_i, furthest + MAX_AUTO_CAPTION_CHARACTERS + 6)
    conflict_text = "".join(str(token.get("text") or "") for token in tokens[furthest : conflict_end + 1])
    return (
        f"AI 语义边界不足以覆盖全文：从 token {furthest} 开始不存在不超过 "
        f"{MAX_AUTO_CAPTION_CHARACTERS} 字的合法路径；冲突片段=“{conflict_text}”"
    )


def _repair_focus_token(feedback: str) -> int | None:
    """Extract the deterministic compiler's first unreachable token."""
    if not feedback:
        return None
    match = re.search(r"(?:从\s*token\s*|token\s*[=:]\s*)(\d+)", feedback, re.IGNORECASE)
    return int(match.group(1)) if match else None


def merge_caption_plans(
    tokens: list[dict[str, Any]], plans: list[dict[str, Any]]
) -> dict[str, Any]:
    """Union repair responses so a retry cannot erase valid earlier boundaries."""
    if not plans:
        return {"status": "failed", "reason": "没有字幕规划响应", "caption_ends": [], "allowed_breaks": []}
    external_failure = next(
        (plan for plan in plans if plan.get("failure_kind") == "external_dependency"),
        None,
    )
    if external_failure is not None:
        return {
            **external_failure,
            "status": "failed",
            "failure_kind": "external_dependency",
            "reason": str(external_failure.get("reason") or "DeepSeek API 外部依赖错误"),
            "merged_plan_count": len(plans),
        }
    merged = dict(plans[-1])
    boundary_map: dict[int, dict[str, Any]] = {}
    for plan in plans:
        for row in plan.get("allowed_breaks") or []:
            if not isinstance(row, dict):
                continue
            after_i = int(row.get("after_i"))
            previous = boundary_map.get(after_i)
            if previous is None:
                boundary_map[after_i] = dict(row)
                continue
            support_count = int(previous.get("support_count") or 1) + int(
                row.get("support_count") or 1
            )
            mandatory_votes = int(previous.get("mandatory_votes") or 0) + int(
                row.get("mandatory_votes") or 0
            )
            if float(row.get("score", 0)) > float(previous.get("score", 0)):
                previous.update(row)
            previous["support_count"] = support_count
            previous["mandatory_votes"] = mandatory_votes
    for row in boundary_map.values():
        if row.get("grade") == "mandatory":
            row["model_grade"] = "mandatory"
            if not (
                int(row.get("support_count") or 1) >= 2
                and int(row.get("mandatory_votes") or 0) >= 1
            ):
                row["grade"] = "preferred"
                row["score"] = BOUNDARY_GRADES["preferred"]
    error = _caption_path_error(tokens, boundary_map)
    merged.update({
        "status": "failed" if error else "ok",
        "reason": error,
        "caption_ends": [len(tokens) - 1] if tokens else [],
        "allowed_breaks": [boundary_map[index] for index in sorted(boundary_map)],
        "boundaries": [boundary_map[index] for index in sorted(boundary_map)],
        "merged_plan_count": len(plans),
    })
    return merged


def _find_spans(
    tokens: list[dict[str, Any]],
    source_text: str,
    *,
    anchor_start: int,
    anchor_end: int,
    search_end: int,
) -> list[tuple[int, int]]:
    matches: list[tuple[int, int]] = []
    for start in range(anchor_start, min(anchor_end, search_end) + 1):
        current = ""
        for end in range(start, search_end + 1):
            current += str(tokens[end].get("text") or "")
            if current == source_text:
                matches.append((start, end))
                break
            if len(current) >= len(source_text) or not source_text.startswith(current):
                break
    return matches
