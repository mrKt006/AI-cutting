from __future__ import annotations

import hashlib
import http.client
import difflib
import json
import re
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable


SEMANTIC_EDIT_VERSION = "semantic-edit-decisions-v1"
SEMANTIC_PROMPT_VERSION = "2026-07-23-calibrated-consensus-audit-v29"
SEMANTIC_WINDOW_SECONDS = 600.0
SEMANTIC_WINDOW_OVERLAP_SECONDS = 45.0
SEMANTIC_ANCHOR_TOKENS = 24
SEMANTIC_PAUSE_MARKER_MS = 250

CANDIDATE_PROMPT = """你是中文口播视频的语义编辑候选发现器。对于十分钟以内视频，你会收到整条口播的可读文案；更长视频才会使用重叠窗口。<A001> 是短锚点，[0.8s] 是真实停顿。只找出可能的纠错和口播失败候选，不做字幕断句，也不决定最终删除。

目标：在不损失事实、逻辑、语气和表达意图的前提下，找出所有可能属于说错、卡顿、放弃、改口或重复重说的片段，使最终口播紧凑、干净、没有失败尝试和无贡献的重复。候选阶段宁可多报不确定候选交给独立复核，也不能只找字面完全相同的重复。

只返回严格 JSON：
{"version":"semantic-edit-candidates-v2","corrections":[{"anchor":"A001","source_text":"从原文精确复制的连续文字","occurrence":1,"replacement":"纠正文字","confidence":0.0,"reason":"证据"}],"deletions":[{"anchor":"A001","source_text":"从原文精确复制的连续文字","occurrence":1,"type":"stutter|false_start|exact_repeat|semantic_repeat","confidence":0.0,"reason":"证据","preferred_take":"保留哪一遍及原因"}]}

规则：
1. anchor 必须引用 source.anchors 中存在的短锚点，并且必须是 source_text 第一个字所在的锚点。source_text 必须从 readable_transcript 逐字复制连续原文，不能包含 <A001> 或 [0.8s] 标记，不能改写、概括或补字。
2. occurrence 表示 source_text 在该锚点内从左到右第几次开始出现，从 1 开始；即使只出现一次也填写 1。程序会用 anchor、source_text 和 occurrence 精确映射回不可变时间戳。
3. corrections 只发现明确同音错字、错别字或英文大小写；禁止润色、补写、改变数字、事实或语气。像“告诉AIAI→告诉AI”这种原文中真实存在的重复发音必须作为 deletion 精确删除重复的后一遍 AI，不能伪装成 correction 改写整段。
4. deletions 只发现口吃、放弃后重说、完全重复和语义重复。必须主动逐句检查相邻或短距离出现的相似表达，不能等待明显口吃词或完全相同文字才报告。
5. 对每组相似表达 A→B，先判断两遍是否在完成同一个表达任务：是否使用相同主语、谓语和论述位置，是否都在回答同一个问题，B 是否重新从句首说起，停顿和前后衔接是否像重新组织。如果是，A 可能是失败尝试，必须输出候选供复核。
6. 后一遍 B 可以比 A 更完整、更准确或增加限定词。只要 B 已经包含 A 的全部有效命题和语用作用，A 没有独立贡献，删除 A 后上下文仍只表达说话者最终想表达的完整版本，就属于“后句取代前句”，不是正常递进。不要因为两遍并非逐字相同而漏报。
7. 真正的解释、递进、强调或对比必须新增不可由另一遍替代的论点、关系或表达功能；仅仅换一种说法、补全限定、修正用词，或把同一意思说得更完整，不算独立贡献。
8. 相同文字若分别承担前句宾语/表语和后句主语/话题，属于跨分句语义接力，不是重复。文字相似只是检查线索，不是删除结论。
9. 对疑似重说链，必须先把整条链中的第一次尝试、第二次尝试直到最终完成版本一起理解，再给出能够删除干净的完整连续范围。不得只截取链中的一个字、半个词或某一次尝试的一部分。
9.1 source_text 只能包含真正需要移除的“最小连续片段”。输出前必须在原文中模拟删除 source_text，逐字朗读删除点左右拼接结果；凡是 preferred_take 声明要保留的文字，绝不能进入 source_text。若你的 reason 写“只删 X、保留 Y”，source_text 必须精确等于 X，不能把 X 后面的 Y 一起框入。宁可拆成多个精确候选，也不能给一个过大的范围。
9.2 reason 必须说明：各遍承担什么表达任务、最终版本是否覆盖前文、前文有无独立信息、停顿如何支持或反对重说；preferred_take 必须写明保留哪一遍。无法确定时降低 confidence，但仍输出候选。
10. 不要输出 filler 或 redundant，不要输出最终全文、字幕断点、token ID 或布局。
11. 停顿标记只用于判断“继续表达还是重新起句”，不是段界。停顿较短不能排除重说，停顿较长也不能单独证明重复。
12. 输出前从头到尾再扫描一次：凡出现“相似句式→停顿/重新起句→更完整版本”，都必须确认它已进入 deletions 候选，或确有独立语义贡献而应保留。
13. 特别检查“谓词残片 A → 主语/话题 → 同一谓词 A 重新开始”的倒装改口。前一个 A 没有主语或对象、后一个 A 在完整主语后重新承担同一谓词功能时，前一个 A 是失败起音，必须作为精确 false_start 候选；不能把它留在前一句宾语后面形成错误语法。
14. 区分“未完成的疑问/引导框架后重新起句”和“完整设问后作答”。前者若以同一个“是不是、有没有、能不能、我们有”等框架重新开始，应把第一遍未完成范围作为候选；后者的问句与回答承担不同话语功能，绝不能因文字相似而作为重复候选。
15. 四字 AABB 状态词（两个连续叠字对）是完整词汇，不是前两个字口吃；不得把其中 AA 或 BB 单独列为删除。若同一状态词后接“的/地/得 + 主语 + 结果或程度”，优先检查同音助词纠错，不要为了消除表面重复而删掉状态词。
"""

REVIEW_PROMPT = """你是独立的中文口播成片语义审计员。你没有看到候选生成过程。你的目标不是机械地多删或少删，而是在逻辑、事实、语气和表达意图完整的前提下，删除失败尝试和没有独立贡献的重复，使成片文案紧凑、自然、干净。只根据原始证据逐项判断，只返回严格 JSON：
{"version":"semantic-edit-reviews-v2","reviews":[{"candidate_id":"...","verdict":"approve|reject|uncertain","confidence":0.0,"reason":"结论证据","preferred_take":"应保留的完整表达","proof":{"failure_expression":true,"same_syntactic_role":true,"proposition_preserved":true,"discourse_function_preserved":true,"information_loss":false,"edited_text_fluent":true,"span_exact":true}}]}

规则：
1. 每个 candidate_id 必须恰好出现一次，不得提出候选范围外的新操作。
2. 文字相同既不是删除的充分条件，也不是必要条件。必须分别朗读 original_text 与 text_after_operation，比较事实命题、否定、条件、因果、转折、递进、强调焦点、指代和语法角色，并判断候选片段是否已被保留版本完整覆盖。
3. 对相似表达 A→B，重点判断它们是“两个都有贡献的连续论述”，还是“同一表达任务的两次尝试”。若 B 从相同句法位置重新起句，完整包含 A 的有效命题并给出更准确、更完整的最终版本，而 A 不承担独立的强调、铺垫、对比或逻辑关系，则 A 是被 B 取代的失败表达，应 approve。
4. B 比 A 多出限定词、修正词或更具体的信息，不自动构成信息损失。信息损失应比较删除后的完整文稿与说话者最终有效表达：如果 A 的全部有效内容仍存在于 B 中，删除 A 不丢失信息；反之，A 含有 B 没有保留的事实、立场、条件、因果、否定、对比或独立强调，必须 reject。
5. deletion 只有在 proof 七项全部满足时才能 approve：它确属失败表达；两遍承担同一语法和论述角色；A 的有效命题与语用作用已由保留版本承接；没有任何信息损失；删除后自然；范围精确。
6. 如果相同文字分别属于两个分句，例如前一句的宾语/表语与后一句的主语/话题，same_syntactic_role 必须为 false 并 reject。这是一般语法原则，不是关键词例外。
6.1 还要检查候选范围是否只是从一个正常语法结构中机械截出的重复字符。若候选跨越短语或分句边界，或其首尾功能词实际分别服务于左右两侧结构，即使字符序列重复，也必须令 span_exact=false 并 reject；必须朗读 text_after_operation，不能仅比较候选与 comparison_span。
7. 不要给“强调、解释、递进、对比”贴标签后就停止分析。必须指出其新增的独立语义功能；如果所谓递进只是重新说一遍并把最终表达说完整，它仍是重说。数字、否定、品牌、产品、人物、客户案例和行动指令只有在删除后不能由保留版本完整恢复时才构成信息损失。
8. 停顿只用于结合句法和语义判断。明显停顿、重新从句首起说、相同句法骨架和后句覆盖前句共同支持重说；任何单一信号都不能独立决定结论。
9. reason 必须明确写出：候选与保留版本是否承担同一表达任务、保留版本是否覆盖候选全部有效信息、候选有无独立贡献、删除后逻辑是否自然。不得只写“相似”“重复”或“有信息变化”。
10. correction 不适用删除证明；proof 填写保守值，纠错仍只在原词明显错误且 replacement 不改变发音事实时 approve，证据不足必须 uncertain。
11. confidence 表示对审计结论的把握，不是对候选生成器的认同；候选来源和候选置信度不得影响你的独立结论。
12. 同一 items 批次中的候选来自同一条或相邻改口链。每项都附带 related_operations 和 text_after_all_operations。必须同时朗读单项删除结果和联合删除结果；如果一个候选单独删除会残留重复，但与同组另一个精确候选联合删除后得到唯一完整版本，应按联合结果判断，不能因为单项模拟仍脏而机械 reject。
"""

PRO_REVIEW_PROMPT = REVIEW_PROMPT

COMPILED_AUDIT_VERSION = "semantic-compiled-audit-v1"
COMPILED_AUDIT_PROMPT = """你是中文口播成片的最终文稿审计员。程序已经执行了一组通过单项复核的删除；你只检查这些删除组合在一起后的实际结果，不能提出新删除范围。

只返回严格 JSON：
{"version":"semantic-compiled-audit-v1","audits":[{"group_id":"G001","verdict":"approve|rollback","confidence":0.0,"reason":"组合执行后的结论","proof":{"meaning_preserved":true,"edited_text_fluent":true,"one_final_take":true,"no_failed_attempt":true}}]}

规则：
1. 每个 group_id 恰好返回一次。逐字朗读 original_text 和 edited_text，再判断，不得仅根据 operation 的类型或置信度判断。
2. approve 表示 edited_text 同时满足：事实、数字、否定、条件、因果和语气没有损失；左右拼接语法自然；同一表达只剩一个完整最终版本；没有残留半句、失败起音或互相冲突的两个版本。
3. 相邻文字相同不等于口吃。若前一处完成左侧谓语/补语，后一处又作为右侧主语、话题或强调焦点，它们承担不同句法或语篇作用，删除后会改变修辞与重音，必须 rollback。
4. 特别检查删除接缝：动词不能因删除丢失必要宾语或补语，介词、否定、条件、数量框架不能只剩残架；edited_text 必须按正常中文语法可以直接朗读。
5. 任一条件不满足或无法确定必须 rollback。宁可回滚并保留原话，也不能批准错误删除或残缺文稿。
6. proof 四项必须与 verdict 一致。approve 时四项必须全为 true；rollback 时至少一项为 false。
7. 你不能返回 token、范围、改写后的全文或新操作，只能决定整组 approve 或 rollback。
"""

SPAN_REPAIR_PROMPT = """你是中文口播删除范围校准器。候选语义方向可能正确，但范围可能过大、过小或边界不精确。你只校准同一次口播失败的精确连续范围，不能提出新的语义删除，不能改字。

只返回严格 JSON：
{"version":"semantic-span-repairs-v1","repairs":[{"candidate_id":"d0001","action":"keep|replace|unresolved","anchor":"W001-A001","source_text":"逐字复制的精确删除片段","occurrence":1,"type":"stutter|false_start|exact_repeat|semantic_repeat","confidence":0.0,"reason":"为什么这个范围删除后自然","preferred_take":"完整保留版本"}]}

规则：
1. 每个输入 candidate_id 恰好返回一次。无法确定精确范围时 action=unresolved，其余文字字段可为空。
2. 原范围已经精确时 action=keep；无法确定时 action=unresolved。action=replace 时，source_text 必须逐字来自 context_before + original_text + context_after，且与原候选重叠。
2.1 对 stutter、exact_repeat、semantic_repeat，replace 仍只能缩成原候选的严格真子范围。
2.2 只有 false_start 且候选置信度至少0.85时，才允许向左或向右扩展最多16个 token，以覆盖同一次被放弃的完整起句。扩展的目的只能是避免删除后残留重复主语、引述词、谓词或半句；绝不能越过重新起句点进入 preferred_take 的最终正确版本。
3. 在 context_before + source_text + context_after 中模拟删除，只批准删除后左右语法自然、最终正确版本完整保留的范围。
4. “只删 X，保留 Y”就只能框 X。禁止把后面已经说对的 Y、数字、否定、产品信息或句子主干一起删除。
5. 这一步只校准 span，不重新争论是否应该激进删除；校准结果之后仍会接受一次全新的独立复核，不会直接执行。不确定就 unresolved。
"""

BOUNDED_SPAN_CHOICE_VERSION = "semantic-bounded-span-choice-v1"
BOUNDED_SPAN_CHOICE_PROMPT = """你是中文口播删除范围校准器。候选方向已被初审为可能的改口，但原范围不够确定。程序已在原候选内部枚举有限的收缩方案；你只能选择编号或 KEEP，绝不能自造范围。

只返回严格 JSON：
{"version":"semantic-bounded-span-choice-v1","choices":[{"candidate_id":"d0001","choice_id":"S000100-000103|KEEP","confidence":0.0,"reason":"比较原文和删后文的语法、信息与重复词角色"}]}

规则：
1. 每个 candidate_id 恰好返回一次。默认 KEEP；只有某个删后文本明显形成唯一、完整、自然的最终表达时才选该方案。
2. 必须逐字比较 original_text 与每个 option.edited_text。删除接缝不能残留半句、悬空动词/介词/连词，也不能吞掉主语、定语、宾语、补语或并列项。
3. 相同词出现两次不代表前一次可删。若它们分别修饰不同谓词、属于“自我努力与自我摸索”之类并列结构，或承担不同句法角色，必须保留各自需要的词。
4. 这是范围校准，不是重新判断文案是否啰嗦。不能扩展原范围、不能改字、不能提出输入列表外的新操作。
5. confidence 只有在所选方案明显优于 KEEP 且没有任何信息损失时才能达到0.99；否则必须 KEEP。
"""

CANDIDATE_AUDIT_PROMPT = CANDIDATE_PROMPT + """

这是独立的第二遍漏检扫描。不要参考第一遍结果，从文稿结尾向开头逐句检查：
- 说到一半停住，随后从相同句法位置重说；
- 数字、名词或谓词说错后立即给出正确完整版本；
- A 与 B 表达同一任务，B 覆盖 A，而 A 没有独立信息；
- 连续重复的音节、短语或整句。
必须优先保证范围方向正确：A 是失败尝试、B 是最终版本时，只能框 A，绝不能框 B。输出前确认 deletion.source_text 不属于 preferred_take 声明要保留的版本，并模拟删除后的全文是否干净。
"""

NEGATIONS = ("不", "没", "无", "未", "别", "不能", "不是", "没有")
AUTO_DELETE_TYPES = {"stutter", "false_start", "exact_repeat", "semantic_repeat"}
LOCAL_REPEAT_UNSAFE_ENDINGS = ("越", "的", "地", "得", "把", "被", "在", "和", "与", "但", "而", "或")


class SemanticStageError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        attempt_count: int,
        usage: dict[str, int],
        raw_response: str = "",
        fatal: bool = False,
    ) -> None:
        super().__init__(message)
        self.attempt_count = attempt_count
        self.usage = usage
        self.raw_response = raw_response
        self.fatal = fatal


def analyze_semantic_edits(
    tokens: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    fast_model: str,
    reasoning_model: str,
    timeout: float = 120.0,
    business_terms: list[str] | None = None,
    audio_evidence_provider: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    include_debug: bool = False,
    prompt_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    business_terms = _clean_terms(business_terms or [])
    windows = build_semantic_windows(tokens, business_terms)
    source = _public_semantic_source(windows, business_terms)
    source_fingerprint = hashlib.sha256(
        json.dumps(source, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    usage = _empty_usage()
    calls: list[dict[str, Any]] = []
    failed_call_attempts = 0
    window_failures: list[dict[str, Any]] = []
    prompt_overrides = prompt_overrides or {}
    try:
        decision_model = reasoning_model or fast_model
        candidate_model = fast_model or decision_model
        local_candidates = detect_local_candidates(tokens, business_terms)
        local_corrections = detect_local_correction_candidates(tokens, business_terms)
        ai_deletions: list[dict[str, Any]] = []
        ai_corrections: list[dict[str, Any]] = []

        def analyze_window(
            window: dict[str, Any], *, system_prompt: str, pass_name: str
        ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
            candidate_payload, call = _call_json_with_retry(
                base_url,
                api_key=api_key,
                model=candidate_model,
                system_prompt=system_prompt,
                user_payload={
                    "version": "semantic-edit-readable-window-v1",
                    "candidate_pass": pass_name,
                    "source": window["public"],
                },
                timeout=timeout,
                # Pro sees the complete transcript, but candidate discovery is
                # intentionally non-thinking. Independent lossless review is
                # the only expensive reasoning stage.
                reasoning_effort="disabled",
                validator=lambda value: normalize_candidate_response(
                    value,
                    tokens,
                    business_terms,
                    anchors=window["anchor_map"],
                    allowed_range=(window["start_i"], window["end_i"]),
                    window_id=window["window_id"],
                    skip_invalid_operations=False,
                ),
            )
            operations = normalize_candidate_response(
                candidate_payload,
                tokens,
                business_terms,
                anchors=window["anchor_map"],
                allowed_range=(window["start_i"], window["end_i"]),
                window_id=window["window_id"],
                skip_invalid_operations=False,
            )
            for values in operations.values():
                for operation in values:
                    operation["candidate_pass"] = pass_name
            return operations, call

        candidate_prompts = [
            ("forward", str(prompt_overrides.get("candidate") or CANDIDATE_PROMPT)),
            ("reverse_audit", str(prompt_overrides.get("candidate_audit") or CANDIDATE_AUDIT_PROMPT)),
        ]
        with ThreadPoolExecutor(
            max_workers=max(1, min(4, len(windows) * len(candidate_prompts)))
        ) as executor:
            candidate_futures = [
                (
                    window,
                    pass_name,
                    executor.submit(
                        analyze_window,
                        window,
                        system_prompt=system_prompt,
                        pass_name=pass_name,
                    ),
                )
                for window in windows
                for pass_name, system_prompt in candidate_prompts
            ]
        for window, pass_name, future in candidate_futures:
            try:
                operations, call = future.result()
                calls.append(call)
                usage = _add_usage(usage, call.get("usage") or {})
                ai_deletions.extend(operations["deletions"])
                for correction in operations["corrections"]:
                    converted = correction_to_repeat_deletion(correction, tokens)
                    if converted is not None:
                        ai_deletions.append(converted)
                    else:
                        ai_corrections.append(correction)
            except SemanticStageError as exc:
                if exc.fatal:
                    raise
                usage = _add_usage(usage, exc.usage)
                failed_call_attempts += exc.attempt_count
                recovered_operations: dict[str, list[dict[str, Any]]] = {
                    "deletions": [], "corrections": []
                }
                try:
                    recovered_operations = normalize_candidate_response(
                        _parse_json(str(exc.raw_response or "")),
                        tokens,
                        business_terms,
                        anchors=window["anchor_map"],
                        allowed_range=(window["start_i"], window["end_i"]),
                        window_id=window["window_id"],
                        skip_invalid_operations=True,
                    )
                except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                    recovered_operations = {"deletions": [], "corrections": []}
                for deletion in recovered_operations["deletions"]:
                    deletion["candidate_pass"] = pass_name
                    ai_deletions.append(deletion)
                for correction in recovered_operations["corrections"]:
                    correction["candidate_pass"] = pass_name
                    converted = correction_to_repeat_deletion(correction, tokens)
                    if converted is not None:
                        converted["candidate_pass"] = pass_name
                        ai_deletions.append(converted)
                    else:
                        ai_corrections.append(correction)
                window_failures.append({
                    "stage": "candidate",
                    "window_id": window["window_id"],
                    "candidate_pass": pass_name,
                    "reason": str(exc)[:1000],
                    "recovered_deletions": len(recovered_operations["deletions"]),
                    "recovered_corrections": len(recovered_operations["corrections"]),
                })

        candidates = merge_candidates(local_candidates, ai_deletions)
        corrections = merge_corrections([*local_corrections, *ai_corrections])
        review_items = [*candidates, *corrections]
        reviews: dict[str, dict[str, Any]] = {}

        def review_candidates(
            review_batch: list[dict[str, Any]],
            *,
            review_model: str | None = None,
            reasoning_effort: str = "disabled",
            system_prompt: str | None = None,
        ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
            review_payload, call = _call_json_with_retry(
                base_url,
                api_key=api_key,
                model=review_model or fast_model,
                system_prompt=str(system_prompt or prompt_overrides.get("review") or REVIEW_PROMPT),
                user_payload={
                    "version": "semantic-edit-review-input-v1",
                    "items": build_review_items(review_batch, tokens),
                },
                timeout=timeout,
                reasoning_effort=reasoning_effort,
                validator=lambda value: normalize_reviews(value, review_batch),
            )
            return normalize_reviews(review_payload, review_batch), call

        review_batches = group_review_items(review_items, max_size=4, max_gap_tokens=32)
        with ThreadPoolExecutor(max_workers=max(1, min(3, len(review_batches)))) as executor:
            review_futures = [
                (batch, executor.submit(review_candidates, batch))
                for batch in review_batches
            ]
        for review_batch, future in review_futures:
            try:
                batch_reviews, call = future.result()
                calls.append(call)
                usage = _add_usage(usage, call.get("usage") or {})
                reviews.update(batch_reviews)
            except SemanticStageError as exc:
                if exc.fatal:
                    raise
                usage = _add_usage(usage, exc.usage)
                failed_call_attempts += exc.attempt_count
                failed_ids = [str(item["candidate_id"]) for item in review_batch]
                window_failures.append({
                    "stage": "review",
                    "candidate_ids": failed_ids,
                    "reason": str(exc)[:1000],
                })
                for item in review_batch:
                    reviews[str(item["candidate_id"])] = _uncertain_review(
                        str(item["candidate_id"]), "局部复核响应未通过结构校验，已保留原话"
                    )

        # Only a narrow local restart with an agreeing-but-subthreshold review
        # may enter bounded calibration.  The program enumerates strict
        # subranges; Pro cannot expand or invent a range, and all selected
        # rows are reviewed again below before the final transcript audit.
        repair_targets = bounded_span_calibration_targets(candidates, reviews)
        if repair_targets:
            for target in repair_targets:
                target["range_calibration_required"] = True
            repaired_candidates: list[dict[str, Any]] = []
            try:
                choice_items = build_bounded_span_choice_items(repair_targets, tokens)
                repair_payload, repair_call = _call_json_with_retry(
                    base_url,
                    api_key=api_key,
                    model=decision_model,
                    system_prompt=BOUNDED_SPAN_CHOICE_PROMPT,
                    user_payload={
                        "version": BOUNDED_SPAN_CHOICE_VERSION,
                        "items": choice_items,
                    },
                    timeout=timeout,
                    reasoning_effort="medium",
                    validator=lambda value: normalize_bounded_span_choices(
                        value, repair_targets, tokens, business_terms
                    ),
                )
                repaired_candidates = normalize_bounded_span_choices(
                    repair_payload, repair_targets, tokens, business_terms
                )
                calls.append(repair_call)
                usage = _add_usage(usage, repair_call.get("usage") or {})
            except SemanticStageError as exc:
                if exc.fatal:
                    raise
                usage = _add_usage(usage, exc.usage)
                failed_call_attempts += exc.attempt_count
                window_failures.append({
                    "stage": "bounded_span_calibration",
                    "candidate_ids": [str(item["candidate_id"]) for item in repair_targets],
                    "reason": str(exc)[:1000],
                })

            candidates.extend(repaired_candidates)
            repaired_review_batches = group_review_items(
                repaired_candidates, max_size=4, max_gap_tokens=32
            )
            with ThreadPoolExecutor(
                max_workers=max(1, min(3, len(repaired_review_batches)))
            ) as executor:
                repaired_review_futures = [
                    (batch, executor.submit(review_candidates, batch))
                    for batch in repaired_review_batches
                ]
            for repaired_batch, future in repaired_review_futures:
                try:
                    repaired_reviews, repaired_call = future.result()
                    reviews.update(repaired_reviews)
                    calls.append(repaired_call)
                    usage = _add_usage(usage, repaired_call.get("usage") or {})
                except SemanticStageError as exc:
                    if exc.fatal:
                        raise
                    usage = _add_usage(usage, exc.usage)
                    failed_call_attempts += exc.attempt_count
                    failed_ids = [str(item["candidate_id"]) for item in repaired_batch]
                    window_failures.append({
                        "stage": "repaired_review",
                        "candidate_ids": failed_ids,
                        "reason": str(exc)[:1000],
                    })
                    for item in repaired_batch:
                        reviews[str(item["candidate_id"])] = _uncertain_review(
                            str(item["candidate_id"]), "校准后复核响应未通过结构校验，已保留原话"
                        )
        if audio_evidence_provider:
            for correction in corrections:
                if correction_requires_audio(correction):
                    correction["audio_evidence"] = audio_evidence_provider(correction)

        pro_reviews: dict[str, dict[str, Any]] = {}
        final_review_items = [*candidates, *corrections]
        pro_targets = [
            item
            for item in final_review_items
            if needs_pro_review(item, reviews.get(str(item.get("candidate_id") or "")))
        ]
        pro_batches = group_review_items(pro_targets, max_size=4, max_gap_tokens=32)
        with ThreadPoolExecutor(max_workers=max(1, min(3, len(pro_batches)))) as executor:
            pro_futures = [
                (
                    batch,
                    executor.submit(
                        review_candidates,
                        batch,
                        review_model=decision_model,
                        reasoning_effort="medium",
                        system_prompt=str(prompt_overrides.get("pro_review") or PRO_REVIEW_PROMPT),
                    ),
                )
                for batch in pro_batches
            ]
        for pro_batch, future in pro_futures:
            try:
                batch_reviews, pro_call = future.result()
                pro_reviews.update(batch_reviews)
                calls.append(pro_call)
                usage = _add_usage(usage, pro_call.get("usage") or {})
            except SemanticStageError as exc:
                if exc.fatal:
                    raise
                usage = _add_usage(usage, exc.usage)
                failed_call_attempts += exc.attempt_count
                failed_ids = [str(item["candidate_id"]) for item in pro_batch]
                window_failures.append({
                    "stage": "pro_review",
                    "candidate_ids": failed_ids,
                    "reason": str(exc)[:1000],
                })
                for item in pro_batch:
                    pro_reviews[str(item["candidate_id"])] = _uncertain_review(
                        str(item["candidate_id"]), "Pro 疑难复核未通过结构校验，已保留原话"
                    )

        compiled = compile_semantic_decisions(
            tokens,
            candidates=candidates,
            corrections=corrections,
            reviews=reviews,
            pro_reviews=pro_reviews,
            business_terms=business_terms,
        )
        compiled_audit_groups = build_compiled_audit_groups(
            tokens, list(compiled.get("verified_deletions") or [])
        )
        if compiled_audit_groups:
            try:
                compiled_audit_payload, compiled_audit_call = _call_json_with_retry(
                    base_url,
                    api_key=api_key,
                    model=decision_model,
                    system_prompt=COMPILED_AUDIT_PROMPT,
                    user_payload={
                        "version": COMPILED_AUDIT_VERSION,
                        "groups": compiled_audit_groups,
                    },
                    timeout=timeout,
                    reasoning_effort="medium",
                    validator=lambda value: normalize_compiled_audits(
                        value, compiled_audit_groups
                    ),
                )
                compiled_audits = normalize_compiled_audits(
                    compiled_audit_payload, compiled_audit_groups
                )
                calls.append(compiled_audit_call)
                usage = _add_usage(usage, compiled_audit_call.get("usage") or {})
            except SemanticStageError as exc:
                if exc.fatal:
                    raise
                usage = _add_usage(usage, exc.usage)
                failed_call_attempts += exc.attempt_count
                compiled_audits = {
                    str(group["group_id"]): {
                        "group_id": str(group["group_id"]),
                        "verdict": "rollback",
                        "confidence": 1.0,
                        "reason": "组合文稿审计响应无效，已安全回滚该组删除并保留原话",
                        "proof": {
                            "meaning_preserved": False,
                            "edited_text_fluent": False,
                            "one_final_take": False,
                            "no_failed_attempt": False,
                        },
                    }
                    for group in compiled_audit_groups
                }
                window_failures.append({
                    "stage": "compiled_transcript_audit",
                    "group_ids": [str(group["group_id"]) for group in compiled_audit_groups],
                    "reason": str(exc)[:1000],
                })
            compiled = rollback_failed_compiled_audits(
                tokens, compiled, compiled_audit_groups, compiled_audits
            )
        else:
            compiled["compiled_transcript_audits"] = []
        if window_failures and compiled.get("semantic_quality_status") == "passed":
            compiled["semantic_quality_status"] = "safe_output"
        result = {
            "version": SEMANTIC_EDIT_VERSION,
            "status": "ok",
            "prompt_version": SEMANTIC_PROMPT_VERSION,
            "source": {
                "fingerprint": source_fingerprint,
                "token_count": len(tokens),
                "business_terms": business_terms,
                "format": source["format"],
                "window_count": len(windows),
            },
            **compiled,
            "window_failures": window_failures,
            "usage": usage,
            "api_calls": sum(int(row.get("attempt_count") or 1) for row in calls) + failed_call_attempts,
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "models": {
                "candidate": candidate_model,
                "review": fast_model,
                "pro_review": decision_model,
                "compiled_transcript_audit": decision_model,
                "fast_configured": fast_model,
                "reasoning": reasoning_model,
            },
        }
        if include_debug:
            result["decision_traces"] = calls
            result["debug_source"] = source
        return result
    except Exception as exc:
        failed_usage = getattr(exc, "usage", {})
        usage = _add_usage(usage, failed_usage if isinstance(failed_usage, dict) else {})
        failed_attempts = int(getattr(exc, "attempt_count", 0) or 0)
        failed = {
            "version": SEMANTIC_EDIT_VERSION,
            "status": "failed",
            "prompt_version": SEMANTIC_PROMPT_VERSION,
            "reason": f"{exc.__class__.__name__}: {str(exc)[:1000]}",
            "candidates": [],
            "reviews": [],
            "corrections": [],
            "verified_deletions": [],
            "rejected_operations": [],
            "uncertain_operations": [],
            "validation": {"valid": False, "errors": [str(exc)[:1000]]},
            "usage": usage,
            "api_calls": sum(int(row.get("attempt_count") or 1) for row in calls) + failed_attempts,
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }
        if isinstance(exc, SemanticStageError) and exc.fatal:
            failed["failure_kind"] = "external_dependency"
        if include_debug and str(getattr(exc, "raw_response", "")):
            failed["failed_stage_raw_response"] = str(getattr(exc, "raw_response"))
        return failed


def build_semantic_source(tokens: list[dict[str, Any]], business_terms: list[str]) -> dict[str, Any]:
    return _public_semantic_source(build_semantic_windows(tokens, business_terms), business_terms)


def build_semantic_windows(
    tokens: list[dict[str, Any]],
    business_terms: list[str],
    *,
    window_seconds: float | None = None,
    overlap_seconds: float | None = None,
) -> list[dict[str, Any]]:
    _validate_source_tokens(tokens)
    window_seconds = float(window_seconds or SEMANTIC_WINDOW_SECONDS)
    overlap_seconds = float(
        SEMANTIC_WINDOW_OVERLAP_SECONDS if overlap_seconds is None else overlap_seconds
    )
    first_start = float(tokens[0].get("start", 0) or 0)
    last_end = float(tokens[-1].get("end", first_start) or first_start)
    step = max(1.0, window_seconds - overlap_seconds)
    starts = [first_start]
    while starts[-1] + window_seconds < last_end:
        starts.append(starts[-1] + step)
    windows: list[dict[str, Any]] = []
    for window_index, window_start in enumerate(starts, start=1):
        window_end = window_start + window_seconds
        indices = [
            index for index, token in enumerate(tokens)
            if float(token.get("end", token.get("start", 0)) or 0) >= window_start
            and float(token.get("start", 0) or 0) <= window_end
        ]
        if not indices:
            continue
        start_i, end_i = indices[0], indices[-1]
        window_id = f"W{window_index:03d}"
        anchors: list[dict[str, Any]] = []
        cursor = start_i
        while cursor <= end_i:
            anchor_end = min(end_i, cursor + SEMANTIC_ANCHOR_TOKENS - 1)
            anchor_id = f"{window_id}-A{len(anchors) + 1:03d}"
            anchors.append({
                "id": anchor_id,
                "start_i": cursor,
                "end_i": anchor_end,
                "text": "".join(str(token.get("text") or "") for token in tokens[cursor : anchor_end + 1]),
            })
            cursor = anchor_end + 1
        anchor_map = {str(anchor["id"]): anchor for anchor in anchors}
        readable_parts: list[str] = []
        anchor_by_start = {int(anchor["start_i"]): str(anchor["id"]) for anchor in anchors}
        for index in range(start_i, end_i + 1):
            if index in anchor_by_start:
                readable_parts.append(f"<{anchor_by_start[index]}>")
            readable_parts.append(str(tokens[index].get("text") or ""))
            token_end = float(tokens[index].get("end", tokens[index].get("start", 0)) or 0)
            next_start = (
                float(tokens[index + 1].get("start", token_end) or token_end)
                if index < end_i else token_end
            )
            pause_ms = max(0, round((next_start - token_end) * 1000))
            if pause_ms >= SEMANTIC_PAUSE_MARKER_MS:
                readable_parts.append(f"[{pause_ms / 1000:.1f}s]")
        public = {
            "window_id": window_id,
            "start_seconds": round(float(tokens[start_i].get("start", 0) or 0), 3),
            "end_seconds": round(float(tokens[end_i].get("end", 0) or 0), 3),
            "readable_transcript": "".join(readable_parts),
            "anchors": [str(anchor["id"]) for anchor in anchors],
            "business_terms": business_terms,
        }
        windows.append({
            "window_id": window_id,
            "start_i": start_i,
            "end_i": end_i,
            "anchor_map": anchor_map,
            "public": public,
        })
    return windows


def _public_semantic_source(windows: list[dict[str, Any]], business_terms: list[str]) -> dict[str, Any]:
    return {
        "format": "anchored-readable-windows-v1",
        "window_seconds": SEMANTIC_WINDOW_SECONDS,
        "overlap_seconds": SEMANTIC_WINDOW_OVERLAP_SECONDS,
        "windows": [window["public"] for window in windows],
        "business_terms": business_terms,
    }


def _token_utterance_group(token: dict[str, Any]) -> str:
    value = str(token.get("id") or "")
    match = re.match(r"^(u\d+|s\d+)", value)
    return match.group(1) if match else re.split(r"-(?:w|edit)-?", value, maxsplit=1)[0]


def detect_local_candidates(tokens: list[dict[str, Any]], business_terms: list[str] | None = None) -> list[dict[str, Any]]:
    business_terms = business_terms or []
    pieces = [str(token.get("text") or "") for token in tokens]
    candidates: list[dict[str, Any]] = []
    occupied_until = -1
    for start in range(len(tokens)):
        if start <= occupied_until:
            continue
        max_size = min(8, (len(tokens) - start) // 2)
        matched = 0
        for size in range(max_size, 0, -1):
            left = pieces[start : start + size]
            right = pieces[start + size : start + size * 2]
            text = "".join(left)
            if left == right and text.strip() and not _punctuation_only(text):
                matched = size
                break
        if not matched:
            continue
        end = start + matched - 1
        repeated_end = start + matched * 2 - 1
        source_text = "".join(pieces[start : end + 1])
        following_text = "".join(pieces[repeated_end + 1 : repeated_end + 6]).strip()
        # Single-character reduplication is commonly lexical (妈妈、画画、
        # 深深), not a speech failure. A repeated slice ending in a function
        # marker can also be an overlap artifact from a productive grammar
        # frame, such as splitting two adjacent clauses at the wrong offset.
        # The full-context AI candidate pass remains responsible for genuine
        # stutters in these ambiguous shapes.
        single_auxiliary_restart = (
            matched == 1
            and source_text in {"是", "有", "在", "要", "想", "会", "能", "来", "去"}
            and following_text.startswith((
                "负责", "开始", "进行", "完成", "处理", "解决", "帮助", "提供", "告诉",
                "学习", "工作", "经营", "管理", "制作", "发布", "联系", "选择", "找到",
                "看到", "做到", "实现", "成为", "进入", "准备", "尝试", "判断", "理解",
            ))
        )
        if (
            (matched == 1 and not single_auxiliary_restart)
            or source_text.endswith(LOCAL_REPEAT_UNSAFE_ENDINGS)
        ):
            continue
        if (
            len(source_text) <= 4
            and following_text.startswith(("是", "能", "会", "可以", "应该", "需要", "正在", "已经"))
        ):
            # Short repeated nouns commonly bridge two clauses: the first is
            # an object/predicate and the second is the new subject/topic
            # ("不是重点 / 重点是客户", "告诉系统 / 系统能...").
            # Do not even propose a local deletion in this shape.
            continue
        candidate = _span_operation(
            tokens,
            start,
            end,
            operation="deletion",
            source="local_repeat_detector",
            type="exact_repeat",
            confidence=0.5,
            reason="仅检测到表面文字相邻重复；这不是口吃结论，必须审计语法角色和信息守恒",
        )
        candidate["preferred_take"] = "尚未决定保留版本；由独立无损审计判断两遍是否承担同一作用"
        candidate["comparison_span"] = {
            "start_token_id": str(tokens[start + matched].get("id") or ""),
            "end_token_id": str(tokens[repeated_end].get("id") or ""),
            "source_text": source_text,
            "start_i": start + matched,
            "end_i": repeated_end,
        }
        candidate["risk_flags"] = risk_flags(source_text, "", business_terms, tokens[start : end + 1])
        candidates.append(candidate)
        occupied_until = repeated_end

    # Detect a chain of restarts that share the same sentence opening.  The
    # adjacent-repeat detector above can only remove one literal copy.  In a
    # sequence such as
    #
    #   如果当初没有放弃我那日薪2000的 / 如果当初没有放弃 /
    #   如果当初没有放弃2000每天的我自己开的美甲店
    #
    # deleting only the middle shared prefix leaves two incompatible takes in
    # the compiled transcript.  This detector proposes the *entire material
    # before the final restart* as one alternative.  It never executes the
    # edit: Flash review and, because numbers/keywords are risky, Pro review
    # must still prove that the final take preserves the meaning.
    chain_candidates: dict[tuple[int, int], dict[str, Any]] = {}
    token_count = len(tokens)
    for phrase_size in range(8, 2, -1):
        for first_start in range(0, token_count - phrase_size + 1):
            phrase_parts = pieces[first_start : first_start + phrase_size]
            phrase_text = "".join(phrase_parts).strip()
            if (
                len(phrase_text) < 4
                or _punctuation_only(phrase_text)
                or phrase_text.endswith(LOCAL_REPEAT_UNSAFE_ENDINGS)
            ):
                continue
            occurrences = [first_start]
            search_start = first_start + phrase_size
            search_limit = min(token_count - phrase_size, first_start + 64)
            while search_start <= search_limit:
                found = next(
                    (
                        index
                        for index in range(search_start, search_limit + 1)
                        if pieces[index : index + phrase_size] == phrase_parts
                    ),
                    None,
                )
                if found is None:
                    break
                if found - occurrences[-1] > 32:
                    break
                occurrences.append(found)
                search_start = found + phrase_size
            # This detector exists specifically for a multi-attempt chain.
            # Two occurrences are common in intentional rhetoric and are
            # already covered by the ordinary restart/model candidates. A
            # 3+ chain is the objective signal that isolated pair reviews can
            # leave an incompatible take behind.
            if len(occurrences) < 3:
                continue
            final_start = occurrences[-1]
            deletion_end = final_start - 1
            if deletion_end < first_start or deletion_end - first_start + 1 > 64:
                continue
            key = (first_start, deletion_end)
            candidate = _span_operation(
                tokens,
                first_start,
                deletion_end,
                operation="deletion",
                source="local_restart_chain_detector",
                type="false_start",
                confidence=0.9 if len(occurrences) >= 3 else 0.86,
                reason=(
                    f"检测到同一句首“{phrase_text}”在短距离内重新开始{len(occurrences)}次；"
                    "仅把最终一次之前的完整尝试作为候选，必须由独立无损审计确认"
                ),
            )
            comparison_end = min(token_count - 1, final_start + (deletion_end - first_start))
            comparison_text = "".join(pieces[final_start : comparison_end + 1]).strip()
            candidate["preferred_take"] = f"候选保留最后一次从“{phrase_text}”开始的完整表达"
            candidate["comparison_span"] = {
                "start_token_id": str(tokens[final_start].get("id") or ""),
                "end_token_id": str(tokens[comparison_end].get("id") or ""),
                "source_text": comparison_text,
                "start_i": final_start,
                "end_i": comparison_end,
            }
            candidate["restart_occurrences"] = occurrences
            candidate["risk_flags"] = risk_flags(
                str(candidate.get("source_text") or ""),
                "",
                business_terms,
                tokens[first_start : deletion_end + 1],
            )
            current = chain_candidates.get(key)
            if current is None or phrase_size > int(current.get("restart_phrase_tokens", 0)):
                candidate["restart_phrase_tokens"] = phrase_size
                chain_candidates[key] = candidate
    pruned_chain_candidates: list[dict[str, Any]] = []
    for candidate in sorted(
        chain_candidates.values(),
        key=lambda row: (
            -int(row.get("restart_phrase_tokens", 0)),
            int(row["start_i"]),
            -int(row["end_i"]),
        ),
    ):
        start, end = int(candidate["start_i"]), int(candidate["end_i"])
        span_size = end - start + 1
        comparison_start = int((candidate.get("comparison_span") or {}).get("start_i", -1000))
        redundant = False
        for existing in pruned_chain_candidates:
            existing_start, existing_end = int(existing["start_i"]), int(existing["end_i"])
            overlap = max(0, min(end, existing_end) - max(start, existing_start) + 1)
            existing_comparison_start = int(
                (existing.get("comparison_span") or {}).get("start_i", -2000)
            )
            if (
                overlap / max(1, min(span_size, existing_end - existing_start + 1)) >= 0.6
                and abs(comparison_start - existing_comparison_start) <= 8
            ):
                redundant = True
                break
        if not redundant:
            pruned_chain_candidates.append(candidate)
    expanded_chain_candidates: list[dict[str, Any]] = []
    for candidate in pruned_chain_candidates:
        start, end = int(candidate["start_i"]), int(candidate["end_i"])
        group = _token_utterance_group(tokens[start])
        group_start = start
        while group_start > 0 and _token_utterance_group(tokens[group_start - 1]) == group:
            group_start -= 1
        expansion_starts: list[tuple[str, int]] = []
        if group_start < start:
            expansion_starts.append(("current_utterance", group_start))
        if group_start == start and group_start > 0:
            previous_group = _token_utterance_group(tokens[group_start - 1])
            previous_start = group_start - 1
            while (
                previous_start > 0
                and _token_utterance_group(tokens[previous_start - 1]) == previous_group
            ):
                previous_start -= 1
            previous_end_time = float(
                tokens[group_start - 1].get("end", tokens[group_start - 1].get("start", 0)) or 0
            )
            current_start_time = float(
                tokens[group_start].get("start", previous_end_time) or previous_end_time
            )
            if current_start_time - previous_end_time <= 1.5:
                expansion_starts.append(("previous_utterance", previous_start))
        for expansion_type, expansion_start in expansion_starts:
            if expansion_start >= start or end - expansion_start + 1 > 96:
                continue
            expanded = _span_operation(
                tokens,
                expansion_start,
                end,
                operation="deletion",
                source="local_restart_chain_detector",
                type="false_start",
                confidence=0.85,
                reason=(
                    "检测到三次以上同句首重启；这是由程序枚举的完整失败尝试范围，"
                    f"额外包含{('当前' if expansion_type == 'current_utterance' else '紧邻上一')}"
                    "ASR话语，仅供独立复核选择，不能自动执行"
                ),
            )
            expanded["preferred_take"] = candidate.get("preferred_take", "")
            expanded["comparison_span"] = dict(candidate.get("comparison_span") or {})
            expanded["restart_occurrences"] = list(candidate.get("restart_occurrences") or [])
            expanded["restart_phrase_tokens"] = int(candidate.get("restart_phrase_tokens", 0))
            expanded["chain_expansion"] = expansion_type
            expanded["risk_flags"] = risk_flags(
                str(expanded.get("source_text") or ""),
                "",
                business_terms,
                tokens[expansion_start : end + 1],
            )
            expanded_chain_candidates.append(expanded)
    candidates.extend(pruned_chain_candidates)
    candidates.extend(expanded_chain_candidates)

    # Catch an intra-utterance inverted restart such as
    # "...挂载企微 刷到 客户 刷到感兴趣". The repeated predicate fragment is
    # exact, but a short subject/topic was inserted before the successful
    # second take, so the adjacent-repeat detector cannot see it. This is only
    # a candidate; independent lossless review still decides execution.
    restart_complement_endings = (
        "到", "完", "好", "住", "出", "开", "上", "下", "进", "回", "起", "成",
        "我", "你", "他", "她", "它",
    )
    existing_ranges = {
        (int(item["start_i"]), int(item["end_i"]))
        for item in candidates
        if item.get("source") != "local_restart_chain_detector"
    }
    for first_start in range(len(tokens)):
        found_for_start = False
        for size in range(min(5, len(tokens) - first_start), 1, -1):
            first_end = first_start + size - 1
            phrase = "".join(pieces[first_start : first_end + 1]).strip()
            if (
                not phrase
                or len(phrase) > 8
                or not phrase.endswith(restart_complement_endings)
                or _punctuation_only(phrase)
                or risk_flags(phrase, "", business_terms, tokens[first_start : first_end + 1])
            ):
                continue
            max_second_start = min(len(tokens) - size, first_end + 7)
            for second_start in range(first_end + 2, max_second_start + 1):
                if pieces[first_start : first_end + 1] != pieces[second_start : second_start + size]:
                    continue
                middle_text = "".join(pieces[first_end + 1 : second_start]).strip()
                if not middle_text or len(middle_text) > 6 or _punctuation_only(middle_text):
                    continue
                deletion_start = first_start
                # For a pronoun-object predicate restart such as
                # “人们问我 / 我朋友问我”, the failed take includes its short
                # subject in the same ASR utterance.  Returning only “问我”
                # leaves an orphaned “人们” and forces a stochastic model span
                # repair.  Expand only to a real ASR utterance boundary and at
                # most four tokens; synthetic/test IDs and longer clauses are
                # deliberately left untouched.
                token_id = str(tokens[first_start].get("id") or "")
                if phrase.endswith(("我", "你", "他", "她", "它")) and re.match(r"^[us]\d+", token_id):
                    group = _token_utterance_group(tokens[first_start])
                    group_start = first_start
                    while (
                        group_start > 0
                        and first_start - group_start < 4
                        and _token_utterance_group(tokens[group_start - 1]) == group
                    ):
                        group_start -= 1
                    subject_prefix = "".join(pieces[group_start:first_start]).strip()
                    if subject_prefix and len(subject_prefix) <= 4 and not _punctuation_only(subject_prefix):
                        deletion_start = group_start
                key = (deletion_start, first_end)
                if any(
                    not (first_end < existing_start or deletion_start > existing_end)
                    for existing_start, existing_end in existing_ranges
                ):
                    found_for_start = True
                    break
                candidate = _span_operation(
                    tokens,
                    deletion_start,
                    first_end,
                    operation="deletion",
                    source="local_restart_detector",
                    type="false_start",
                    confidence=0.87,
                    reason=(
                        "检测到谓词残片后插入短主语/话题，再从同一谓词重新起句；"
                        "仅生成倒装改口候选，必须由独立无损审计确认"
                    ),
                )
                candidate["preferred_take"] = f"候选保留主语/话题“{middle_text}”后的完整谓词：{phrase}"
                candidate["comparison_span"] = {
                    "start_token_id": str(tokens[second_start].get("id") or ""),
                    "end_token_id": str(tokens[second_start + size - 1].get("id") or ""),
                    "source_text": phrase,
                    "start_i": second_start,
                    "end_i": second_start + size - 1,
                }
                candidate["risk_flags"] = []
                candidates.append(candidate)
                existing_ranges.add(key)
                found_for_start = True
                break
            if found_for_start:
                break

    # Repeated discourse frames often delimit the full abandoned first take:
    # "是不是有一个企业 / 是不是也有一个企业微信的按钮". Propose the
    # whole first frame, not merely the repeated marker. A complete question
    # followed by an answer is protected later by the discourse-role gate.
    full_text = "".join(pieces)
    char_start_to_token: dict[int, int] = {}
    char_cursor = 0
    for token_index, piece in enumerate(pieces):
        char_start_to_token[char_cursor] = token_index
        char_cursor += len(piece)
    restart_frames = ("是不是", "有没有", "能不能", "要不要", "会不会", "我们有", "我想")
    for frame in restart_frames:
        positions: list[int] = []
        search_from = 0
        while True:
            found = full_text.find(frame, search_from)
            if found < 0:
                break
            if found in char_start_to_token:
                positions.append(found)
            search_from = found + len(frame)
        for first_char, second_char in zip(positions, positions[1:]):
            between_chars = second_char - (first_char + len(frame))
            if not (1 <= between_chars <= 16):
                continue
            first_start = char_start_to_token[first_char]
            second_start = char_start_to_token[second_char]
            first_end = second_start - 1
            if first_end <= first_start:
                continue
            if any(
                not (first_end < existing_start or first_start > existing_end)
                for existing_start, existing_end in existing_ranges
            ):
                continue
            source_text = "".join(pieces[first_start : first_end + 1]).strip()
            comparison_end = min(len(tokens) - 1, second_start + (first_end - first_start))
            comparison_text = "".join(pieces[second_start : comparison_end + 1]).strip()
            candidate = _span_operation(
                tokens,
                first_start,
                first_end,
                operation="deletion",
                source="local_restart_detector",
                type="false_start",
                confidence=0.86,
                reason=(
                    f"检测到同一话语框架“{frame}”在短距离内重新开始；"
                    "仅把第一遍完整范围交给独立审计，不能据此自动删除"
                ),
            )
            candidate["preferred_take"] = f"候选保留后一遍从同一框架开始的完整表达：{comparison_text}"
            candidate["comparison_span"] = {
                "start_token_id": str(tokens[second_start].get("id") or ""),
                "end_token_id": str(tokens[comparison_end].get("id") or ""),
                "source_text": comparison_text,
                "start_i": second_start,
                "end_i": comparison_end,
            }
            candidate["risk_flags"] = risk_flags(
                source_text, "", business_terms, tokens[first_start : first_end + 1]
            )
            candidates.append(candidate)
            existing_ranges.add((first_start, first_end))

    # Candidate discovery must not disappear when one model response is
    # malformed. Adjacent acoustic clauses with a long shared skeleton are a
    # strong, deterministic restart signal, but never an automatic deletion.
    # Providers sometimes put several attempts in one ASR utterance, so a
    # clear >=650ms pause also creates a clause boundary here.
    utterances: list[tuple[int, int, str]] = []
    group_start = 0
    for index in range(1, len(tokens) + 1):
        previous_group = _token_utterance_group(tokens[index - 1]) if index else ""
        current_group = _token_utterance_group(tokens[index]) if index < len(tokens) else ""
        if index < len(tokens) and current_group == previous_group:
            previous_end = float(tokens[index - 1].get("end", tokens[index - 1].get("start", 0)) or 0)
            current_start = float(tokens[index].get("start", previous_end) or previous_end)
            if current_start - previous_end < 0.65:
                continue
        text = "".join(pieces[group_start:index]).strip()
        if text:
            utterances.append((group_start, index - 1, text))
        group_start = index
    for pair_index in range(len(utterances) - 1):
        left_start, left_end, left_text = utterances[pair_index]
        _right_start, _right_end, right_text = utterances[pair_index + 1]
        if min(len(left_text), len(right_text)) < 6:
            continue

        def best_right_prefix(candidate_text: str) -> tuple[float, int, int, str] | None:
            best_prefix: tuple[float, int, int, str] | None = None
            prefix_text = ""
            min_prefix_chars = max(6, len(candidate_text) - 8)
            max_prefix_chars = len(candidate_text) + 12
            for prefix_end in range(_right_start, _right_end + 1):
                prefix_text += pieces[prefix_end]
                if len(prefix_text) < min_prefix_chars:
                    continue
                if len(prefix_text) > max_prefix_chars:
                    break
                matcher = difflib.SequenceMatcher(None, candidate_text, prefix_text, autojunk=False)
                ratio = matcher.ratio()
                longest = max((block.size for block in matcher.get_matching_blocks()), default=0)
                score = (ratio, longest, prefix_end, prefix_text)
                if best_prefix is None or score[:2] > best_prefix[:2]:
                    best_prefix = score
            return best_prefix

        candidate_start = left_start
        candidate_text = left_text
        best = best_right_prefix(candidate_text)
        if best is None or best[0] < 0.72 or best[1] < 6:
            suffix_options: list[tuple[float, int, int, str, int, str]] = []
            suffix_text = ""
            for suffix_start in range(left_end, left_start, -1):
                suffix_text = pieces[suffix_start] + suffix_text
                if len(suffix_text) < 6:
                    continue
                if len(suffix_text) > 40:
                    break
                suffix_best = best_right_prefix(suffix_text)
                if suffix_best is None or suffix_best[0] < 0.72 or suffix_best[1] < 6:
                    continue
                ratio, longest, prefix_end, prefix_match = suffix_best
                suffix_options.append(
                    (ratio, longest, len(suffix_text), prefix_end, suffix_start, prefix_match)
                )
            if not suffix_options:
                continue
            ratio, longest, _suffix_length, right_match_end, candidate_start, right_match_text = max(
                suffix_options, key=lambda row: (row[0], row[1], row[2])
            )
            candidate_text = "".join(pieces[candidate_start : left_end + 1]).strip()
        else:
            ratio, longest, right_match_end, right_match_text = best
        # A short abandoned fragment may precede the first complete attempt:
        # “在广 / 我们在广西做获客系统 / 我们在广西做AI获客系统”.
        # Include it only when the same fragment occurs near the beginning of
        # both full takes and is acoustically adjacent to the candidate.
        if pair_index > 0:
            previous_start, previous_end, previous_text = utterances[pair_index - 1]
            if (
                previous_end + 1 == candidate_start
                and 1 <= len(previous_text) <= 4
                and previous_text in candidate_text[:8]
                and previous_text in right_match_text[:10]
            ):
                candidate_start = previous_start
                candidate_text = "".join(pieces[candidate_start : left_end + 1]).strip()
        candidate = _span_operation(
            tokens,
            candidate_start,
            left_end,
            operation="deletion",
            source="local_restart_detector",
            type="false_start",
            confidence=max(0.85, min(0.95, round(ratio, 2))),
            reason=(
                f"仅检测到相邻 ASR 话语存在高相似重说骨架（ratio={ratio:.2f}, "
                f"longest={longest}）；必须由独立无损审计决定是否删除前一话语或其重说尾部"
            ),
        )
        candidate["preferred_take"] = f"候选保留后一话语的重说前缀：{right_match_text}"
        candidate["comparison_span"] = {
            "start_token_id": str(tokens[_right_start].get("id") or ""),
            "end_token_id": str(tokens[right_match_end].get("id") or ""),
            "source_text": right_match_text,
        }
        candidate["risk_flags"] = risk_flags(
            candidate_text, "", business_terms, tokens[candidate_start : left_end + 1]
        )
        candidates.append(candidate)
    return candidates


def detect_local_correction_candidates(
    tokens: list[dict[str, Any]], business_terms: list[str] | None = None
) -> list[dict[str, Any]]:
    """Propose high-signal 的/地/得 homophone corrections without executing them.

    Punctuationless ASR often emits an intentional rhetorical hand-off as
    ``X X的 + subject/predicate``.  The first X completes the previous clause,
    while the second starts a degree/result complement and should normally be
    followed by ``得``.  We only create a candidate when the duplicated phrase
    is explicit and a new subject/result frame follows; Flash and Pro still
    review the full local context before the compiler may change display text.
    """
    business_terms = business_terms or []
    pieces = [str(token.get("text") or "") for token in tokens]
    result: list[dict[str, Any]] = []
    subject_prefixes = (
        "我", "你", "他", "她", "它", "我们", "你们", "他们", "大家", "人", "客户",
        "让我", "让人", "令人", "使我", "使人",
    )
    for particle_i, particle in enumerate(pieces):
        if particle != "的" or particle_i + 1 >= len(tokens):
            continue
        right_prefix = "".join(pieces[particle_i + 1 : min(len(tokens), particle_i + 6)]).strip()
        if not right_prefix.startswith(subject_prefixes):
            continue
        repeated_phrase = ""
        for phrase_tokens in range(min(4, particle_i // 2), 0, -1):
            left_start = particle_i - phrase_tokens * 2
            left = pieces[left_start : left_start + phrase_tokens]
            right = pieces[left_start + phrase_tokens : particle_i]
            phrase = "".join(left).strip()
            if left == right and phrase and len(phrase) >= 2 and not _punctuation_only(phrase):
                repeated_phrase = phrase
                break
        if not repeated_phrase:
            continue
        candidate = _span_operation(
            tokens,
            particle_i,
            particle_i,
            operation="correction",
            source="local_homophone_grammar_detector",
            confidence=0.9,
            replacement="得",
            reason=(
                f"检测到相邻重复谓语“{repeated_phrase}”后接‘的+主语/结果’，"
                "仅提出同音助词‘得’候选，必须经 Flash 与 Pro 独立复核"
            ),
        )
        candidate["risk_flags"] = risk_flags(
            str(candidate.get("source_text") or ""),
            "得",
            business_terms,
            tokens[particle_i : particle_i + 1],
        )
        result.append(candidate)
    return result


def normalize_candidate_response(
    parsed: dict[str, Any],
    tokens: list[dict[str, Any]],
    business_terms: list[str] | None = None,
    *,
    anchors: dict[str, dict[str, Any]] | None = None,
    allowed_range: tuple[int, int] | None = None,
    window_id: str = "",
    skip_invalid_operations: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(parsed.get("corrections"), list) or not isinstance(parsed.get("deletions"), list):
        raise ValueError("候选响应必须包含 corrections 和 deletions 数组")
    business_terms = business_terms or []
    corrections = _normalize_operations(
        parsed.get("corrections"), tokens, "correction", business_terms,
        anchors=anchors, allowed_range=allowed_range, window_id=window_id,
        skip_invalid_operations=skip_invalid_operations,
    )
    deletions = _normalize_operations(
        parsed.get("deletions"), tokens, "deletion", business_terms,
        anchors=anchors, allowed_range=allowed_range, window_id=window_id,
        skip_invalid_operations=skip_invalid_operations,
    )
    return {"corrections": corrections, "deletions": deletions}


def merge_candidates(local: list[dict[str, Any]], ai: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[int, int], dict[str, Any]] = {}
    locally_retained_comparisons = {
        (int(comparison["start_i"]), int(comparison["end_i"]))
        for item in local
        for comparison in [item.get("comparison_span") or {}]
        if "start_i" in comparison and "end_i" in comparison
    }
    for item in [*local, *ai]:
        key = (int(item["start_i"]), int(item["end_i"]))
        if item.get("source") != "local_repeat_detector" and key in locally_retained_comparisons:
            # The local detector chose the earlier exact copy and records this
            # range as the copy to retain. A model candidate pointing at that
            # retained side would otherwise allow both occurrences to be
            # deleted by two individually plausible reviews.
            continue
        if key in merged:
            sources = set(merged[key].get("evidence_sources") or [merged[key].get("source")])
            sources.add(str(item.get("source") or "ai_candidate"))
            merged[key]["evidence_sources"] = sorted(source for source in sources if source)
            candidate_types = set(merged[key].get("candidate_types") or [merged[key].get("type")])
            candidate_types.add(str(item.get("type") or ""))
            merged[key]["candidate_types"] = sorted(value for value in candidate_types if value)
            if merged[key].get("source") == "local_repeat_detector" and item.get("source") != "local_repeat_detector":
                merged[key]["type"] = item.get("type")
                merged[key]["reason"] = item.get("reason")
                merged[key]["preferred_take"] = item.get("preferred_take")
            merged[key]["confidence"] = max(float(merged[key].get("confidence", 0)), float(item.get("confidence", 0)))
        else:
            merged[key] = dict(item)
    result = sorted(merged.values(), key=lambda row: (int(row["start_i"]), int(row["end_i"])))
    for index, item in enumerate(result, start=1):
        item["candidate_id"] = f"d{index:04d}"
    return result


def merge_corrections(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[int, int, str], dict[str, Any]] = {}
    for item in values:
        key = (int(item["start_i"]), int(item["end_i"]), str(item.get("replacement") or ""))
        if key in merged:
            merged[key]["confidence"] = max(
                float(merged[key].get("confidence", 0)), float(item.get("confidence", 0))
            )
            window_ids = set(merged[key].get("window_ids") or [merged[key].get("window_id")])
            window_ids.add(str(item.get("window_id") or ""))
            merged[key]["window_ids"] = sorted(value for value in window_ids if value)
        else:
            merged[key] = dict(item)
    result = sorted(merged.values(), key=lambda row: (int(row["start_i"]), int(row["end_i"])))
    for index, item in enumerate(result, start=1):
        item["candidate_id"] = f"c{index:04d}"
    return result


def correction_to_repeat_deletion(
    item: dict[str, Any], tokens: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Turn exact contraction corrections such as AIAI→AI into timed deletions."""
    if item.get("operation") != "correction":
        return None
    start, end = int(item["start_i"]), int(item["end_i"])
    source_pieces = [str(token.get("text") or "") for token in tokens[start : end + 1]]
    replacement = str(item.get("replacement") or "")
    if not replacement or "".join(source_pieces) == replacement:
        return None
    for relative_start in range(len(source_pieces)):
        for relative_end in range(relative_start, len(source_pieces)):
            kept = source_pieces[:relative_start] + source_pieces[relative_end + 1 :]
            if "".join(kept) != replacement:
                continue
            removed = "".join(source_pieces[relative_start : relative_end + 1])
            left = "".join(source_pieces[:relative_start])
            right = "".join(source_pieces[relative_end + 1 :])
            if not removed or not (left.endswith(removed) or right.startswith(removed)):
                continue
            absolute_start = start + relative_start
            absolute_end = start + relative_end
            row = _span_operation(
                tokens,
                absolute_start,
                absolute_end,
                operation="deletion",
                source="deepseek_candidate",
                confidence=float(item.get("confidence", 0)),
                reason=(
                    "AI 将真实重复误报为纠错；本地逐 token 证明 replacement 仅删除了相邻完全重复片段。"
                    + str(item.get("reason") or "")
                ),
                type="exact_repeat",
            )
            row["preferred_take"] = replacement
            row["risk_flags"] = risk_flags(removed, "", [], tokens[absolute_start : absolute_end + 1])
            return row
    return None


def group_review_items(
    items: list[dict[str, Any]], *, max_size: int = 4, max_gap_tokens: int = 32
) -> list[list[dict[str, Any]]]:
    """Keep operations from one restart chain in the same review request."""
    ordered = sorted(items, key=lambda row: (int(row["start_i"]), int(row["end_i"])))
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_end = -1
    for item in ordered:
        start = int(item["start_i"])
        end = int(item["end_i"])
        if current and (len(current) >= max_size or start > current_end + max_gap_tokens):
            groups.append(current)
            current = []
            current_end = -1
        current.append(item)
        current_end = max(current_end, end)
    if current:
        groups.append(current)
    return groups


def build_review_items(items: list[dict[str, Any]], tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pieces = [str(token.get("text") or "") for token in tokens]
    group_start = min((int(item["start_i"]) for item in items), default=0)
    group_end = max((int(item["end_i"]) for item in items), default=max(0, len(tokens) - 1))
    group_before_start = max(0, group_start - 32)
    group_after_end = min(len(tokens) - 1, group_end + 32)
    deletion_indices = {
        index
        for item in items
        if item.get("operation") == "deletion"
        for index in range(int(item["start_i"]), int(item["end_i"]) + 1)
    }
    correction_by_start = {
        int(item["start_i"]): item
        for item in items
        if item.get("operation") == "correction"
    }
    correction_internal = {
        index
        for item in correction_by_start.values()
        for index in range(int(item["start_i"]) + 1, int(item["end_i"]) + 1)
    }
    group_after_parts: list[str] = []
    for index in range(group_before_start, group_after_end + 1):
        if index in deletion_indices or index in correction_internal:
            continue
        if index in correction_by_start:
            group_after_parts.append(str(correction_by_start[index].get("replacement") or ""))
        else:
            group_after_parts.append(pieces[index])
    related_operations = [
        {
            "candidate_id": str(item.get("candidate_id") or ""),
            "operation": str(item.get("operation") or ""),
            "type": str(item.get("type") or ""),
            "source_text": str(item.get("source_text") or ""),
            "replacement": str(item.get("replacement") or ""),
            "source_indices": [int(item["start_i"]), int(item["end_i"])],
        }
        for item in items
    ]
    group_original_text = "".join(pieces[group_before_start : group_after_end + 1])
    text_after_all_operations = "".join(group_after_parts)
    result: list[dict[str, Any]] = []
    for item in items:
        start, end = int(item["start_i"]), int(item["end_i"])
        before_start, after_end = max(0, start - 32), min(len(tokens) - 1, end + 32)
        context_before = "".join(pieces[before_start:start])
        context_after = "".join(pieces[end + 1 : after_end + 1])
        without = "".join(pieces[before_start:start] + pieces[end + 1 : after_end + 1])
        previous_end = float(tokens[start - 1].get("end", 0) or 0) if start > 0 else float(tokens[start].get("start", 0) or 0)
        candidate_start = float(tokens[start].get("start", previous_end) or previous_end)
        candidate_end = float(tokens[end].get("end", candidate_start) or candidate_start)
        next_start = float(tokens[end + 1].get("start", candidate_end) or candidate_end) if end + 1 < len(tokens) else candidate_end
        result.append(
            {
                "candidate_id": item["candidate_id"],
                "operation": item["operation"],
                "type": item.get("type"),
                "source_text": item["source_text"],
                "replacement": item.get("replacement"),
                "context_before": context_before,
                "context_after": context_after,
                "original_text": context_before + str(item.get("source_text") or "") + context_after,
                "text_after_operation": without if item["operation"] == "deletion" else (
                    context_before + str(item.get("replacement") or "") + context_after
                ),
                "preferred_take": item.get("preferred_take", ""),
                "comparison_span": item.get("comparison_span") or {},
                "related_operations": related_operations,
                "group_original_text": group_original_text,
                "text_after_all_operations": text_after_all_operations,
                "timing_evidence": {
                    "pause_before_ms": max(0, round((candidate_start - previous_end) * 1000)),
                    "pause_after_ms": max(0, round((next_start - candidate_end) * 1000)),
                    "duration_ms": max(0, round((candidate_end - candidate_start) * 1000)),
                },
                "risk_flags": item.get("risk_flags") or [],
            }
        )
    return result


def normalize_reviews(parsed: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if not isinstance(parsed.get("reviews"), list):
        raise ValueError("复核响应必须包含 reviews 数组")
    expected = {str(item["candidate_id"]) for item in items}
    item_by_id = {str(item["candidate_id"]): item for item in items}
    proof_fields = {
        "failure_expression",
        "same_syntactic_role",
        "proposition_preserved",
        "discourse_function_preserved",
        "information_loss",
        "edited_text_fluent",
        "span_exact",
    }
    result: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(parsed["reviews"], start=1):
        if not isinstance(row, dict):
            raise ValueError(f"reviews[{index}] 必须是对象")
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in expected or candidate_id in result:
            raise ValueError(f"reviews[{index}] candidate_id 无效或重复")
        verdict = str(row.get("verdict") or "")
        if verdict not in {"approve", "reject", "uncertain"}:
            raise ValueError(f"reviews[{index}] verdict 无效")
        confidence = float(row.get("confidence", 0))
        if not 0 <= confidence <= 1:
            raise ValueError(f"reviews[{index}] confidence 越界")
        proof = row.get("proof") if isinstance(row.get("proof"), dict) else {}
        if item_by_id[candidate_id].get("operation") == "deletion":
            missing_proof = sorted(field for field in proof_fields if not isinstance(proof.get(field), bool))
            if missing_proof:
                raise ValueError(f"reviews[{index}] 删除证明缺少布尔字段：{missing_proof}")
        result[candidate_id] = {
            "candidate_id": candidate_id,
            "verdict": verdict,
            "confidence": confidence,
            "reason": str(row.get("reason") or ""),
            "preferred_take": str(row.get("preferred_take") or ""),
            "proof": {field: proof.get(field) for field in sorted(proof_fields)} if proof else {},
        }
    if set(result) != expected:
        missing = sorted(expected - set(result))
        raise ValueError(f"复核没有覆盖全部候选：{missing[:8]}")
    return result


def build_compiled_audit_groups(
    tokens: list[dict[str, Any]], deletions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Build final edited-text neighborhoods for every executable deletion.

    Blind testing proved that a lone Flash-approved deletion can still remove
    a required verb ("想看到外面") or an intentional rhetorical repetition
    ("太清晰，清晰得...").  Auditing only interacting edits was therefore an
    unsafe optimization. All operations that would actually reach the video
    are checked here, while rejected/uncertain candidates still incur no Pro
    cost. Multiple nearby operations share one neighborhood and every group is
    sent in one batched request.
    """
    if not deletions:
        return []
    pieces = [str(token.get("text") or "") for token in tokens]
    ordered = sorted(deletions, key=lambda row: (int(row["start_i"]), int(row["end_i"])))
    clusters: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_end = -1
    for item in ordered:
        start = int(item["start_i"])
        end = int(item["end_i"])
        if current and start > current_end + 32:
            clusters.append(current)
            current = []
            current_end = -1
        current.append(item)
        current_end = max(current_end, end)
    if current:
        clusters.append(current)

    result: list[dict[str, Any]] = []
    for cluster in clusters:
        first = min(int(item["start_i"]) for item in cluster)
        last = max(int(item["end_i"]) for item in cluster)
        context_start = max(0, first - 32)
        context_end = min(len(tokens) - 1, last + 32)
        deleted_indices = {
            index
            for item in cluster
            for index in range(int(item["start_i"]), int(item["end_i"]) + 1)
        }
        original_text = "".join(pieces[context_start : context_end + 1])
        edited_text = "".join(
            pieces[index]
            for index in range(context_start, context_end + 1)
            if index not in deleted_indices
        )
        result.append({
            "group_id": f"G{len(result) + 1:03d}",
            "operation_ids": [str(item.get("candidate_id") or "") for item in cluster],
            "original_text": original_text,
            "edited_text": edited_text,
            "operations": [
                {
                    "candidate_id": str(item.get("candidate_id") or ""),
                    "type": str(item.get("type") or ""),
                    "source_text": str(item.get("source_text") or ""),
                }
                for item in cluster
            ],
        })
    return result


def normalize_compiled_audits(
    parsed: dict[str, Any], groups: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    if str(parsed.get("version") or "") != COMPILED_AUDIT_VERSION:
        raise ValueError("组合文稿审计版本无效")
    rows = parsed.get("audits")
    if not isinstance(rows, list):
        raise ValueError("组合文稿审计必须包含 audits 数组")
    expected = {str(group["group_id"]) for group in groups}
    result: dict[str, dict[str, Any]] = {}
    proof_fields = {
        "meaning_preserved", "edited_text_fluent", "one_final_take", "no_failed_attempt"
    }
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"audits[{index}] 必须是对象")
        group_id = str(row.get("group_id") or "")
        if group_id not in expected or group_id in result:
            raise ValueError(f"audits[{index}] group_id 无效或重复")
        verdict = str(row.get("verdict") or "")
        if verdict not in {"approve", "rollback"}:
            raise ValueError(f"audits[{index}] verdict 无效")
        confidence = float(row.get("confidence", 0) or 0)
        if not 0 <= confidence <= 1:
            raise ValueError(f"audits[{index}] confidence 越界")
        proof = row.get("proof") if isinstance(row.get("proof"), dict) else {}
        if any(not isinstance(proof.get(field), bool) for field in proof_fields):
            raise ValueError(f"audits[{index}] proof 不完整")
        all_true = all(proof.get(field) is True for field in proof_fields)
        if verdict == "approve" and not all_true:
            raise ValueError(f"audits[{index}] approve 与 proof 冲突")
        if verdict == "rollback" and all_true:
            raise ValueError(f"audits[{index}] rollback 与 proof 冲突")
        result[group_id] = {
            "group_id": group_id,
            "verdict": verdict,
            "confidence": confidence,
            "reason": str(row.get("reason") or ""),
            "proof": {field: proof[field] for field in sorted(proof_fields)},
        }
    if set(result) != expected:
        raise ValueError(f"组合文稿审计未覆盖全部分组：{sorted(expected - set(result))}")
    return result


def rollback_failed_compiled_audits(
    tokens: list[dict[str, Any]],
    compiled: dict[str, Any],
    groups: list[dict[str, Any]],
    audits: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    deletion_by_id = {
        str(item.get("candidate_id") or ""): item
        for item in compiled.get("verified_deletions") or []
    }

    def review_proof_ok(review: dict[str, Any]) -> bool:
        proof = review.get("proof") if isinstance(review.get("proof"), dict) else {}
        return bool(
            proof.get("failure_expression") is True
            and proof.get("same_syntactic_role") is True
            and proof.get("proposition_preserved") is True
            and proof.get("discourse_function_preserved") is True
            and proof.get("information_loss") is False
            and proof.get("edited_text_fluent") is True
            and proof.get("span_exact") is True
        )

    def strong_upstream_consensus(group: dict[str, Any]) -> bool:
        for candidate_id in group["operation_ids"]:
            item = deletion_by_id.get(str(candidate_id)) or {}
            flash = item.get("independent_review") if isinstance(item.get("independent_review"), dict) else {}
            pro = item.get("pro_review") if isinstance(item.get("pro_review"), dict) else {}
            if not (
                flash.get("verdict") == "approve"
                and float(flash.get("confidence", 0) or 0) >= 0.95
                and review_proof_ok(flash)
                and pro.get("verdict") == "approve"
                and float(pro.get("confidence", 0) or 0) >= 0.90
                and review_proof_ok(pro)
            ):
                return False
        return True

    rollback_ids: set[str] = set()
    for group in groups:
        audit = audits.get(str(group["group_id"]), {})
        required_confidence = 0.90 if strong_upstream_consensus(group) else 0.95
        if (
            audit.get("verdict") != "approve"
            or float(audit.get("confidence", 0) or 0) < required_confidence
        ):
            rollback_ids.update(str(value) for value in group["operation_ids"])
    compiled["compiled_transcript_audits"] = [
        {
            **group,
            "audit": audits.get(str(group["group_id"])) or {},
            "executed": not any(item in rollback_ids for item in group["operation_ids"]),
        }
        for group in groups
    ]
    if not rollback_ids:
        return compiled
    kept: list[dict[str, Any]] = []
    rolled_back: list[dict[str, Any]] = []
    audit_by_operation = {
        candidate_id: audits.get(str(group["group_id"])) or {}
        for group in groups
        for candidate_id in group["operation_ids"]
    }
    for item in compiled.get("verified_deletions") or []:
        candidate_id = str(item.get("candidate_id") or "")
        if candidate_id not in rollback_ids:
            kept.append(item)
            continue
        rolled_back.append({
            **item,
            "decision_status": "uncertain",
            "rejection_reason": "compiled_transcript_audit_rollback",
            "compiled_transcript_audit": audit_by_operation.get(candidate_id) or {},
        })
    compiled["verified_deletions"] = kept
    compiled["delete_ranges"] = kept
    compiled["uncertain_operations"] = [
        *(compiled.get("uncertain_operations") or []),
        *rolled_back,
    ]
    compiled["uncertain_operation_count"] = len(compiled["uncertain_operations"])
    compiled["validation"] = validate_compiled_operations(
        tokens,
        kept,
        list(compiled.get("corrections") or []),
    )
    compiled["semantic_quality_status"] = "safe_output"
    return compiled


def bounded_span_calibration_targets(
    candidates: list[dict[str, Any]], reviews: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Select only narrow, structurally found restarts with an unsure span."""
    result: list[dict[str, Any]] = []
    for item in candidates:
        review = reviews.get(str(item.get("candidate_id") or "")) or {}
        proof = review.get("proof") if isinstance(review.get("proof"), dict) else {}
        proof_ok = bool(
            proof.get("failure_expression") is True
            and proof.get("same_syntactic_role") is True
            and proof.get("proposition_preserved") is True
            and proof.get("discourse_function_preserved") is True
            and proof.get("information_loss") is False
            and proof.get("edited_text_fluent") is True
            and proof.get("span_exact") is True
        )
        span_length = int(item.get("end_i", -1)) - int(item.get("start_i", 0)) + 1
        comparison = item.get("comparison_span") if isinstance(item.get("comparison_span"), dict) else {}
        comparison_text = str(comparison.get("source_text") or "")
        embedded_retained_repeat = bool(
            comparison_text
            and comparison_text != str(item.get("source_text") or "")
            and comparison_text in str(item.get("source_text") or "")
        )
        if (
            item.get("operation") == "deletion"
            and item.get("type") == "false_start"
            and str(item.get("source") or "") in {
                "local_restart_detector", "local_restart_chain_detector"
            }
            and 2 <= span_length <= 24
            and str(review.get("verdict") or "") == "approve"
            and float(review.get("confidence", 0) or 0) >= 0.85
            and (
                float(review.get("confidence", 0) or 0) < 0.95
                or embedded_retained_repeat
            )
            and proof_ok
            and not item.get("risk_flags")
        ):
            result.append(item)
    return result


def build_bounded_span_choice_items(
    items: list[dict[str, Any]], tokens: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    pieces = [str(token.get("text") or "") for token in tokens]
    result: list[dict[str, Any]] = []
    for item in items:
        start_i, end_i = int(item["start_i"]), int(item["end_i"])
        context_start = max(0, start_i - 24)
        context_end = min(len(tokens) - 1, end_i + 24)
        options: list[dict[str, Any]] = []
        seen: set[tuple[int, int]] = set()

        def add_option(option_start: int, option_end: int) -> None:
            key = (option_start, option_end)
            if key in seen or not start_i <= option_start <= option_end <= end_i:
                return
            seen.add(key)
            deleted = "".join(pieces[option_start : option_end + 1])
            edited = "".join(
                pieces[index]
                for index in range(context_start, context_end + 1)
                if not option_start <= index <= option_end
            )
            options.append({
                "choice_id": f"S{option_start:06d}-{option_end:06d}",
                "source_indices": [option_start, option_end],
                "deleted_text": deleted,
                "edited_text": edited,
            })

        # The original range is shown for comparison but normalization below
        # accepts only a strict subrange.  A low-confidence original span must
        # remain KEEP rather than being upgraded by the same opinion again.
        add_option(start_i, end_i)
        for trim_right in range(1, min(8, end_i - start_i) + 1):
            add_option(start_i, end_i - trim_right)
        # Local restart detectors anchor the beginning from timing and repeated
        # structure.  The uncertain part is the right edge where a repeated
        # word may belong to the retained clause.  Never expose left-trimmed
        # options: they can strand the failed prefix ("这...") in the video.
        result.append({
            "candidate_id": str(item["candidate_id"]),
            "original_text": "".join(pieces[context_start : context_end + 1]),
            "original_candidate_text": str(item.get("source_text") or ""),
            "preferred_take": str(item.get("preferred_take") or ""),
            "options": options[:32],
        })
    return result


def normalize_bounded_span_choices(
    parsed: dict[str, Any],
    items: list[dict[str, Any]],
    tokens: list[dict[str, Any]],
    business_terms: list[str],
) -> list[dict[str, Any]]:
    if str(parsed.get("version") or "") != BOUNDED_SPAN_CHOICE_VERSION:
        raise ValueError("有界范围校准 version 无效")
    rows = parsed.get("choices")
    if not isinstance(rows, list):
        raise ValueError("有界范围校准 choices 必须是数组")
    choice_items = build_bounded_span_choice_items(items, tokens)
    choice_by_candidate = {
        str(row["candidate_id"]): {
            str(option["choice_id"]): option for option in row["options"]
        }
        for row in choice_items
    }
    item_by_id = {str(item["candidate_id"]): item for item in items}
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"choices[{row_index}] 必须是对象")
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in item_by_id or candidate_id in seen:
            raise ValueError(f"choices[{row_index}] candidate_id 无效或重复")
        seen.add(candidate_id)
        choice_id = str(row.get("choice_id") or "")
        confidence = float(row.get("confidence", 0) or 0)
        if not 0 <= confidence <= 1:
            raise ValueError(f"choices[{row_index}] confidence 越界")
        if choice_id == "KEEP" or confidence < 0.99:
            continue
        option = choice_by_candidate[candidate_id].get(choice_id)
        if option is None:
            raise ValueError(f"choices[{row_index}] 引用了未枚举的方案")
        parent = item_by_id[candidate_id]
        start_i, end_i = map(int, option["source_indices"])
        if (start_i, end_i) == (int(parent["start_i"]), int(parent["end_i"])):
            continue
        calibrated = _span_operation(
            tokens,
            start_i,
            end_i,
            candidate_id=f"{candidate_id}c1",
            operation="deletion",
            source="pro_bounded_span_choice",
            type="false_start",
            confidence=max(float(parent.get("confidence", 0) or 0), confidence),
            reason=str(row.get("reason") or "Pro 从程序枚举的原候选子范围中选择")[:500],
        )
        calibrated["parent_candidate_id"] = candidate_id
        calibrated["calibration_confidence"] = confidence
        calibrated["preferred_take"] = str(parent.get("preferred_take") or "")
        calibrated["comparison_span"] = parent.get("comparison_span") or {}
        calibrated["risk_flags"] = risk_flags(
            calibrated["source_text"], "", business_terms, tokens[start_i : end_i + 1]
        )
        result.append(calibrated)
    missing = sorted(set(item_by_id) - seen)
    if missing:
        raise ValueError(f"有界范围校准没有覆盖全部候选：{missing}")
    return result


def span_repair_targets(
    candidates: list[dict[str, Any]], reviews: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Select deletions needing a bounded exact-range calibration."""
    result: list[dict[str, Any]] = []
    for item in candidates:
        review = reviews.get(str(item.get("candidate_id") or "")) or {}
        proof = review.get("proof") if isinstance(review.get("proof"), dict) else {}
        reason = str(review.get("reason") or "")
        if item.get("type") not in AUTO_DELETE_TYPES:
            continue
        rejected_for_span = (
            review.get("verdict") == "reject"
            and proof.get("span_exact") is False
            and any(marker in reason for marker in ("范围", "过大", "不精确", "只应", "仅"))
        )
        false_start_needs_calibration = (
            item.get("type") == "false_start"
            and float(item.get("confidence", 0)) >= 0.85
            and str(item.get("source") or "") != "local_repeat_detector"
            and (
                review.get("verdict") == "approve"
                or (
                    review.get("verdict") == "reject"
                    and proof.get("failure_expression") is True
                    and proof.get("edited_text_fluent") is False
                )
            )
        )
        if rejected_for_span or false_start_needs_calibration:
            result.append(item)
    return result


def build_span_repair_items(
    items: list[dict[str, Any]],
    reviews: dict[str, dict[str, Any]],
    tokens: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    review_context = {
        str(row["candidate_id"]): row
        for row in build_review_items(items, tokens)
    }
    return [
        {
            **review_context[str(item["candidate_id"])],
            "independent_review": reviews[str(item["candidate_id"])],
        }
        for item in items
    ]


def normalize_span_repairs(
    parsed: dict[str, Any],
    items: list[dict[str, Any]],
    tokens: list[dict[str, Any]],
    business_terms: list[str],
    anchors: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if parsed.get("version") != "semantic-span-repairs-v1":
        raise ValueError("范围校准 version 无效")
    rows = parsed.get("repairs")
    if not isinstance(rows, list):
        raise ValueError("范围校准 repairs 必须是数组")
    item_by_id = {str(item["candidate_id"]): item for item in items}
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"repairs[{index}] 必须是对象")
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in item_by_id or candidate_id in seen:
            raise ValueError(f"repairs[{index}] candidate_id 无效或重复")
        seen.add(candidate_id)
        action = str(row.get("action") or "")
        if action == "unresolved":
            continue
        parent = item_by_id[candidate_id]
        if action == "keep":
            if parent.get("type") == "false_start" and float(parent.get("confidence", 0)) >= 0.85:
                kept = dict(parent)
                kept["candidate_id"] = f"{candidate_id}r1"
                kept["source"] = "pro_span_repair"
                kept["parent_candidate_id"] = candidate_id
                kept["confidence"] = max(
                    float(parent.get("confidence", 0)), float(row.get("confidence", 0) or 0)
                )
                result.append(kept)
            continue
        if action != "replace":
            raise ValueError(f"repairs[{index}] action 无效")
        normalized = normalize_candidate_response(
            {
                "corrections": [],
                "deletions": [{
                    "anchor": row.get("anchor"),
                    "source_text": row.get("source_text"),
                    "occurrence": row.get("occurrence", 1),
                    "type": row.get("type") or parent.get("type"),
                    "confidence": row.get("confidence", 0),
                    "reason": row.get("reason"),
                    "preferred_take": row.get("preferred_take"),
                }],
            },
            tokens,
            business_terms,
            anchors=anchors,
            allowed_range=(0, len(tokens) - 1),
            window_id="span-repair",
            skip_invalid_operations=False,
        )["deletions"][0]
        if normalized.get("type") != parent.get("type"):
            raise ValueError(f"repairs[{index}] 不得改变删除类型")
        parent_start, parent_end = int(parent["start_i"]), int(parent["end_i"])
        repaired_start, repaired_end = int(normalized["start_i"]), int(normalized["end_i"])
        strict_subrange = (
            parent_start <= repaired_start <= repaired_end <= parent_end
            and (repaired_start, repaired_end) != (parent_start, parent_end)
        )
        bounded_false_start_expansion = (
            parent.get("type") == "false_start"
            and float(parent.get("confidence", 0)) >= 0.85
            and repaired_start <= parent_start <= parent_end <= repaired_end
            and parent_start - repaired_start <= 16
            and repaired_end - parent_end <= 16
            and (repaired_start, repaired_end) != (parent_start, parent_end)
        )
        if not (strict_subrange or bounded_false_start_expansion):
            raise ValueError(
                f"repairs[{index}] 必须是严格子范围，或 false_start 的16-token内完整起句扩展"
            )
        normalized["candidate_id"] = f"{candidate_id}r1"
        normalized["source"] = "pro_span_repair"
        normalized["parent_candidate_id"] = candidate_id
        result.append(normalized)
    missing = sorted(set(item_by_id) - seen)
    if missing:
        raise ValueError(f"范围校准没有覆盖全部候选：{missing}")
    return result


def needs_pro_review(item: dict[str, Any], review: dict[str, Any] | None) -> bool:
    if not review:
        return True
    if item.get("source") == "local_homophone_grammar_detector":
        return True
    if item.get("source") == "local_restart_chain_detector":
        return True
    if item.get("source") == "pro_bounded_span_choice":
        return True
    if item.get("operation") == "deletion" and review.get("verdict") == "approve":
        # Any deletion that might reach the video gets a genuinely independent
        # Pro decision. Flash-only confidence is not a release gate.
        return True
    if item.get("type") == "semantic_repeat":
        return True
    if item.get("risk_flags"):
        return True
    if review.get("verdict") == "uncertain" or float(review.get("confidence", 0)) < 0.95:
        return True
    if item.get("operation") == "correction" and correction_requires_audio(item):
        return True
    return False


def correction_requires_audio(item: dict[str, Any]) -> bool:
    if item.get("operation") != "correction":
        return False
    if item.get("risk_flags"):
        return True
    source = str(item.get("source_text") or "")
    replacement = str(item.get("replacement") or "")
    return not (_english_case_only(source, replacement) or _same_pronunciation(source, replacement))


def _declared_retained_quotes(value: str) -> list[str]:
    """Return only quoted text grammatically governed by “保留”."""
    if "保留" not in value:
        return []
    return [
        text.strip()
        for text in re.findall(
            r"(?:完整)?保留(?:第[一二两]次|前一遍|后一遍|前者|后者)?[^“\"]{0,12}[“\"]([^”\"]+)[”\"]",
            value,
        )
        if text.strip()
    ]


def deletion_contains_declared_retained_text(
    item: dict[str, Any], review: dict[str, Any] | None = None
) -> bool:
    source_text = str(item.get("source_text") or "")
    comparison = item.get("comparison_span") if isinstance(item.get("comparison_span"), dict) else {}
    retained_outside_range = str(comparison.get("source_text") or "")
    for value in (
        str(item.get("preferred_take") or ""),
        str((review or {}).get("preferred_take") or ""),
    ):
        if any(
            text in source_text and text not in retained_outside_range
            for text in _declared_retained_quotes(value)
        ):
            return True
    return False


def _has_immediately_adjacent_identical_take(
    tokens: list[dict[str, Any]], item: dict[str, Any]
) -> bool:
    """Prove that an exact-repeat deletion leaves an adjacent identical take.

    The retained-text guard compares words, so two identical occurrences are
    otherwise indistinguishable.  This exception is deliberately limited to
    a byte-for-byte adjacent take; a repeated phrase in a different clause is
    not sufficient evidence because it may have a different grammatical role.
    """
    if str(item.get("type") or "") != "exact_repeat":
        return False
    source_text = str(item.get("source_text") or "")
    if not source_text:
        return False
    start_i = int(item.get("start_i", -1))
    end_i = int(item.get("end_i", -1))

    right = ""
    for index in range(end_i + 1, len(tokens)):
        right += str(tokens[index].get("text") or "")
        if len(right) >= len(source_text):
            break
    if right == source_text:
        return True

    left_parts: list[str] = []
    for index in range(start_i - 1, -1, -1):
        left_parts.append(str(tokens[index].get("text") or ""))
        left = "".join(reversed(left_parts))
        if len(left) >= len(source_text):
            return left == source_text
    return False


def deletion_splits_aabb_reduplication(
    tokens: list[dict[str, Any]], item: dict[str, Any]
) -> bool:
    """Reject deletion of either doubled half of a lexical AABB expression."""
    start_i = int(item.get("start_i", -1))
    end_i = int(item.get("end_i", -1))
    if start_i < 0 or end_i < start_i:
        return False
    pieces = [str(token.get("text") or "") for token in tokens]
    for window_start in range(max(0, start_i - 3), min(start_i, len(tokens) - 4) + 1):
        window_end = window_start + 3
        if not (window_start <= start_i <= end_i <= window_end):
            continue
        chars = pieces[window_start : window_end + 1]
        if (
            all(len(char) == 1 for char in chars)
            and chars[0] == chars[1]
            and chars[2] == chars[3]
            and chars[0] != chars[2]
            and (start_i, end_i) in {
                (window_start, window_start + 1),
                (window_start + 2, window_start + 3),
            }
        ):
            return True
    return False


QUESTION_FRAMES = (
    "是不是", "有没有", "能不能", "会不会", "要不要", "该不该", "可不可以",
    "为什么", "怎么", "什么", "谁", "多少", "哪一个", "哪里", "是否",
)


def deletion_changes_question_to_statement(item: dict[str, Any]) -> bool:
    """Protect a complete question from being mistaken for a failed take.

    Similar wording does not imply the same discourse function. A rhetorical
    question followed by its answer is intentional structure, not repetition.
    An exact re-take of the same question remains eligible for deletion.
    """
    source_text = str(item.get("source_text") or "")
    source_frames = {frame for frame in QUESTION_FRAMES if frame in source_text}
    if not source_frames:
        return False
    comparison = item.get("comparison_span") if isinstance(item.get("comparison_span"), dict) else {}
    retained_text = str(comparison.get("source_text") or item.get("preferred_take") or "")
    return not any(frame in retained_text for frame in source_frames)


def deletion_removes_unique_complete_question(item: dict[str, Any]) -> bool:
    """Reject deleting a distinct question merely because another uses the same frame.

    “你是谁 / 你的客户是谁” contains the same interrogative word, but the two
    questions request different information.  Only an exact nearby re-take may
    justify deleting a complete question; incomplete starts such as
    “是不是有一个企业 / 是不是也有一个企业微信按钮” remain eligible.
    """
    source = re.sub(r"[\s，。！？、,.!?]", "", str(item.get("source_text") or ""))
    if not source:
        return False
    complete = bool(
        re.search(r"(?:谁|什么|为什么|怎么|多少|哪里|哪一个|吗|么)$", source)
        or re.search(r"(?:是不是|有没有|能不能|会不会|要不要|该不该|可不可以).{2,}$", source)
        and source.endswith(("不起来", "可以", "能", "会", "要", "行", "对", "好"))
    )
    if not complete:
        return False
    comparison = item.get("comparison_span") if isinstance(item.get("comparison_span"), dict) else {}
    retained = re.sub(
        r"[\s，。！？、,.!?]",
        "",
        str(comparison.get("source_text") or item.get("preferred_take") or ""),
    )
    return retained != source


def deletion_removes_unique_instruction_frame(item: dict[str, Any]) -> bool:
    """Protect ordering/action operators such as “先定位” from paraphrase deletion."""
    source = re.sub(r"[\s，。！？、,.!?]", "", str(item.get("source_text") or ""))
    if not re.match(
        r"^(?:先|再|然后|接着|首先|其次|最后)(?:定位|找到|搭建|发布|点击|点|审核|选择|打开|进入|添加|联系|扫码|挂载|上传|配置|设置)",
        source,
    ):
        return False
    comparison = item.get("comparison_span") if isinstance(item.get("comparison_span"), dict) else {}
    retained = re.sub(
        r"[\s，。！？、,.!?]",
        "",
        str(comparison.get("source_text") or item.get("preferred_take") or ""),
    )
    return source not in retained


def compile_semantic_decisions(
    tokens: list[dict[str, Any]],
    *,
    candidates: list[dict[str, Any]],
    corrections: list[dict[str, Any]],
    reviews: dict[str, dict[str, Any]],
    pro_reviews: dict[str, dict[str, Any]],
    business_terms: list[str],
) -> dict[str, Any]:
    verified_deletions: list[dict[str, Any]] = []
    verified_corrections: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    occupied: set[int] = set()

    def operation_priority(item: dict[str, Any]) -> tuple[float, ...]:
        """Choose the strongest reviewed span before resolving overlaps.

        Candidate discovery deliberately over-generates nested alternatives.
        Processing them in discovery order made a short stutter such as the
        first two characters occupy the range before an independently approved
        complete false start covering the same beginning.  Rank only for
        deterministic conflict resolution; all candidates remain visible in
        the audit result.
        """
        candidate_id = str(item.get("candidate_id") or "")
        final_review = pro_reviews.get(candidate_id) or reviews.get(candidate_id) or {}
        proof = final_review.get("proof") if isinstance(final_review.get("proof"), dict) else {}
        proof_ok = all((
            proof.get("failure_expression") is True,
            proof.get("same_syntactic_role") is True,
            proof.get("proposition_preserved") is True,
            proof.get("discourse_function_preserved") is True,
            proof.get("information_loss") is False,
            proof.get("edited_text_fluent") is True,
            proof.get("span_exact") is True,
        ))
        span_length = int(item.get("end_i", -1)) - int(item.get("start_i", 0)) + 1
        source = str(item.get("source") or "")
        is_restart_chain = source == "local_restart_chain_detector"
        is_structural_restart = source in {
            "local_restart_detector", "local_restart_chain_detector"
        }
        is_calibrated_span = source in {"pro_span_repair", "pro_bounded_span_choice"}
        is_literal_local_repeat = source == "local_repeat_detector"
        return (
            1.0 if str(final_review.get("verdict") or "") == "approve" else 0.0,
            1.0 if proof_ok else 0.0,
            1.0 if is_structural_restart else 0.0,
            1.0 if is_restart_chain else 0.0,
            1.0 if is_calibrated_span else 0.0,
            1.0 if is_literal_local_repeat else 0.0,
            float(span_length if (is_structural_restart or is_calibrated_span) else -span_length),
            float(final_review.get("confidence", 0) or 0),
            float(item.get("confidence", 0) or 0),
        )

    ordered_candidates = sorted(candidates, key=operation_priority, reverse=True)
    ordered_corrections = sorted(corrections, key=operation_priority, reverse=True)

    for item in [*ordered_candidates, *ordered_corrections]:
        candidate_id = item["candidate_id"]
        review = reviews.get(candidate_id) or {}
        pro = pro_reviews.get(candidate_id)
        review_rows.append({
            "candidate_id": candidate_id,
            "review": review,
            # Compatibility for existing AI-lab readers. The actual model is
            # recorded in result.models.review; this field is not necessarily
            # a Flash decision.
            "flash": review,
            "pro": pro,
        })
        final_review = pro or review
        verdict = str(final_review.get("verdict") or "uncertain")
        confidence = float(final_review.get("confidence", 0))
        operation = item["operation"]
        candidate_confidence = float(item.get("confidence", 0))
        range_indices = set(range(int(item["start_i"]), int(item["end_i"]) + 1))
        proof = final_review.get("proof") if isinstance(final_review.get("proof"), dict) else {}
        proof_ok = bool(
            proof.get("failure_expression") is True
            and proof.get("same_syntactic_role") is True
            and proof.get("proposition_preserved") is True
            and proof.get("discourse_function_preserved") is True
            and proof.get("information_loss") is False
            and proof.get("edited_text_fluent") is True
            and proof.get("span_exact") is True
        )

        if operation == "deletion":
            comparison = item.get("comparison_span") if isinstance(item.get("comparison_span"), dict) else {}
            locally_proven_repeat = (
                str(item.get("source") or "").startswith("local_")
                and str(comparison.get("source_text") or "") == str(item.get("source_text") or "")
            )
            retained_text_conflict = (
                deletion_contains_declared_retained_text(item, final_review)
                and not locally_proven_repeat
                and not _has_immediately_adjacent_identical_take(tokens, item)
            )
            deletion_type = str(item.get("type") or "")
            question_role_conflict = deletion_changes_question_to_statement(item)
            unique_question_conflict = deletion_removes_unique_complete_question(item)
            unique_instruction_conflict = deletion_removes_unique_instruction_frame(item)
            aabb_reduplication_conflict = deletion_splits_aabb_reduplication(tokens, item)
            flash_proof = review.get("proof") if isinstance(review.get("proof"), dict) else {}
            flash_proof_ok = bool(
                flash_proof.get("failure_expression") is True
                and flash_proof.get("same_syntactic_role") is True
                and flash_proof.get("proposition_preserved") is True
                and flash_proof.get("discourse_function_preserved") is True
                and flash_proof.get("information_loss") is False
                and flash_proof.get("edited_text_fluent") is True
                and flash_proof.get("span_exact") is True
            )
            strong_discovery_consensus = bool(
                candidate_confidence >= 0.75
                and review.get("verdict") == "approve"
                and float(review.get("confidence", 0) or 0) >= 0.95
                and flash_proof_ok
                and pro is not None
                and verdict == "approve"
                and confidence >= 0.95
                and proof_ok
            )
            # A single confident reviewer must not upgrade a weak guess. Two
            # independent reviewers may, but only above a 0.75 discovery floor
            # and with every lossless proof field satisfied. The final edited-
            # transcript audit remains a third gate.
            candidate_ok = (
                str(item.get("source") or "") == "local_repeat_detector"
                or candidate_confidence >= 0.85
                or strong_discovery_consensus
            ) and not bool(item.get("range_calibration_required"))
            review_threshold = 0.97 if deletion_type == "semantic_repeat" else 0.95
            if (
                str(item.get("source") or "") == "pro_bounded_span_choice"
                and float(item.get("calibration_confidence", 0) or 0) >= 0.99
                and str(review.get("verdict") or "") == "approve"
                and float(review.get("confidence", 0) or 0) >= 0.95
                and pro is not None
                and verdict == "approve"
                and confidence >= 0.90
                and proof_ok
            ):
                # Three separate decisions already agree on an immutable
                # program-enumerated subrange.  Admit it to the provisional
                # splice; the independent full edited-text audit below still
                # requires >=0.95 before it can leave this function.
                review_threshold = 0.90
            if item.get("risk_flags"):
                if pro is not None:
                    # Risk flags require an actual Pro decision; they do not
                    # also justify inventing a 0.98 confidence barrier. The
                    # published pipeline contract is independent review
                    # >=0.95 for false starts/exact repeats and >=0.97 for
                    # semantic repeats. A final cumulative transcript audit
                    # still guards interacting deletions.
                    review_threshold = max(review_threshold, 0.95)
                else:
                    # Without a Pro escalation, only locally proven narrow
                    # patterns may use the ordinary threshold.
                    calibrated_false_start = (
                        deletion_type == "false_start"
                        and str(item.get("source") or "") == "pro_span_repair"
                        and bool(item.get("parent_candidate_id"))
                    )
                    locally_verified_exact_repeat = (
                        deletion_type == "exact_repeat"
                        and str(item.get("source") or "") == "local_repeat_detector"
                        and bool(item.get("comparison_span"))
                    )
                    comparison_text = str((item.get("comparison_span") or {}).get("source_text") or "")
                    locally_verified_frame_restart = (
                        deletion_type == "false_start"
                        and str(item.get("source") or "") == "local_restart_detector"
                        and any(
                            frame in str(item.get("source_text") or "") and frame in comparison_text
                            for frame in QUESTION_FRAMES
                        )
                    )
                    review_threshold = max(
                        review_threshold,
                        0.95
                        if (
                            calibrated_false_start
                            or locally_verified_exact_repeat
                            or locally_verified_frame_restart
                        )
                        else 0.98,
                    )
            approved = (
                deletion_type in AUTO_DELETE_TYPES
                and verdict == "approve"
                and candidate_ok
                and confidence >= review_threshold
                and proof_ok
                and not retained_text_conflict
                and not question_role_conflict
                and not unique_question_conflict
                and not unique_instruction_conflict
                and not aabb_reduplication_conflict
                and not (range_indices & occupied)
            )
        else:
            retained_text_conflict = False
            audio = item.get("audio_evidence") or {}
            replacement_token_texts = _replacement_token_texts(item)
            evidence_ok = (
                _english_case_only(str(item.get("source_text") or ""), str(item.get("replacement") or ""))
                or (
                    _same_pronunciation(str(item.get("source_text") or ""), str(item.get("replacement") or ""))
                    and not item.get("risk_flags")
                )
                or audio.get("supports_replacement") is True
            )
            approved = (
                verdict == "approve"
                and confidence >= 0.95
                and evidence_ok
                and replacement_token_texts is not None
                and not (range_indices & occupied)
            )

        enriched = {**item, "independent_review": review, "pro_review": pro, "final_verdict": verdict}
        if operation == "correction" and replacement_token_texts is not None:
            enriched["replacement_token_texts"] = replacement_token_texts
        if approved:
            occupied.update(range_indices)
            enriched["verification"] = {
                "status": "verified",
                "candidate_confidence": candidate_confidence,
                "review_confidence": confidence,
                "method": "independent_lossless_review" if not pro else "pro_escalation_review",
            }
            if operation == "deletion":
                verified_deletions.append(enriched)
            else:
                verified_corrections.append(enriched)
        elif (
            verdict == "reject"
            or (operation == "deletion" and verdict == "approve" and not proof_ok)
            or (operation == "deletion" and retained_text_conflict)
            or (operation == "deletion" and question_role_conflict)
            or (operation == "deletion" and unique_question_conflict)
            or (operation == "deletion" and unique_instruction_conflict)
            or (operation == "deletion" and aabb_reduplication_conflict)
            or (operation == "correction" and replacement_token_texts is None)
        ):
            enriched["decision_status"] = "rejected"
            if operation == "correction" and replacement_token_texts is None:
                enriched["rejection_reason"] = "replacement_cannot_preserve_token_count"
            elif operation == "deletion" and retained_text_conflict:
                enriched["rejection_reason"] = "deletion_contains_declared_retained_text"
            elif operation == "deletion" and question_role_conflict:
                enriched["rejection_reason"] = "question_answer_discourse_role_conflict"
            elif operation == "deletion" and unique_question_conflict:
                enriched["rejection_reason"] = "unique_question_information_loss"
            elif operation == "deletion" and unique_instruction_conflict:
                enriched["rejection_reason"] = "unique_instruction_information_loss"
            elif operation == "deletion" and aabb_reduplication_conflict:
                enriched["rejection_reason"] = "aabb_lexical_reduplication"
            rejected.append(enriched)
        else:
            enriched["decision_status"] = "uncertain"
            uncertain.append(enriched)

    validation = validate_compiled_operations(tokens, verified_deletions, verified_corrections)
    # A deletion that is not proven is never executed, so retaining the
    # original audio is already the safe result. Only unresolved risky
    # corrections can leave a key displayed word in conflict with evidence.
    critical_uncertain = [
        row for row in uncertain
        if row.get("operation") == "correction" and row.get("risk_flags")
    ]
    quality_status = "needs_review" if critical_uncertain else ("safe_output" if uncertain else "passed")
    return {
        "candidates": candidates,
        "reviews": review_rows,
        "correction_candidates": corrections,
        "corrections": verified_corrections,
        "verified_deletions": verified_deletions,
        "delete_ranges": verified_deletions,
        "deletion_candidates": candidates,
        "rejected_operations": rejected,
        "uncertain_operations": uncertain,
        "validation": validation,
        "semantic_quality_status": quality_status,
        "uncertain_operation_count": len(uncertain),
        "critical_uncertain_count": len(critical_uncertain),
    }


def validate_compiled_operations(
    tokens: list[dict[str, Any]], deletions: list[dict[str, Any]], corrections: list[dict[str, Any]]
) -> dict[str, Any]:
    _validate_source_tokens(tokens)
    covered: set[int] = set()
    errors: list[str] = []
    for row in [*deletions, *corrections]:
        start, end = int(row["start_i"]), int(row["end_i"])
        indices = set(range(start, end + 1))
        if indices & covered:
            errors.append(f"操作范围重叠：{row.get('candidate_id')}")
        covered.update(indices)
        expected = "".join(str(token.get("text") or "") for token in tokens[start : end + 1])
        if expected != str(row.get("source_text") or ""):
            errors.append(f"原文不一致：{row.get('candidate_id')}")
        if row.get("operation") == "correction":
            replacement_parts = row.get("replacement_token_texts") or []
            if len(replacement_parts) != end - start + 1 or "".join(str(value) for value in replacement_parts) != str(row.get("replacement") or ""):
                errors.append(f"纠错 token 映射无效：{row.get('candidate_id')}")
    deleted = {index for row in deletions for index in range(int(row["start_i"]), int(row["end_i"]) + 1)}
    retained = [index for index in range(len(tokens)) if index not in deleted]
    return {
        "valid": not errors,
        "errors": errors,
        "token_coverage": 1.0 if len(deleted) + len(retained) == len(tokens) else 0.0,
        "deleted_token_count": len(deleted),
        "retained_token_count": len(retained),
    }


def risk_flags(
    source_text: str, replacement: str, business_terms: list[str], tokens: list[dict[str, Any]]
) -> list[str]:
    combined = source_text + replacement
    flags: list[str] = []
    if re.search(r"\d", combined):
        flags.append("digit")
    if any(word in combined for word in NEGATIONS):
        flags.append("negation")
    if any(term and (term in source_text or term in replacement) for term in business_terms):
        flags.append("business_term")
    confidences = [token.get("asr_confidence") for token in tokens if token.get("asr_confidence") is not None]
    if confidences and min(float(value) for value in confidences) < 0.75:
        flags.append("low_asr_confidence")
    return flags


def _normalize_operations(
    values: Any,
    tokens: list[dict[str, Any]],
    operation: str,
    business_terms: list[str],
    *,
    anchors: dict[str, dict[str, Any]] | None = None,
    allowed_range: tuple[int, int] | None = None,
    window_id: str = "",
    skip_invalid_operations: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(values, list):
        raise ValueError(f"{operation} 候选必须是数组")
    ids = [str(token.get("id") or "") for token in tokens]
    index_by_id = {token_id: index for index, token_id in enumerate(ids)}
    result: list[dict[str, Any]] = []
    for item_index, item in enumerate(values, start=1):
        try:
            row = _normalize_operation_item(
                item,
                item_index=item_index,
                tokens=tokens,
                operation=operation,
                business_terms=business_terms,
                anchors=anchors,
                allowed_range=allowed_range,
                window_id=window_id,
                index_by_id=index_by_id,
            )
        except (TypeError, ValueError):
            if skip_invalid_operations:
                continue
            raise
        if row is not None:
            result.append(row)
    result.sort(key=lambda row: (int(row["start_i"]), int(row["end_i"])))
    prefix = "c" if operation == "correction" else "d-ai"
    for index, row in enumerate(result, start=1):
        row["candidate_id"] = f"{prefix}{index:04d}"
    return result


def _normalize_operation_item(
    item: Any,
    *,
    item_index: int,
    tokens: list[dict[str, Any]],
    operation: str,
    business_terms: list[str],
    anchors: dict[str, dict[str, Any]] | None,
    allowed_range: tuple[int, int] | None,
    window_id: str,
    index_by_id: dict[str, int],
) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        raise ValueError(f"{operation}[{item_index}] 必须是对象")
    requested_text_raw = str(item.get("source_text") or "")
    # Anchors and pause tags are evidence markup injected by this application,
    # never spoken text. Removing only these exact syntactic forms preserves
    # strict verbatim matching for every real transcript character.
    requested_text = re.sub(r"<W\d+-A\d+>", "", requested_text_raw)
    requested_text = re.sub(r"\[\d+(?:\.\d+)?s\]", "", requested_text)
    if not requested_text:
        raise ValueError(f"{operation}[{item_index}] source_text 为空")
    anchor_id = str(item.get("anchor") or "")
    if anchor_id:
        if not anchors or anchor_id not in anchors:
            raise ValueError(f"{operation}[{item_index}] anchor 不存在：{anchor_id}")
        occurrence = int(item.get("occurrence") or 1)
        if occurrence < 1:
            raise ValueError(f"{operation}[{item_index}] occurrence 必须从 1 开始")
        anchor = anchors[anchor_id]
        range_start = int(allowed_range[0]) if allowed_range else 0
        search_end = int(allowed_range[1]) if allowed_range else len(tokens) - 1
        matches = _find_anchored_token_spans(
            tokens,
            requested_text,
            anchor_start=int(anchor["start_i"]),
            anchor_end=int(anchor["end_i"]),
            search_end=search_end,
        )
        if occurrence <= len(matches):
            start, end = matches[occurrence - 1]
        else:
            # Anchors are compact position hints. If the model chooses an
            # anchor crossed by the phrase, recover only by an exact verbatim
            # match inside the same window; never fuzzy-match or rewrite.
            global_matches = _find_anchored_token_spans(
                tokens,
                requested_text,
                anchor_start=range_start,
                anchor_end=search_end,
                search_end=search_end,
            )
            if not global_matches:
                raise ValueError(
                    f"{operation}[{item_index}] 在窗口内找不到逐字匹配：“{requested_text}”"
                )
            anchor_center = (int(anchor["start_i"]) + int(anchor["end_i"])) / 2
            start, end = min(
                global_matches,
                key=lambda span: (abs(span[0] - anchor_center), span[0]),
            )
    else:
        start_id = str(item.get("start_token_id") or "")
        end_id = str(item.get("end_token_id") or "")
        if start_id not in index_by_id or end_id not in index_by_id:
            raise ValueError(f"{operation}[{item_index}] 必须提供有效 anchor 或 token 范围")
        start, end = index_by_id[start_id], index_by_id[end_id]
        if end < start:
            raise ValueError(f"{operation}[{item_index}] 范围倒序")
    if allowed_range and not (int(allowed_range[0]) <= start <= end <= int(allowed_range[1])):
        raise ValueError(f"{operation}[{item_index}] 超出当前窗口")
    source_text = "".join(str(token.get("text") or "") for token in tokens[start : end + 1])
    if source_text != requested_text:
        raise ValueError(f"{operation}[{item_index}] source_text 与原文不一致，期望“{source_text}”")
    confidence = float(item.get("confidence", 0))
    if not 0 <= confidence <= 1:
        raise ValueError(f"{operation}[{item_index}] confidence 越界")
    deletion_type = str(item.get("type") or "") if operation == "deletion" else ""
    if operation == "deletion" and deletion_type not in AUTO_DELETE_TYPES:
        return None
    preferred_take = str(item.get("preferred_take") or "")
    retained_quotes = _declared_retained_quotes(preferred_take)
    if (
        operation == "deletion"
        and deletion_type in {"false_start", "semantic_repeat"}
        and any(retained in requested_text for retained in retained_quotes)
    ):
        raise ValueError(
            f"{operation}[{item_index}] source_text 与 preferred_take 自相矛盾：待删除文字被声明为保留版本"
        )
    row = _span_operation(
        tokens,
        start,
        end,
        operation=operation,
        source="deepseek_candidate",
        confidence=confidence,
        reason=str(item.get("reason") or ""),
        type=deletion_type if operation == "deletion" else None,
    )
    if operation == "correction":
        replacement = str(item.get("replacement") or "")
        if not replacement or replacement == source_text:
            return None
        row["replacement"] = replacement
    else:
        row["preferred_take"] = preferred_take
    if anchor_id:
        row["anchor"] = anchor_id
        row["occurrence"] = int(item.get("occurrence") or 1)
    if window_id:
        row["window_id"] = window_id
    if requested_text != requested_text_raw:
        row["source_text_normalization"] = "removed_evidence_markers"
    row["risk_flags"] = risk_flags(
        source_text,
        str(row.get("replacement") or ""),
        business_terms,
        tokens[start : end + 1],
    )
    return row


def _find_anchored_token_spans(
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


def _span_operation(tokens: list[dict[str, Any]], start: int, end: int, **values: Any) -> dict[str, Any]:
    row = {
        **values,
        "start_i": start,
        "end_i": end,
        "start_token_id": str(tokens[start].get("id") or ""),
        "end_token_id": str(tokens[end].get("id") or ""),
        "token_ids": [str(token.get("id") or "") for token in tokens[start : end + 1]],
        "source_text": "".join(str(token.get("text") or "") for token in tokens[start : end + 1]),
        "source_indices": [start, end],
    }
    if row.get("type") is None:
        row.pop("type", None)
    return row


def _call_json(
    base_url: str,
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    timeout: float,
    reasoning_effort: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not base_url or not api_key or not model:
        raise ValueError("DeepSeek语义编辑配置不完整")
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 8192,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))},
        ],
    }
    if "v4" in model.casefold():
        if reasoning_effort != "disabled":
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = reasoning_effort
        else:
            # DeepSeek V4 enables thinking by default. Omitting this field can
            # spend the entire completion budget on reasoning and leave an
            # empty `message.content`, which is especially likely for long
            # caption-planning windows.
            payload["thinking"] = {"type": "disabled"}
            payload["temperature"] = 0
    else:
        payload["temperature"] = 0
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=max(float(timeout), 30.0)) as response:
        body = json.loads(response.read().decode("utf-8"))
    raw = str(body["choices"][0].get("message", {}).get("content") or "")
    parsed = _parse_json(raw)
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    return parsed, {
        "model": model,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        },
        "raw_response": raw,
    }


def _call_json_with_retry(
    base_url: str,
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    timeout: float,
    reasoning_effort: str,
    validator: Callable[[dict[str, Any]], Any] | None = None,
    max_attempts: int = 2,
    retry_feedback_chars: int = 600,
) -> tuple[dict[str, Any], dict[str, Any]]:
    max_attempts = max(1, min(int(max_attempts), 4))
    retry_feedback_chars = max(200, min(int(retry_feedback_chars), 4000))
    errors: list[str] = []
    total_usage = _empty_usage()
    last_raw_response = ""
    for attempt in range(1, max_attempts + 1):
        try:
            parsed, trace = _call_json(
                base_url,
                api_key=api_key,
                model=model,
                system_prompt=(
                    system_prompt
                    if attempt == 1
                    else system_prompt
                    + "\n上次响应未通过结构校验："
                    + errors[-1][:retry_feedback_chars]
                    + "。修正列出的所有问题，重新返回完整 JSON。"
                ),
                user_payload=user_payload,
                timeout=timeout,
                reasoning_effort=reasoning_effort,
            )
            total_usage = _add_usage(total_usage, trace.get("usage") or {})
            last_raw_response = str(trace.get("raw_response") or "")
            if validator is not None:
                validator(parsed)
            trace["attempt_count"] = attempt
            trace["retry_errors"] = errors
            trace["usage"] = total_usage
            return parsed, trace
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            json.JSONDecodeError,
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.RemoteDisconnected,
        ) as exc:
            if isinstance(exc, urllib.error.HTTPError) and int(exc.code) in {400, 401, 402, 403, 404}:
                try:
                    response_detail = exc.read().decode("utf-8", errors="replace")[:800]
                except (AttributeError, OSError, ValueError):
                    response_detail = ""
                label = {
                    400: "请求参数被拒绝",
                    401: "API 密钥无效或未授权",
                    402: "账户余额或调用额度不足",
                    403: "当前账号无模型权限",
                    404: "模型或接口地址不存在",
                }.get(int(exc.code), "请求被拒绝")
                raise SemanticStageError(
                    f"DeepSeek API 外部依赖错误：HTTP {exc.code}，{label}"
                    + (f"；服务端详情={response_detail}" if response_detail else "")
                    + "；请修复配置或额度后重试",
                    attempt_count=attempt,
                    usage=total_usage,
                    raw_response=last_raw_response,
                    fatal=True,
                ) from exc
            errors.append(f"{exc.__class__.__name__}: {str(exc)[:retry_feedback_chars]}")
            if attempt < max_attempts and isinstance(
                exc,
                (urllib.error.URLError, TimeoutError, ConnectionError, http.client.RemoteDisconnected),
            ):
                time.sleep(0.5)
    raise SemanticStageError(
        f"DeepSeek {max_attempts} 次响应都未通过结构校验：" + "；".join(errors),
        attempt_count=max_attempts,
        usage=total_usage,
        raw_response=last_raw_response,
    )


def _parse_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("DeepSeek 必须返回 JSON 对象")
    return value


def _validate_source_tokens(tokens: list[dict[str, Any]]) -> None:
    if not tokens:
        raise ValueError("ASR token 为空")
    ids = [str(token.get("id") or "") for token in tokens]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("ASR token ID 必须非空且全片唯一")
    previous_end = -1.0
    for index, token in enumerate(tokens):
        start = float(token.get("start", 0) or 0)
        end = float(token.get("end", start) or start)
        if end < start or start + 0.2 < previous_end:
            raise ValueError(f"ASR token 时间顺序错误：{index}")
        previous_end = max(previous_end, end)


def _same_pronunciation(source: str, replacement: str) -> bool:
    if not source or not replacement or len(source) != len(replacement):
        return False
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return False
    return lazy_pinyin(source, style=Style.NORMAL, errors="default") == lazy_pinyin(
        replacement, style=Style.NORMAL, errors="default"
    )


def _replacement_token_texts(item: dict[str, Any]) -> list[str] | None:
    token_ids = [str(value) for value in item.get("token_ids", []) if str(value)]
    replacement = str(item.get("replacement") or "")
    if not token_ids or not replacement:
        return None
    if len(token_ids) == 1:
        return [replacement]
    if len(replacement) == len(token_ids):
        return list(replacement)
    return None


def _english_case_only(source: str, replacement: str) -> bool:
    return bool(source) and source.casefold() == replacement.casefold() and source != replacement


def _clean_terms(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        term = " ".join(str(value).strip().split())
        if term and term not in seen:
            seen.add(term)
            result.append(term)
    return result[:5000]


def _punctuation_only(text: str) -> bool:
    return not any(char.isalnum() or "\u4e00" <= char <= "\u9fff" for char in text)


def _batched(values: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    if size <= 0:
        raise ValueError("batch size 必须大于 0")
    return [values[index : index + size] for index in range(0, len(values), size)]


def _uncertain_review(candidate_id: str, reason: str) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "verdict": "uncertain",
        "confidence": 0.0,
        "reason": reason,
        "preferred_take": "保留原话",
        "proof": {},
    }


def _empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _add_usage(left: dict[str, int], right: dict[str, Any]) -> dict[str, int]:
    return {key: int(left.get(key, 0)) + int(right.get(key, 0) or 0) for key in _empty_usage()}
