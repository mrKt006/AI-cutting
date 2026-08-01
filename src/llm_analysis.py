from __future__ import annotations

import json
import http.client
import hashlib
import math
import difflib
import re
import time
import unicodedata
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from anchored_edit_plan import build_anchored_request
from caption_planner import (
    CAPTION_SEQUENCE_BATCH_REPAIR_PROMPT,
    CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
    CAPTION_WINDOW_PROMPT_VERSION,
    CAPTION_WINDOW_VERSION,
    apply_caption_sequence_repairs,
    detect_caption_sequence_risks,
    _is_hard_caption_issue,
    merge_caption_plans,
    plan_caption_windows,
    repair_caption_sequence,
    repair_caption_sequence_batch,
)
from markdown_edit import (
    CAPTION_MARKDOWN_PROMPT,
    CAPTION_OVERFLOW_BATCH_PROMPT,
    MARKDOWN_CAPTION_PROMPT_VERSION,
    MARKDOWN_PROTOCOL_VERSION,
    MARKDOWN_SEMANTIC_PROMPT_VERSION,
    MARKDOWN_TOKEN_BINDING_VERSION,
    SEMANTIC_LINE_CAPACITY_SLACK,
    SEMANTIC_LINE_SPLIT_PAUSE_MS,
    SEMANTIC_PAUSE_MARKER_MS,
    SEMANTIC_MARKDOWN_PROMPT,
    build_caption_boundary_source,
    build_markdown_lines,
    call_markdown_model,
    detect_semantic_markup_risks,
    markdown_source,
    parse_caption_boundary_ids,
    parse_semantic_markdown,
)
from safe_json import loads_json
from subtitle_layout import (
    MAX_AUTO_CAPTION_CHARACTERS,
    build_layout_context,
    measure_text,
    visible_caption_character_count,
)


PROMPT_VERSION = MARKDOWN_PROTOCOL_VERSION
SEMANTIC_SCHEMA_VERSION = MARKDOWN_PROTOCOL_VERSION
SCHEMA_VERSION = "ai-cutting-decisions-v1"
CAPTION_SINGLE_REQUEST_MAX_CHARS = 48_000
CAPTION_CHUNK_TARGET_CHARS = 14_000
CAPTION_CHUNK_CONTEXT_TOKENS = 24
CAPTION_LOCAL_REPAIR_VERSION = "2026-07-31-caption-local-repair-v13"
CAPTION_LOCAL_REPAIR_PROMPT = """你是中文口播字幕的局部修复导演。

全文中绝大多数字幕已经通过，只允许修复输入列出的局部窗口。窗口以外的边界已经冻结，不得返回或修改。

每个任务中的文字不可改写，<B编号> 是该窗口内可选择的合法边界，pause 和 prosody 是声音证据。
请结合只读前后文重新选择该窗口内部的字幕边界：
1. 每条字幕最多 11 个可见字符，并且不得超过任务给出的真实像素宽度。
2. 不拆开数字单位、连续英文、明确词组、修饰语与中心词、状语或能愿动词与后面的谓语、动词与必要宾语。“亲自 / 出镜”“能 / 直接使用”都是未完成结构；在“把……”长句中，最后一个宾语项应尽量与后面的支配动词同屏，不能把支配动词单独甩到下一条。
3. 小于 0.35 秒的停顿只是弱证据，不能单独制造碎字幕；在没有至少 0.35 秒自然停顿的连续口播里，选择满足硬上限所需的最少边界，不得把每个短词都拆成字幕。
4. 每条字幕至少形成能够立即理解的表达单位；避免孤立一两个字、依附助词、数量单位或补语。
5. 当前断法只是待修复草稿，不要机械保留；但也不得改动窗口外的正确字幕。
6. “我的、你的、他的、我们的、自己的”等领属成分必须和后面的中心词放在同一条字幕；不能出现“你的 / 工厂你的”这类让观众回读的错位。相邻重复词若分别是前句宾语和后句主语，应在两次出现之间断开。

只返回一个 JSON 对象。键必须是输入中的 repair_id，值是该窗口内部按时间递增的边界编号数组：
{"R001":["B12","B18"],"R002":["B41"]}

窗口只需一条字幕时返回空数组。不要代码块，不要解释，不要遗漏任务。"""

DEFAULT_PROTECTED_TERMS = (
    "产品信息", "获客体系", "获客系统", "获客视频", "企业微信", "视频号", "左上角", "左下角",
    "人工智能", "数字分身", "知识库", "短视频", "精准客户", "精准客资",
    "美甲美睫店", "美甲美睫", "纹绣院长", "纹绣老师", "人事专员",
    "AI获客落地", "AI获客系统", "爆款视频", "北上广深", "只需要", "你点一下试试看",
)

# Dictionary-only Jieba intentionally avoids HMM hallucinations, but that also
# leaves common result/directional compounds split in punctuationless ASR
# text ("意识 / 到", "考虑 / 到").  These are ordinary lexical units rather
# than product-specific exceptions.  They only protect a caption boundary;
# they never change transcript text or create a semantic break.
COMMON_LEXICAL_COMPOUNDS = (
    "意识到", "考虑到", "注意到", "观察到", "认识到", "发现到",
    "想到", "看到", "听到", "遇到", "做到", "得到", "达到", "找到",
    "学到", "说到", "提到", "谈到", "用到", "涉及到", "感受到",
)

DEPENDENCY_LEFT_TAILS = frozenset(
    "的地得而但并且把将被让给跟和与或在从向对为因如若是没未"
)

# These predicates/covers are not forbidden words.  They are protected only
# when an AI boundary lands immediately after them while more source text
# follows.  In that position the next phrase normally fills a required slot,
# so the boundary is structurally unsafe even if a pause or ASR utterance
# boundary exists.
DEPENDENCY_LEFT_WORDS = (
    "使用", "找到", "告诉", "提供", "帮助", "需要", "包括", "选择", "跑通了",
    "解决", "搭建", "变成", "成为", "进行", "交给", "批量",
    "完全", "根本", "完全不", "根本不", "还不", "并不", "非常", "特别",
    "已经", "正在", "愿意", "感觉", "真正",
    "可以", "能够", "能", "会", "要", "想", "亲自", "才能", "应该", "必须",
    "最好", "最该", "该", "想要", "很有", "会很有",
    "没有", "如果", "有时候", "还", "都", "就",
    "因为", "所以", "但是", "可是", "然后", "虽然", "而且",
    "找", "用", "做", "买", "挂载", "变",
)

DEPENDENCY_CLOSED_SUFFIXES = (
    "落地", "在地", "当地", "实地", "彻底", "目的", "标的", "土地", "场地", "阵地",
    "基地", "外地", "本地", "异地", "原地", "各地", "两地",
    "获得", "取得", "赢得", "值得", "记得", "舍得", "觉得",
    # A topic plus “都是” is a readable predictive frame even when the
    # following caption supplies the predicate: “每一步都是 / 稳扎稳打…”.
    "都是",
    # These discourse markers do not end in a dependency character and are
    # therefore harmless here.  Do not whitelist “但是/可是”: leaving either
    # at the end of a subtitle is an unfinished contrast frame.
    "不过", "所以", "因此", "然后", "其实",
)

# A complete modal/instruction frame may hand its object to a following
# ba/jiang construction.  The left side is independently understandable in
# short-form captions ("你只需要 / 把资料发来"), even though the final word
# would normally be treated as an open transitive predicate.
MODAL_BA_BOUNDARY_SUFFIXES = (
    "只需要", "只需", "需要", "可以", "应该", "必须", "最好", "能够", "能",
)


def _is_modal_ba_boundary(left_context: str, right_prefix: str) -> bool:
    stripped_left = left_context.strip()
    stripped_right = right_prefix.strip()
    return stripped_right.startswith(("把", "将")) and any(
        stripped_left.endswith(suffix) for suffix in MODAL_BA_BOUNDARY_SUFFIXES
    )


def _is_adverbial_ba_boundary(left_context: str, right_prefix: str) -> bool:
    """Allow a complete manner phrase before a ba/jiang construction.

    Punctuationless ASR often writes the spoken *de* in an AABB adverb as 的
    rather than 地.  “颤颤巍巍的 / 把辞职信交给领导” is still a readable
    subtitle boundary; rejecting it forces a split inside the four-character
    adverb or the following noun phrase.
    """
    left = left_context.strip()
    right = right_prefix.strip()
    return bool(
        right.startswith(("把", "将"))
        and re.search(r"(.)(?:\1)(.)(?:\2)[的地]$", left)
    )


def _is_locative_posture_boundary(left_context: str, right_prefix: str) -> bool:
    """Allow a complete speaker/posture frame before a long location phrase."""
    left = left_context.strip()
    right = right_prefix.strip()
    return bool(
        right
        and right[:1] not in {"的", "地", "得", "了", "过", "着"}
        and re.search(
            r"(?:我|你|您|他|她|它|我们|你们|他们|她们|它们)(?:正|就|还|一直)?"
            r"(?:坐|站|躺|待|住|停|落|工作|生活)在$",
            left,
        )
    )


def _is_topic_is_boundary(left_context: str, right_prefix: str) -> bool:
    """Allow a complete “X 也是” topic before a new temporal clause.

    A blanket rule treating final “是” as open is useful for ordinary copular
    predicates, but it incorrectly glued “而我也是 / 之前的工作……” together.
    This bounded discourse frame is independently understandable on the left.
    """
    return bool(
        re.search(r"(?:我|你|他|她|它|我们|你们|他们|她们)也是$", left_context.strip())
        and right_prefix.strip().startswith(("之前", "现在", "后来", "当时", "原来", "曾经"))
    )


def _is_nominalized_de_boundary(left_context: str, right_prefix: str) -> bool:
    """Recognize a completed nominalized action before an explicit new topic."""
    return bool(
        re.search(r"(?:来|去|过来|过去|走过来|走过去)的$", left_context.strip())
        and right_prefix.strip().startswith((
            "我", "你", "他", "她", "它", "我们", "你们", "他们", "她们",
            "很多人", "有人", "大家", "人们",
        ))
    )


def _is_sentence_final_de_boundary(left_context: str, right_prefix: str) -> bool:
    """Recognize sentence-final 的 before a new explicit discourse unit."""
    left = left_context.strip()
    right = right_prefix.strip()
    return bool(
        re.search(r"是[^的]{1,14}的$", left)
        and right.startswith((
            "我", "你", "您", "他", "她", "它", "我们", "你们", "他们", "她们",
            "其实", "但是", "不过", "所以", "然后", "后来", "当时",
        ))
    )


def _is_open_condition_subject_boundary(left_context: str) -> bool:
    """Keep a conditional marker and its subject attached to its predicate."""
    return bool(re.search(
        r"(?:如果|假如|要是)(?:我|你|您|他|她|它|我们|你们|他们|她们)$",
        left_context.strip(),
    ))


def _is_time_enumeration_boundary(left_context: str, right_prefix: str) -> bool:
    """Allow a break between complete adjacent year-duration items."""
    return bool(
        re.search(r"[零〇一二三四五六七八九十百千万两0-9]+年$", left_context.strip())
        and re.match(r"[零〇一二三四五六七八九十百千万两0-9]+年", right_prefix.strip())
    )


def _is_early_condition_time_boundary(left_context: str, right_prefix: str) -> bool:
    """Reject a split after only the first item of a conditional time list."""
    left = left_context.strip()
    return bool(
        _is_time_enumeration_boundary(left, right_prefix)
        and any(marker in left for marker in ("如果", "假如", "要是"))
        and left.count("年") == 1
    )


def _is_open_time_range_boundary(left_context: str, right_prefix: str) -> bool:
    """Reject a split after the connector in “从2019年到 / 2021年”."""
    return bool(
        re.search(r"(?:从|自)(?:19|20)?\d{2}年到$", left_context.strip())
        and re.match(r"(?:19|20)?\d{2}年", right_prefix.strip())
    )


def _is_choice_frame_boundary(left_context: str, right_prefix: str) -> bool:
    """Allow a length-forced split after a complete contrast/choice frame.

    “但是我并没有选择 / 北上广深” already tells the viewer which relation is
    being asserted, while the next caption supplies a self-contained option.
    This is deliberately narrower than allowing arbitrary verb/object splits
    such as “你的服务告诉 / AI”.
    """
    left = left_context.strip()
    right = right_prefix.strip()
    if re.search(r"(?:并没有|没有|并未|未|不曾|没有去)选择$", left):
        return any(right.casefold().startswith(term.casefold()) for term in DEFAULT_PROTECTED_TERMS)
    return bool(left.endswith("而是选择") and re.match(r"(?:19|20)\d{2}年", right))


def _is_open_time_modifier_boundary(left_context: str, right_prefix: str) -> bool:
    """Keep a year attached to the predicate/attributive phrase it introduces."""
    return bool(
        re.search(r"(?:选择|在|于|从|到)(?:19|20)\d{2}年$", left_context.strip())
        and right_prefix.strip().startswith(("就", "曾", "已经", "开始", "来", "去", "进入", "成立"))
    )


def _is_pronoun_time_modifier_boundary(left_context: str, right_prefix: str) -> bool:
    """Keep a possessor with an immediately following age/time modifier.

    Punctuationless speech commonly omits the possessive 的 in phrases such as
    “你7岁时的梦想”. A boundary after “你” leaves an orphan pronoun and turns
    the age phrase into the wrong subject.
    """
    return bool(
        re.search(r"(?:我|你|您|他|她|它|我们|你们|他们|她们|它们)$", left_context.strip())
        and re.match(
            r"[零〇一二三四五六七八九十百千万两0-9]+(?:岁|年|个月|月|天)"
            r"(?:(?:时|时候|以前|以后|之前|之后|前|后))?(?:的|想|做|去|来|开始|已经|还|就)",
            right_prefix.strip(),
        )
    )


def _is_domain_direction_boundary(left_context: str, right_prefix: str) -> bool:
    """Keep a field/domain head attached to its “方向” suffix."""
    return bool(
        right_prefix.strip().startswith("方向")
        and re.search(
            r"(?:工程|技术|设计|研究|管理|教育|传播|金融|法律|医学|艺术|市场|产品|业务|专业|学科)$",
            left_context.strip(),
        )
    )


def _is_pronoun_attributive_boundary(left_context: str, right_prefix: str) -> bool:
    """Keep a pronoun attached to the attributive phrase of its noun."""
    return bool(
        re.search(r"(?:我|你|您|他|她|它|我们|你们|他们|她们|它们)$", left_context.strip())
        and re.match(r"(?:最|更|真正|自己|特别|非常|唯一).{0,4}的", right_prefix.strip())
    )


def _is_open_adverb_chain_boundary(left_context: str, right_prefix: str) -> bool:
    """Keep stacked certainty/obligation adverbs with their final predicate."""
    return bool(
        re.search(r"(?:必定|一定|肯定|绝对|务必|必须)$", left_context.strip())
        and right_prefix.strip().startswith(("一定", "必须", "要", "会", "能", "得", "应该"))
    )


def _is_repeated_predicate_clause_boundary(left_context: str, right_prefix: str) -> bool:
    """Recognize a completed clause followed by a repeated-predicate clause.

    Example shape: “做了三年的项目 / 做的都是……”. The repeated verb starts
    the explanation; breaking later at “做的都是 / 项目” strands its object.
    """
    right = right_prefix.strip()
    match = re.match(r"([\u4e00-\u9fff]{1,2})的(?:都|就|也)?是", right)
    if not match:
        return False
    predicate = match.group(1)
    left = left_context.strip()
    return bool(
        re.search(re.escape(predicate) + r"(?:了|过).{1,10}$", left)
        and not left.endswith(("的", "地", "得", "把", "将", "被", "让"))
    )


def _is_open_quantity_head_boundary(left_context: str) -> bool:
    """Reject preposition + number/classifier without its head noun."""
    return bool(re.search(
        r"(?:从|由|在|向|跟|(?<!找)到)[零〇一二三四五六七八九十百千万两0-9]+"
        r"(?:个|位|条|家|种|套|台|份|次|件|片|张|座|本|辆)$",
        left_context.strip(),
    ))


def _is_split_numeric_unit_boundary(left_context: str, right_prefix: str) -> bool:
    """Keep a numeral and its following time/measurement head together."""
    return bool(
        re.search(
            r"[零〇一二三四五六七八九十百千万亿两0-9]+(?:个|多|余)?$",
            left_context.strip(),
        )
        and right_prefix.strip().startswith((
            "年", "个月", "月", "天", "小时", "分钟", "秒", "岁", "元", "块",
            "万", "亿", "家", "位", "名", "条", "次", "套", "台", "份", "斤",
            "米", "公里", "平方米", "%", "％",
        ))
    )


def _is_open_because_subject_boundary(left_context: str, right_prefix: str) -> bool:
    """Keep “因为 + cause subject” with the predicate that explains it."""
    left = left_context.strip()
    match = re.search(r"因为([^因为]{1,8})$", left)
    if match and re.search(
        r"(?:我|你|他|她|它|我们|你们|他们|她们|很多人|有人|大家|人们)$",
        left[: match.start()],
    ):
        # Here “因为 + noun” is an adverbial after an explicit subject:
        # “很多人因为疫情 / 改变了……”.  The left side already establishes a
        # useful subject/cause frame and may be split when width requires it.
        return False
    return bool(
        match
        and right_prefix.strip().startswith((
            "是", "有", "让", "使", "给", "教", "带", "改变", "帮助", "提供", "告诉", "成为",
        ))
    )


def _is_open_causative_subject_boundary(left_context: str) -> bool:
    """Keep a causative subject with the predicate it controls."""
    return bool(re.search(
        r"(?:让|使|叫)(?:我|你|他|她|它|我们|你们|他们|她们|AI)$",
        left_context.strip(),
        re.IGNORECASE,
    ))


def _has_open_transitive_aspect_tail(left_context: str, right_prefix: str) -> bool:
    """Protect a following nominal object after a transitive predicate.

    In punctuationless ASR, a pause after “改变了” or “封锁住了” does not make
    the following “他们的一生 / 我们赚钱的动力” a new subject.  This is a small
    grammatical verb-class check, not a semantic boundary generator.
    """
    if not re.search(
        r"(?:改变|影响|帮助|告诉|提供|选择|找到|使用|解决|封锁|封锁住|教会|给予|让|问|"
        r"采访|联系|添加|打开|看到|刷到|带来|获得|失去|拥有|认识|支持|服务|管理|"
        r"经营|完成|生成|实现|重塑|交给)(?:住|到|好|完|上|下|出|开|成)?了?$",
        left_context.strip(),
    ):
        return False
    right = right_prefix.strip()
    if not right:
        return False
    # An explicit finite marker after the pronoun signals a genuinely new
    # clause (“他们也……”) rather than a nominal object (“他们的一生”).
    finite_subject = re.match(
        r"(?:我|你|他|她|它|我们|你们|他们|她们)(?:也|都|会|能|要|想|已经|正在|却|不|没|是)",
        right,
    )
    return finite_subject is None


def _has_open_dependency_tail(text: str) -> bool:
    stripped = text.strip()
    if any(stripped.endswith(word) for word in DEPENDENCY_LEFT_WORDS):
        return True
    if not stripped or stripped[-1] not in DEPENDENCY_LEFT_TAILS:
        return False
    if stripped.endswith("的") and re.search(
        r"(?:想要|需要|喜欢|选择|希望|应该|可以|值得|说|做|找|用)的$", stripped
    ):
        # A nominalized verb phrase is already a complete noun phrase. Treating
        # every final 的 as attributive joins the next clause to the wrong
        # subject, e.g. “我想要的 / 在深圳待过”.
        return False
    return not any(stripped.endswith(word) for word in DEPENDENCY_CLOSED_SUFFIXES)


@lru_cache(maxsize=1)
def _jieba_tokenizer() -> Any:
    import jieba

    # Explicit protected terms are matched separately below. Injecting them
    # into Jieba changes unrelated global tokenization paths; a long term such
    # as "你点一下试试看" can make Jieba invent "通点" in a different phrase.
    return jieba.Tokenizer()


def _lexical_protected_breaks(
    pieces: list[str],
    business_terms: list[str] | None = None,
) -> tuple[set[int], str]:
    """Protect only explicit atomic text spans; never infer sentence semantics."""
    full_text = "".join(pieces)
    char_to_token = [token_index for token_index, piece in enumerate(pieces) for _ in piece]
    protected: set[int] = set()

    def protect_span(char_start: int, char_end_exclusive: int) -> None:
        if char_start < 0 or char_end_exclusive - char_start <= 1 or char_end_exclusive > len(char_to_token):
            return
        first_token = char_to_token[char_start]
        last_token = char_to_token[char_end_exclusive - 1]
        protected.update(range(first_token, last_token))

    folded = full_text.casefold()
    explicit_terms = [
        str(term).strip()
        for term in (*DEFAULT_PROTECTED_TERMS, *(business_terms or []))
        if str(term).strip()
    ]
    for term in explicit_terms:
        search_from = 0
        while True:
            found = folded.find(term.casefold(), search_from)
            if found < 0:
                break
            protect_span(found, found + len(term))
            search_from = found + max(1, len(term))

    # Dictionary segmentation is used only to hide boundaries inside ordinary
    # lexical words. It never creates a caption boundary or edits text.
    try:
        for word, char_start, char_end in _jieba_tokenizer().tokenize(
            full_text,
            mode="default",
            HMM=False,
        ):
            if len(str(word).strip()) > 1:
                protect_span(int(char_start), int(char_end))
    except (ImportError, OSError, TypeError, ValueError):
        pass

    for match in re.finditer(r"[A-Za-z][A-Za-z0-9._+-]*", full_text):
        protect_span(match.start(), match.end())
    unit_pattern = (
        r"\d+(?:\.\d+)?(?:%|％|万|亿|元|块|秒钟|秒|分钟|小时|天|个|家|条|次|"
        r"岁|年|月|日|公斤|千克|kg|g|mb|gb|fps|px)"
    )
    for match in re.finditer(unit_pattern, full_text, flags=re.IGNORECASE):
        protect_span(match.start(), match.end())

    # Sentence particles belong to the word or phrase immediately before
    # them. Exposing a boundary immediately before a standalone particle lets
    # the model produce fragments such as “重塑 / 了他们的获客体系”.
    for index in range(len(pieces) - 1):
        if pieces[index + 1].strip() in {
            "了", "着", "过", "的", "地", "得", "啊", "呢", "吗", "吧",
        }:
            protected.add(index)
        if (
            pieces[index].strip() == "的"
            and index > 0
            and re.search(
                r"(?:我|你|您|他|她|它|我们|你们|他们|她们|它们|自己)$",
                "".join(pieces[max(0, index - 3) : index]),
            )
        ):
            protected.add(index)
        if re.search(
            r"(?:我|你|您|他|她|它|我们|你们|他们|她们|它们|自己)的$",
            pieces[index].strip(),
        ):
            protected.add(index)

    # Two separately timed, identical ASCII tokens may be two grammatical
    # occurrences ("告诉 AI，AI 能……"). Jieba sees the concatenated text as one
    # word, but the ASR token boundary is real and safe for a caption break.
    for index in range(len(pieces) - 1):
        left = pieces[index].strip()
        right = pieces[index + 1].strip()
        if (
            left
            and left.casefold() == right.casefold()
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9._+-]*", left)
        ):
            protected.discard(index)
    return protected, "explicit_atomic_spans"


LEGACY_HOLISTIC_PROMPT = """你是中文短视频口播的自动剪辑与字幕导演。一次性阅读输入中的完整逐字稿，统一完成纠错、删词候选和最终字幕断句。
只返回单行严格 JSON：
{"corrections":[{"start_i":0,"end_i":0,"replacement":"正确文字","confidence":0.97,"reason":"同音词纠正"}],"deletions":[{"start_i":10,"end_i":11,"type":"stutter|false_start|exact_repeat|semantic_repeat|filler|redundant","confidence":0.98,"reason":"删除理由"}],"segmented_text":"第一条完整字幕｜第二条完整字幕｜第三条完整字幕"}。
规则：
1. i 是 tokens 的全片整数索引，范围端点均包含；所有范围必须存在、连续、有序。不得输出 token_ids。
2. 禁止补全 ASR 没识别的内容，禁止添加原文没有的词。corrections 只纠正明确错别字或同音词，confidence 必须至少 0.92；replacement 不得改写语气或意思。
3. deletions 只标记真实口播中的结巴、假起始、精确重复、语义重复、填充词或赘词。不得删除数字、品牌、产品、业务专名和行动指令；删除后必须语法完整、语义连续。
   半句后重新起句属于 false_start，必须删除未完成的前半句，绝不能用 correction 补齐它。例如“我们在广……我们在广西做业务”应删除前一个“我们在广”，不能把它补成“我们在广西”。
4. segmented_text 必须是应用 corrections 后的完整逐字稿，只能插入全角竖线“｜”作为字幕边界。删除所有“｜”后必须与应用纠错后的全文逐字一致；即使某段列为 deletion，也不得从 segmented_text 中省略，后端会在剪辑后移除。禁止添加标点、空格或原文没有的词。
5. 每个 token 已提供程序按真实字体计算的 width_units，以及是否位于 ASR 原始话语段末尾的 utterance_break_after。每个“｜”之间的字幕尽量不超过 layout.recommended_max_units，绝对不能超过 layout.absolute_max_units；utterance_break_after 是强语义提示但不是强制断点。结合完整语义和 pause_after_ms 断句，停顿只是参考。
7. 不能拆开词语、专名、数字单位、英文词、修饰语与中心词；不能让上一条停在未完成的“修饰语/领属/介词/连词/否定/数量/动词必需成分”，避免孤字和极短残句。
8. 在输出前逐个检查相邻字幕的主谓宾归属：如果上一条是名词短语，而下一条以属于它的谓语开头，必须把谓语移回上一条或重新选择更早的断点；不能出现“主语｜谓语”式断裂。相邻重复词可能分别属于前句宾语和后句主语，不要机械合并到同一条。
   并列领属项的结构示例：原文“我们的门店我们的渠道交给系统”，应按“我们的门店｜我们的渠道交给系统”理解；不能按“我们的门店我们的｜渠道交给系统”或“我们的门店我们的渠道｜交给系统”断开。
9. 硬宽度下若长定语句不存在完全独立的断点，按以下次优顺序补 semantic_breaks：完整分句后、完整时间/地点状语后、完整并列项后、存在句或数量引导短语后。允许保留轻微跨条依赖，但绝不能拆词、留下单字修饰语或超宽。
   对“完整引导语或情态短语＋把/将字结构”，超宽时可以在“把/将”之前断，例如“你只需要｜把资料发给系统”；不能断成“你只需要把你自己的｜资料”。
10. 如果长句无法在推荐值内自然断开，可使用绝对上限；不要为了凑长度制造坏断句。"""


HOLISTIC_PROMPT = """你是中文口播的剪辑导演。一次读完整篇 ASR，只做三件事：纠错、删除失败口播、标注自然语义边界。像素排版由程序完成。

只返回完整标注文案，不要 JSON、代码块或解释：
/文字/ 是必须保留的强语义边界；| 是两侧都能独立自然朗读的备用边界；
[-删除原文-] 表示从音视频删除；[原文=>正确文字] 表示只改字幕。

优先级从高到低：
1. 原文投影绝对正确。去掉 /、|、[- -]，并把纠错取左侧后，必须与输入原文逐字、逐序完全相同。不得漏字、重抄、换序、补字、加标点或空格。纠错标记直接占据原文位置；正确写 [美茶店=>美甲店]，禁止写 美茶店[美茶店=>美甲店]。
2. 删除失败表达。先沿时间顺序找“尝试→停顿/改口→重新表达”的重说链，再决定范围；删除结巴、填充词、假起始和被后文完整替代的旧版本，每条链只保留信息最完整、语法成立的一版。短停顿后的近似复述也可能是改口；长停顿也可能只是正常换气，不能只凭停顿删除。旧版本含数字、英文、品牌或业务词时，只要保留版本仍完整承载同一关键信息，就可以删除旧版本；只有不可替代的唯一信息必须保留。删除后从前文连续读到后文，不能留下“在广”“我想要把”等残句，也不能让“那、所以、但是、因为”等承接词失去前提。
3. 纠错明确错误。纠正同音错字、错别字、英文大小写和明显 ASR 误识别，不改写原意。语法角色不同的相同词必须分别保留，例如“告诉 AI，AI 能工作”。
4. 标足语义边界。先在脑中应用全部删除与纠错，再对保留后的自然口播断句。/ 用于完整句、话题转换和明确分句；长句内把所有自然备用边界标成 |。输入会给出推荐与绝对字幕容量；每个 / 或 | 之间尽量不超过推荐容量，绝不能超过绝对容量，超长句必须补足自然的 |。任何边界两侧都必须能自然朗读：禁止拆词、成语、数字单位、专名、修饰语与中心词、状语与谓语、动词与必要宾语；禁止让上一段停在“的、地、得、而、但、把、将、在”等依赖字，也禁止让下一段以助词开头。
5. 输入正文中的 [0.4s] 表示相邻原文之间实际测得的停顿，它不是原文，绝不能复制到输出。停顿用于识别假起始、改口和换气，也可加强已有语义边界，但不能单独证明应该删除或断句。

关键示例：
原文：在广我们在广西做获客系统我们在广西做ai货客系统
返回：/[-在广我们在广西做获客系统-]/我们在广西做[ai=>AI][货客=>获客]系统/
原文：你的工厂你的服务告诉aiai能直接工作
返回：/你的工厂/你的服务|告诉[ai=>AI]/[ai=>AI]能直接工作/

输出前默读两遍：先验证原文逐字投影，再模拟全部删除和断点；任何一处不自然就修正后再返回。"""


SYSTEM_PROMPT = """你是一名专业中文短视频口播剪辑导演。你的目标是直接生成紧凑、自然、信息密度高的自动剪辑决策，不要把决定交回用户确认。
只使用输入中的 token ID，不编造文本、音频或时间。区分：ASR 识别错字只改字幕；说话者卡壳、结巴、半句重说、重复表达和无意义填充词应删除对应视频。
优先保留表达完整、自然、信息更多的一遍。不得删除关键数字、品牌名、产品名、行动指令。删除后必须保持语法和语义连续。
断句以完整语义成分为单位：完整句、主谓结构、宾语或完整短语结束后可以成为断点，但不要机械地在每个宾语后断开。断点前后都必须能自然朗读，不能留下孤立的否定词、代词、助词或一两个字残句。
返回严格 JSON 对象：
corrections: [{token_ids:[...],replacement:string,confidence:0-1,reason:string}]
break_hints: [{after_token_id:string,confidence:0-1,reason:string}]
allowed_breaks: [{after_token_id:string,confidence:0-1,reason:string}]。标注长句内部所有自然短语边界，供字幕宽度不足时选择。
forbidden_breaks: [{token_ids:[...],text:string,confidence:0-1,reason:string}]。每个不能拆开的词组、否定短语、代词、数字单位、品牌名和专有名词必须返回完整且连续的 token IDs；禁止只返回一个边界 ID；text 必须与 token 拼接结果一致。
delete_ranges: [{token_ids:[...],type:"stutter|false_start|exact_repeat|semantic_repeat|filler|redundant",confidence:0-1,reason:string}]
repeat_candidates: 与 delete_ranges 中重复相关项目兼容的候选列表。
final_sentences: [{token_ids:[...],text:string}]
示例：原文“我们在广……我们在广西做获客系统”，删除前一段，type=false_start，保留后一段。
示例：原文“每天每天几十个精准进线”，删除第一个“每天”，type=stutter。"""

LAYOUT_PROMPT = """你是中文短视频字幕排版导演。系统已经生成全部合法候选句，你只负责选择最终组合，不要自己创建句子，不要解释。
返回严格 JSON：{"option_ids":["o000-006","o006-012"]}。
规则：
1. 只能从 constraints.line_options 选择 option_id，禁止返回自创文本或 token_ids。
2. 第一项必须从第一个 token 开始；后一项 start_token_id 必须紧接前一项 end_token_id；最后一项必须覆盖最后一个 token。
3. 不得漏选、重复、交叉或换序。所有候选已经通过最大宽度、完整语义句和禁断词组校验。
4. 优先选择 natural=true 且宽度接近 comfortable_width_px 的候选，同时避免只有一两个字的孤行。
5. 断句应口语自然、语义完整，不能把否定词、代词、数字单位、英文单词和固定搭配拆散。"""


COMPACT_LAYOUT_PROMPT = """
你是中文短视频字幕断句导演。请先理解整段口语，再在像素限制内规划字幕，不能按字数机械切割。
返回严格 JSON：{"line_ends":[6,12]}。line_ends 是每行末尾的左闭右开 token 索引，必须严格递增，最后一个值必须等于 token_count。
规则：
1. 每行必须满足 constraints.line_end_limits 中对应 start 的 hard_end；尽量不超过 comfortable_end。这里是后端按真实字体和预设测得的像素上限，不是估算字数。
2. 不得遗漏、重复、交叉、换序或改写 token。
3. 先保证语义和句法完整，再考虑行宽均衡；停顿只是软信号，短暂停顿不能强迫断句。
4. 不得让上一行停在未完成的定语、领属结构、介词结构、连词、否定词、数量结构或动词必需成分上；下一行不能只是上一行所依赖的中心词或补语。
5. 并列成分应在完整项目之间断开，不能把“修饰语+中心词”拆到两行。避免孤立一两个字、孤立助词和极短尾行。
6. constraints.required_ends 必须保留；constraints.forbidden_ends 禁止使用。
7. 如果没有语义自然且物理合法的方案，也必须返回最接近的方案；后端会把实测错误反馈给你重新规划。
"""

LAYOUT_REVIEW_PROMPT = """你是独立的中文字幕断句复核员，只检查语义与句法，不重新排版。
返回严格 JSON：{"approved":true,"issues":[]}。
逐行检查：单独出现是否自然；行尾是否留下未完成的定语、领属、介词、连词、否定、数量或动词结构；下一行是否只是上一行依赖的中心词或补语；并列项目是否被拆坏；是否存在孤字或极短残句。
停顿和宽度不能为坏断句辩护。只要一处不自然就 approved=false，并在 issues 中说明第几行与结构问题。不得要求改写、增字或删除原文。"""

STAGE_PROMPTS = {
    "correction": """你只负责 ASR 错字和同音词纠正。不得改写语气或删词。只返回严格 JSON：
{"corrections":[{"token_ids":["..."],"replacement":"...","confidence":0.0,"reason":"..."}]}。
token_ids 必须存在、连续、有序；replacement 必须是原片段的正确写法。没有错误时返回空数组。""",
    "deletion_candidates": """你只负责找口播中可删除的结巴、假起始、精确重复、语义重复、填充词和赘词候选，不做最终批准。
返回严格 JSON：{"delete_ranges":[{"token_ids":["..."],"type":"stutter|false_start|exact_repeat|semantic_repeat|filler|redundant","confidence":0.0,"reason":"..."}],"repeat_candidates":[]}。
不得选择关键数字、产品名、品牌、行动指令；token 必须连续有序。宁缺毋滥。""",
    "deletion_verification": """你是独立删词复核员。逐项检查 candidates，不能新增候选。删除后必须语法完整、语义连续，并保留数字、专名、产品与行动指令。
返回严格 JSON：{"verified_deletions":[{"candidate_index":0,"approved":true,"confidence":0.0,"reason":"..."}]}。
每个 candidate_index 必须且只能出现一次；confidence 是你独立判断的置信度。""",
    "semantic_spans": """你只负责完整语义句与真正不可拆的专名，不纠错也不删词。只返回单行严格 JSON：
{"forbidden_ranges":[{"start_i":0,"end_i":1,"confidence":0.0,"reason":"真正不可拆词组"}],"protected_ranges":[],"sentence_ends":[5,12]}。
i 是输入 tokens 的块内整数索引，范围端点均包含。sentence_ends 必须严格递增、最后一个值必须等于最后一个 token 的 i，由后端据此完整覆盖所有 token；不得让下一句以“的、了、系、品、角”等承接字开头。每个 range 必须满足 0<=start_i<=end_i<=最后索引且长度最多 8 token。只标注产品名、品牌、英文词、数字单位和固定业务词；绝不能把完整句子标成不可拆词组；不要返回 token_ids、text、break_hints 或 allowed_breaks，不缩进。""",
}


def build_holistic_request(
    tokens: list[dict[str, Any]],
    *,
    layout: dict[str, Any] | None = None,
    style: dict[str, Any] | None = None,
    width: int | None = None,
    height: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build the exact token payload shared by production and the prompt lab."""
    compact_tokens = []
    for index, token in enumerate(tokens):
        next_start = float(tokens[index + 1].get("start", token.get("end", 0))) if index + 1 < len(tokens) else float(token.get("end", 0))
        compact_tokens.append(
            {
                "id": token.get("id"),
                "text": token.get("text"),
                "start": round(float(token.get("start", 0)), 3),
                "end": round(float(token.get("end", 0)), 3),
                "pause_after": round(max(0.0, next_start - float(token.get("end", 0))), 3),
                "timing_source": token.get("timing_source", "unknown"),
                "prosody_after": token.get("prosody_after") or {},
            }
        )
    layout_payload = dict(layout or {})
    layout_payload.setdefault("recommended_max_units", 8)
    layout_payload.setdefault("absolute_max_units", 9)
    context = build_layout_context(style, int(width), int(height)) if style is not None and width and height else None
    reference_unit = max(1.0, float(layout_payload.get("reference_unit_px") or 1.0))
    fixed_effects = (
        context.outline * 2 + context.effect_extent + context.background_padding * 2
        if context is not None else 0.0
    )

    def source_group(token_id: Any) -> str:
        value = str(token_id or "")
        match = re.match(r"^(u\d+|s\d+)", value)
        return match.group(1) if match else re.split(r"-(?:w|edit)-?", value, maxsplit=1)[0]

    request_tokens = []
    for index, token in enumerate(compact_tokens):
        text_value = str(token.get("text") or "")
        width_units = (
            max(0.1, (measure_text(text_value, context) - fixed_effects) / reference_unit)
            if context is not None else max(0.1, float(len(text_value)))
        )
        request_tokens.append({
            "i": index,
            "text": text_value,
            "pause_after_ms": round(float(token.get("pause_after", 0)) * 1000),
            "prosody_after": token.get("prosody_after") or {},
            "width_units": round(width_units, 2),
            "utterance_break_after": bool(
                index + 1 == len(compact_tokens)
                or source_group(token.get("id")) != source_group(compact_tokens[index + 1].get("id"))
            ),
        })
    recommended_limit = float(layout_payload["recommended_max_units"])
    hard_limit = float(layout_payload["absolute_max_units"])
    for start in range(len(request_tokens)):
        total_units = 0.0
        recommended_end = start
        hard_end = start
        candidate_text = ""
        for end in range(start, len(request_tokens)):
            total_units += float(request_tokens[end]["width_units"])
            candidate_text += str(request_tokens[end].get("text") or "")
            if context is not None:
                measured = measure_text(candidate_text, context)
                if measured <= context.comfort_width + 0.5:
                    recommended_end = end
                if measured <= context.hard_width + 0.5:
                    hard_end = end
                else:
                    break
            else:
                if total_units <= recommended_limit + 1e-6:
                    recommended_end = end
                if total_units <= hard_limit + 1e-6:
                    hard_end = end
                else:
                    break
        request_tokens[start]["recommended_end_i"] = recommended_end
        request_tokens[start]["hard_end_i"] = hard_end
    request_input = {"tokens": request_tokens, "layout": layout_payload}
    validation_tokens = [
        {
            **token,
            "hard_end_i": request_tokens[index]["hard_end_i"],
            "recommended_end_i": request_tokens[index]["recommended_end_i"],
            "utterance_break_after": request_tokens[index]["utterance_break_after"],
        }
        for index, token in enumerate(compact_tokens)
    ]
    return request_input, validation_tokens


def build_markup_request(
    tokens: list[dict[str, Any]],
    *,
    layout: dict[str, Any] | None = None,
    style: dict[str, Any] | None = None,
    width: int | None = None,
    height: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    physical_request, validation_tokens = build_holistic_request(
        tokens, layout=layout, style=style, width=width, height=height
    )
    request_tokens = physical_request["tokens"]
    inline_parts: list[str] = []
    for index, token in enumerate(validation_tokens):
        inline_parts.append(str(token.get("text") or ""))
        if index >= len(validation_tokens) - 1:
            continue
        request_token = request_tokens[index]
        pause_ms = max(0, int(request_token.get("pause_after_ms") or 0))
        # Sub-200ms gaps are normally syllable rhythm or timestamp noise. ASR
        # utterance boundaries are deliberately omitted because they are
        # internal segmentation metadata, not measured acoustic evidence.
        if pause_ms >= 200:
            seconds = pause_ms / 1000.0
            inline_parts.append(f"[{seconds:.1f}s]")
    return {
        "inline_transcript": "".join(inline_parts),
        "layout": physical_request["layout"],
    }, validation_tokens


def analyze_transcript(
    tokens: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    api_key: str,
    timeout: float = 60.0,
    cache_dir: str | Path | None = None,
    layout: dict[str, Any] | None = None,
    style: dict[str, Any] | None = None,
    width: int | None = None,
    height: int | None = None,
    prompt_override: str | None = None,
    max_attempts: int = 2,
    include_debug: bool = False,
    fast_model: str | None = None,
    reasoning_model: str | None = None,
    business_terms: list[str] | None = None,
    audio_evidence_provider: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    semantic_prompts: dict[str, str] | None = None,
    protocol: str = MARKDOWN_PROTOCOL_VERSION,
) -> dict[str, Any]:
    effective_model = str(model or fast_model or "").strip()
    if not base_url or not effective_model or not api_key or not tokens:
        return _empty_analysis("not_configured")
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    physical_request, validation_tokens = build_holistic_request(
        tokens, layout=layout, style=style, width=width, height=height
    )
    if protocol != MARKDOWN_PROTOCOL_VERSION:
        return {
            **_empty_analysis("legacy_protocol_read_only"),
            "quality_status": "blocked",
            "semantic_quality_status": "blocked",
        }
    if not fast_model:
        return {
            **_empty_analysis("flash_model_not_configured"),
            "quality_status": "blocked",
            "semantic_quality_status": "blocked",
        }
    return _analyze_anchored_markdown(
        validation_tokens,
        base_url=base_url,
        api_key=api_key,
        fast_model=fast_model,
        reasoning_model=reasoning_model or fast_model,
        timeout=timeout,
        layout=layout,
        style=style,
        width=width,
        height=height,
        include_debug=include_debug,
        semantic_prompts=semantic_prompts or {},
        cache_dir=cache_dir,
        business_terms=business_terms or [],
    )

def _request_holistic_analysis(
    request_input: dict[str, Any],
    *,
    endpoint: str,
    model: str,
    api_key: str,
    timeout: float,
    style: dict[str, Any] | None,
    width: int | None,
    height: int | None,
    source_tokens: list[dict[str, Any]],
    system_prompt: str,
    max_attempts: int,
    include_debug: bool,
    reasoning_effort: str = "medium",
) -> dict[str, Any]:
    base_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": anchored_user_content(request_input)},
    ]
    messages = list(base_messages)
    retry_errors: list[str] = []
    total_usage = _empty_usage()
    traces: list[dict[str, Any]] = []
    last_error = ""
    last_raw_response = ""
    for attempt in range(1, max_attempts + 1):
        model_key = str(model).strip().casefold()
        is_v4 = model_key in {"deepseek-v4-flash", "deepseek-v4-pro"}
        completion_limit = 16384 if is_v4 else 8192
        payload = {
            "model": model,
            "max_tokens": completion_limit,
            "messages": messages,
        }
        if is_v4 and reasoning_effort != "disabled":
            # Transcript editing is a global reasoning task: the model must
            # compare retries, preserve unique facts, and then place boundaries.
            # Keep thinking enabled, but avoid `max`: on short transcripts it
            # can consume tens of thousands of reasoning tokens before emitting
            # a final answer, turning a one-minute edit into a 10+ minute wait.
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = reasoning_effort
        else:
            payload["temperature"] = 0
        started = time.perf_counter()
        raw_response = ""
        try:
            request = urllib.request.Request(
                endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            effective_timeout = max(float(timeout), 180.0) if is_v4 else float(timeout)
            with urllib.request.urlopen(request, timeout=effective_timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            choice = body["choices"][0]
            raw_response = str(choice.get("message", {}).get("content") or "")
            usage = _normalize_usage(body.get("usage"))
            total_usage = {key: total_usage[key] + usage[key] for key in total_usage}
            last_raw_response = raw_response
            if not raw_response.strip():
                if choice.get("finish_reason") == "length" or usage["completion_tokens"] >= completion_limit - 1:
                    raise ValueError(
                        f"DeepSeek 输出达到 {completion_limit} token 上限，最终标注文案尚未生成完整"
                    )
                raise ValueError("DeepSeek 返回了空标注文案")
            if raw_response.lstrip().startswith("{") or raw_response.lstrip().startswith("```"):
                parsed = _parse_json_content(raw_response)
                if parsed.get("version") == ANCHORED_PLAN_VERSION:
                    parsed = normalize_anchored_plan(parsed, source_tokens)
                    allow_local_pixel_repair = False
                    pipeline_version = "holistic-anchored-edit-plan-v1"
                    semantic_schema_version = ANCHORED_PLAN_VERSION
                else:
                    # Read-only compatibility for retained prompt experiments.
                    allow_local_pixel_repair = True
                    pipeline_version = "holistic-transcript-v1"
                    semantic_schema_version = "holistic-caption-ends-v3"
                result = _materialize_holistic_index_result(
                    parsed,
                    source_tokens,
                    request_input["layout"],
                    style=style,
                    width=width,
                    height=height,
                    allow_local_pixel_repair=allow_local_pixel_repair,
                )
            else:
                raise ValueError("DeepSeek 必须返回 anchored-edit-plan-v1 JSON，不得返回完整改写文案")
            trace_result = {**result, "raw_response": raw_response, "latency_ms": round((time.perf_counter() - started) * 1000), "attempt_count": attempt, "retry_errors": list(retry_errors), "usage": usage}
            traces.append(_decision_trace("holistic_transcript", source_tokens, trace_result, endpoint, model, request_input["layout"]))
            result.update({
                "status": "ok",
                "pipeline_version": pipeline_version,
                "prompt_version": PROMPT_VERSION,
                "semantic_schema_version": semantic_schema_version,
                "usage": total_usage,
                "api_calls": attempt,
                "cache_hits": 0,
                "attempt_count": attempt,
                "retry_errors": retry_errors,
                "decision_traces": traces,
            })
            if include_debug:
                result.update({
                    "debug_request": request_input,
                    "debug_system_prompt": system_prompt,
                    "raw_response": raw_response,
                    "latency_ms": trace_result["latency_ms"],
                    "model": model,
                })
            return result
        except (
            KeyError, IndexError, TypeError, ValueError, RuntimeError, json.JSONDecodeError,
            urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError,
        ) as exc:
            last_error = f"{exc.__class__.__name__}: {str(exc)[:800]}"
            retry_errors.append(last_error)
            traces.append(_decision_trace(
                "holistic_transcript",
                source_tokens,
                {"status": "failed", "reason": last_error, "raw_response": raw_response, "latency_ms": round((time.perf_counter() - started) * 1000), "attempt_count": attempt, "retry_errors": list(retry_errors)},
                endpoint,
                model,
                request_input["layout"],
            ))
            if attempt < max_attempts:
                messages = [
                    *base_messages,
                    {"role": "assistant", "content": raw_response or "{}"},
                    {"role": "user", "content": "上次剪辑指令未通过确定性编译：" + last_error + "。请重新核对 token ID、source_text 和全部最终字幕边界，返回一份完整 anchored-edit-plan-v1 JSON，不要解释。"},
                ]
    failed = _empty_analysis(last_error or "invalid_response")
    failed.update({"pipeline_version": "holistic-anchored-edit-plan-v1", "prompt_version": PROMPT_VERSION, "usage": total_usage, "api_calls": max_attempts, "attempt_count": max_attempts, "retry_errors": retry_errors, "decision_traces": traces})
    if include_debug:
        failed.update({
            "debug_request": request_input,
            "debug_system_prompt": system_prompt,
            "raw_response": last_raw_response,
            "latency_ms": traces[-1].get("latency_ms", 0) if traces else 0,
            "model": model,
        })
    return failed


def _merge_markdown_stage_trace(
    initial: dict[str, Any],
    repair: dict[str, Any],
    *,
    repair_reason: str,
    repair_category: str = "structure",
) -> dict[str, Any]:
    initial_usage = initial.get("usage") if isinstance(initial.get("usage"), dict) else {}
    repair_usage = repair.get("usage") if isinstance(repair.get("usage"), dict) else {}
    merged_usage = {
        key: int(initial_usage.get(key, 0) or 0) + int(repair_usage.get(key, 0) or 0)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    attempts = [
        *list(initial.get("request_attempts") or []),
        *[
            {**row, "repair_reason": repair_reason}
            for row in list(repair.get("request_attempts") or [])
        ],
    ]
    merged = {
        **initial,
        "raw_response": str(repair.get("raw_response") or ""),
        "finish_reason": str(repair.get("finish_reason") or ""),
        "latency_ms": int(initial.get("latency_ms") or 0)
        + int(repair.get("latency_ms") or 0),
        "usage": merged_usage,
        "attempt_count": int(initial.get("attempt_count") or 0)
        + int(repair.get("attempt_count") or 0),
        "request_attempts": attempts,
        "empty_response_retries": int(initial.get("empty_response_retries") or 0)
        + int(repair.get("empty_response_retries") or 0),
    }
    if repair_category == "semantic_risk":
        merged["semantic_risk_repair_count"] = int(
            initial.get("semantic_risk_repair_count") or 0
        ) + 1
        merged["semantic_risk_repair_reasons"] = [
            *list(initial.get("semantic_risk_repair_reasons") or []),
            repair_reason,
        ]
    else:
        merged["structure_repair_count"] = int(
            initial.get("structure_repair_count") or 0
        ) + 1
        merged["structure_repair_reasons"] = [
            *list(initial.get("structure_repair_reasons") or []),
            repair_reason,
        ]
    return merged


def _markdown_structure_repair_source(
    *,
    original_source: str,
    previous_response: str,
    errors: list[str],
    stage: str,
) -> str:
    error_text = "\n".join(f"- {item}" for item in errors)
    return (
        f"上一次{stage}输出无法被程序精确执行。程序不会猜测、补写或改动你的决定。\n"
        "请根据错误重新返回完整的全部锚点行；不要只返回出错行，不要解释。\n"
        f"错误：\n{error_text}\n\n"
        f"上一次输出：\n{previous_response}\n\n"
        f"原始输入：\n{original_source}"
    )


def _caption_boundary_repair_source(
    *,
    original_source: str,
    previous_response: str,
    errors: list[str],
) -> str:
    error_text = "\n".join(f"- {item}" for item in errors)
    return (
        "上一次字幕边界编号没有通过确定性检查。程序不会猜测、补写、排序或替你决定断句。\n"
        "你必须重新阅读完整上下文，删除造成错误的旧边界，并在附近选择更自然的合法 B 编号；"
        "不能原样返回，也不能只在坏边界旁边机械加点。\n"
        "重新阅读完整原文，只返回修复后的完整边界编号列表，每行一个；不要返回原文、JSON或解释。\n"
        f"错误：\n{error_text}\n\n"
        f"上一次输出：\n{previous_response}\n\n"
        f"原始输入：\n{original_source}"
    )


def _caption_boundary_addition_source(
    *,
    original_source: str,
    previous_response: str,
    errors: list[str],
) -> str:
    error_text = "\n".join(f"- {item}" for item in errors)
    return (
        "第一次字幕规划已经保留，不要重写完整列表。现在只修复超限字幕。\n"
        "每条错误都给出了该字幕内部允许新增的 B 编号；你必须为每条错误选择一个或多个语义最自然的编号，"
        "并确保新增后分成的每一条字幕都不超过 11 个可见字符。不要选择靠近首尾、仍会留下超限字幕的编号。\n"
        "长度合规只是硬约束，不是选点目标。禁止按字数平均切分；禁止切开多字词、专名、固定短语、"
        "修饰语与中心词、动词与必要宾语，也不能让下一条以依附前文的单字开头。\n"
        "在返回编号前，必须用每个候选分别还原左右两条字幕并朗读；只选择左右两条都自然、"
        "观众单独看到也能理解当前表达任务的编号。\n"
        "只返回需要新增的 B 编号。禁止重复旧编号，禁止返回原文或解释。\n"
        "输出格式只能是一个 JSON 对象，例如：{\"caption_ends\":[\"B7\",\"B19\"]}\n"
        f"超限错误：\n{error_text}\n\n"
        f"第一次完整编号列表：\n{previous_response}\n\n"
        f"完整原文与全部合法边界：\n{original_source}"
    )


class _CaptionBoundaryConstraintError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        repair_mode: str,
        rejected_boundary_ids: set[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.repair_mode = repair_mode
        self.rejected_boundary_ids = set(rejected_boundary_ids or set())


def _without_caption_boundary_ids(source: str, boundary_ids: set[str]) -> str:
    result = str(source or "")
    for boundary_id in sorted(boundary_ids, key=len, reverse=True):
        result = re.sub(
            rf"<{re.escape(boundary_id)}(?:\|[^>]*)?>",
            "",
            result,
        )
    return result


def plan_verified_captions(
    tokens: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    fast_model: str,
    reasoning_model: str | None = None,
    timeout: float = 60.0,
    cache_dir: str | Path | None = None,
    layout: dict[str, Any] | None = None,
    style: dict[str, Any] | None = None,
    width: int | None = None,
    height: int | None = None,
    prompt_override: str | None = None,
    include_debug: bool = False,
) -> dict[str, Any]:
    """Plan captions for an already verified transcript without semantic editing.

    The input text and token identities are treated as final.  This is the only
    entry point used by editor reflow. It may use the configured Pro model for
    boundary selection, but never reruns semantic editing, changes a correction,
    or creates a new deletion.
    """
    if not base_url or not fast_model or not api_key or not tokens:
        return _empty_analysis("not_configured")
    _, validation_tokens = build_holistic_request(
        tokens, layout=layout, style=style, width=width, height=height
    )
    return _analyze_anchored_markdown(
        validation_tokens,
        base_url=base_url,
        api_key=api_key,
        fast_model=fast_model,
        reasoning_model=reasoning_model or fast_model,
        timeout=timeout,
        layout=layout,
        style=style,
        width=width,
        height=height,
        include_debug=include_debug,
        semantic_prompts={
            "markdown_caption": prompt_override or CAPTION_MARKDOWN_PROMPT,
        },
        cache_dir=cache_dir,
        caption_only=True,
        business_terms=[],
    )


def _has_dependent_caption_head(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped[0] not in {"的", "地", "得"}:
        return False
    try:
        first_word = next(
            (
                word
                for word, char_start, _char_end in _jieba_tokenizer().tokenize(
                    stripped,
                    mode="default",
                    HMM=False,
                )
                if int(char_start) == 0 and word.strip()
            ),
            "",
        )
        if len(first_word.strip()) > 1:
            return False
    except (ImportError, OSError, StopIteration, ValueError):
        if stripped.startswith(
            ("的确", "的士", "地方", "地处", "地面", "地下", "地上", "地图", "地理",
             "得到", "得出", "得以", "得知", "得益", "得分")
        ):
            return False
    return True


def _obvious_boundary_dependency_reason(
    tokens: list[dict[str, Any]],
    after_i: int,
) -> str:
    if after_i < 0 or after_i + 1 >= len(tokens):
        return ""
    left_context = "".join(
        str(token.get("text") or "")
        for token in tokens[max(0, after_i - 12) : after_i + 1]
    ).strip()
    right_context = "".join(
        str(token.get("text") or "")
        for token in tokens[after_i + 1 : min(len(tokens), after_i + 14)]
    ).strip()
    if (
        _is_modal_ba_boundary(left_context, right_context)
        or _is_adverbial_ba_boundary(left_context, right_context)
    ):
        return ""
    if _has_open_dependency_tail(left_context):
        return f"上一条以开放成分“{left_context}”结束"
    if _has_dependent_caption_head(right_context):
        return f"下一条以依附助词“{right_context[:1]}”开始"
    return ""


def _obvious_caption_boundary_errors(
    captions: list[dict[str, Any]],
    tokens: list[dict[str, Any]],
) -> tuple[list[str], set[str]]:
    """Reject only structurally open boundaries; never create or move one.

    The helper deliberately reuses the conservative dependency detector from
    the legacy compiler. It recognizes closed words such as “目的/当地/彻底”
    and common nominalized forms, so a final “的/地/得” is not rejected merely
    by its last character.
    """
    errors: list[str] = []
    rejected_boundary_ids: set[str] = set()
    for caption_index, (left, right) in enumerate(
        zip(captions, captions[1:], strict=False),
        start=1,
    ):
        left_text = str(left.get("display_text") or left.get("text") or "").strip()
        right_text = str(right.get("display_text") or right.get("text") or "").strip()
        if not left_text or not right_text:
            continue
        source_indices = left.get("source_indices") or []
        after_i = int(source_indices[-1]) if source_indices else -1
        reason = _obvious_boundary_dependency_reason(tokens, after_i)
        if not reason:
            continue
        boundary_id = f"B{after_i + 1}" if after_i >= 0 else "未知边界"
        nearby_invalid = [
            f"B{candidate + 1}"
            for candidate in range(
                max(0, after_i - 4),
                min(len(tokens) - 1, after_i + 5),
            )
            if _obvious_boundary_dependency_reason(tokens, candidate)
        ]
        nearby_text = "、".join(nearby_invalid)
        rejected_boundary_ids.update(nearby_invalid)
        errors.append(
            f"captions[{caption_index}] 在 {boundary_id} 断开后结构不完整：{reason}；"
            f"当前两条为“{left_text}｜{right_text}”；"
            f"附近确定不可选边界为 [{nearby_text}]，必须避开这些边界并结合完整上下文重新选择"
        )
    return errors, rejected_boundary_ids


def _materialize_exact_markdown_captions(
    caption_ends: list[int],
    tokens: list[dict[str, Any]],
    layout: dict[str, Any],
    *,
    style: dict[str, Any] | None,
    width: int | None,
    height: int | None,
    forbidden_after_indices: set[int] | None = None,
    reject_obvious_boundary_errors: bool = True,
    allow_constraint_draft: bool = False,
) -> dict[str, Any]:
    """Execute AI caption boundaries without adding, moving, or ranking them locally."""
    if not tokens:
        raise ValueError("字幕断句没有可执行 token")
    last_index = len(tokens) - 1
    forbidden = forbidden_after_indices or set()
    normalized: list[int] = []
    previous = -1
    for item_index, raw_end in enumerate(caption_ends, start=1):
        try:
            end_i = int(raw_end)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"caption_ends[{item_index}] 必须是整数") from exc
        if end_i < 0 or end_i >= last_index:
            raise ValueError(f"caption_ends[{item_index}] 引用了不存在或末尾 token")
        if end_i <= previous:
            raise ValueError("caption_ends 必须严格递增且不能重复")
        if end_i in forbidden:
            raise ValueError(
                f"caption_ends[{item_index}] 位于不可拆词组内部，不能作为字幕边界"
            )
        normalized.append(end_i)
        previous = end_i
    normalized.append(last_index)

    context = (
        build_layout_context(style or {}, int(width), int(height))
        if width and height
        else None
    )
    captions: list[dict[str, Any]] = []
    constraint_errors: list[str] = []
    start_i = 0
    for caption_index, end_i in enumerate(normalized, start=1):
        if end_i < start_i:
            raise ValueError(f"captions[{caption_index}] 范围为空或顺序错误")
        span = tokens[start_i : end_i + 1]
        display_text = "".join(str(token.get("text") or "") for token in span).strip()
        if not display_text:
            raise ValueError(f"captions[{caption_index}] 为空")
        visible_characters = visible_caption_character_count(display_text)
        measured = measure_text(display_text, context) if context is not None else 0.0
        issue_parts: list[str] = []
        if visible_characters > MAX_AUTO_CAPTION_CHARACTERS:
            issue_parts.append(
                f"有 {visible_characters} 个可见字符，超过 {MAX_AUTO_CAPTION_CHARACTERS} 字硬上限"
            )
        collision_boundaries = [
            token_index
            for token_index in range(start_i, end_i)
            if (
                (left_text := str(tokens[token_index].get("text") or "").strip())
                and left_text.casefold()
                == str(tokens[token_index + 1].get("text") or "").strip().casefold()
                and re.fullmatch(
                    r"[A-Za-z][A-Za-z0-9._+-]*",
                    left_text,
                )
            )
        ]
        if collision_boundaries:
            issue_parts.append(
                "包含两个分别计时但显示时粘连的相同英文缩写，"
                + "必须在 "
                + "、".join(f"B{value + 1}" for value in collision_boundaries)
                + " 处分开"
            )
        if issue_parts:
            internal_boundaries = [
                f"B{token_index + 1}"
                for token_index in range(start_i, end_i)
                if token_index not in forbidden
            ]
            candidate_text = "、".join(internal_boundaries)
            if candidate_text:
                repair_instruction = (
                    f"必须从内部合法边界 [{candidate_text}] 中至少新增一个，并自行选择语义最自然的位置"
                )
            else:
                repair_instruction = "该字幕内部没有合法 token 边界，无法通过字幕断句修复"
            constraint_errors.append(
                f"captions[{caption_index}]“{display_text}”"
                + "；".join(issue_parts)
                + f"；{repair_instruction}"
            )
        captions.append(
            {
                "token_ids": [str(token.get("id") or "") for token in span],
                "text": display_text,
                "display_text": display_text,
                "model_display_text": None,
                "source_indices": [start_i, end_i],
                "width_px": round(measured, 1) if context is not None else None,
            }
        )
        start_i = end_i + 1
    if start_i != len(tokens):
        raise ValueError("字幕断句没有完整覆盖全部保留 token")
    boundary_errors: list[str] = []
    rejected_boundary_ids: set[str] = set()
    if reject_obvious_boundary_errors:
        boundary_errors, rejected_boundary_ids = _obvious_caption_boundary_errors(
            captions,
            tokens,
        )
    if boundary_errors:
        all_errors = [*boundary_errors, *constraint_errors]
        raise _CaptionBoundaryConstraintError(
            "；".join(all_errors),
            repair_mode="complete_replacement",
            rejected_boundary_ids=rejected_boundary_ids,
        )
    if constraint_errors and not allow_constraint_draft:
        raise _CaptionBoundaryConstraintError(
            "；".join(constraint_errors),
            repair_mode="additional_boundaries",
        )

    semantic_breaks = [
        {
            "after_i": end_i,
            "after_token_id": str(tokens[end_i].get("id") or ""),
            "confidence": None,
            "reason": "AI 最终字幕边界",
        }
        for end_i in normalized[:-1]
    ]
    validation = {
        "valid": not constraint_errors,
        "errors": list(constraint_errors),
        "checked_tokens": len(tokens),
        "caption_coverage": 1.0,
        "caption_token_count": len(tokens),
        "deleted_token_count": 0,
        # Width remains visible in diagnostics/previews, but it is no longer a
        # production caption constraint. The fixed 11-character limit is the
        # only display-capacity gate.
        "pixel_overflows": 0,
        "character_overflows": sum(
            int(
                visible_caption_character_count(
                    str(caption.get("display_text") or "")
                )
                > MAX_AUTO_CAPTION_CHARACTERS
            )
            for caption in captions
        ),
        "hard_max_characters": MAX_AUTO_CAPTION_CHARACTERS,
        "layout_capacity": layout,
        "caption_text_source": "local_token_reconstruction",
        "boundary_source": "ai_selected_from_word_safe_candidates",
        "lexical_boundary_source": "local_word_filter",
        "pruned_word_internal_boundaries": len(forbidden),
        "local_boundary_repairs": 0,
    }
    return {
        "corrections": [],
        "deletion_candidates": [],
        "delete_ranges": [],
        "repeat_candidates": [],
        "captions": captions,
        "semantic_breaks": semantic_breaks,
        "final_sentences": captions,
        "break_hints": [],
        "allowed_breaks": semantic_breaks,
        "forbidden_breaks": [],
        "protected_spans": [],
        "layout_capacity": layout,
        "layout_decision": {
            "status": "ai",
            "source": "anchored_markdown_ai_boundaries",
            "chunks": [
                {
                    "status": "ai",
                    "source": "anchored_markdown_ai_boundaries",
                    "sentences": captions,
                    "ai_break_repairs": [],
                    "validated_local_repairs": [],
                }
            ],
        },
        "validation": validation,
        "warnings": [],
        "draft_constraint_errors": list(constraint_errors),
    }


def _caption_boundary_pause_ms(tokens: list[dict[str, Any]], after_i: int) -> int:
    if after_i < 0 or after_i + 1 >= len(tokens):
        return 0
    explicit = int(float(tokens[after_i].get("pause_after_ms") or 0))
    if explicit > 0:
        return explicit
    return max(
        0,
        round(
            (
                float(tokens[after_i + 1].get("start") or 0)
                - float(tokens[after_i].get("end") or 0)
            )
            * 1000
        ),
    )


def _caption_local_repair_windows(
    caption_result: dict[str, Any],
    tokens: list[dict[str, Any]],
    layout: dict[str, Any],
    *,
    style: dict[str, Any] | None,
    width: int | None,
    height: int | None,
) -> list[dict[str, Any]]:
    """Find bounded review windows without choosing a semantic replacement."""
    captions = list(caption_result.get("captions") or [])
    if not captions:
        return []
    context = (
        build_layout_context(style or {}, int(width), int(height))
        if width and height
        else None
    )
    hard_width = float(
        layout.get("hard_width_px")
        or (context.hard_width if context is not None else 0.0)
        or 0.0
    )
    flagged: dict[int, set[str]] = {}

    def flag(index: int, reason: str) -> None:
        if 0 <= index < len(captions):
            flagged.setdefault(index, set()).add(reason)

    for index, caption in enumerate(captions):
        text = str(caption.get("display_text") or "").strip()
        measured = float(caption.get("width_px") or 0.0)
        if visible_caption_character_count(text) > MAX_AUTO_CAPTION_CHARACTERS:
            flag(index, "超过11字硬上限")
        if hard_width and measured > hard_width + 0.5:
            flag(index, "超过真实像素宽度")
        source_range = list(caption.get("source_indices") or [])
        if len(source_range) == 2:
            for token_index in range(
                int(source_range[0]),
                min(int(source_range[1]), len(tokens) - 1),
            ):
                left_token_text = str(
                    tokens[token_index].get("text") or ""
                ).strip()
                right_token_text = str(
                    tokens[token_index + 1].get("text") or ""
                ).strip()
                if (
                    left_token_text
                    and left_token_text.casefold()
                    == right_token_text.casefold()
                    and re.fullmatch(
                        r"[A-Za-z][A-Za-z0-9._+-]*",
                        left_token_text,
                    )
                ):
                    flag(
                        index,
                        "相邻相同英文缩写必须分开显示，避免视觉上粘成一个错误单词",
                    )

    # Do not turn grammatical preferences into repair tasks here. Flash owns
    # semantic segmentation; the program only reopens a window for objective
    # physical invalidity (length/width) or the unambiguous visual collision
    # of two separately timed identical ASCII tokens. This avoids reprocessing
    # an otherwise valid whole transcript through dozens of heuristic windows.

    if not flagged:
        return []

    groups: list[list[int]] = []
    for index in sorted(flagged):
        if not groups or index > groups[-1][-1] + 1:
            groups.append([index])
        else:
            groups[-1].append(index)

    expanded: list[tuple[int, int]] = []
    for group in groups:
        # Two captions of context on either side keeps the boundary that
        # actually caused the fragment editable. With only one, a split such
        # as “亲自 / 出镜” could become the frozen edge of the next window.
        start = max(0, group[0] - 2)
        end = min(len(captions) - 1, group[-1] + 2)
        if expanded and start <= expanded[-1][1]:
            expanded[-1] = (expanded[-1][0], max(expanded[-1][1], end))
        else:
            expanded.append((start, end))

    # A run of fragmented captions can otherwise merge into one film-sized
    # "local" task. Keep each task cognitively small while still batching all
    # tasks into one API request.
    bounded_windows: list[tuple[int, int]] = []
    for range_start, range_end in expanded:
        cursor = range_start
        while cursor <= range_end:
            bounded_end = min(range_end, cursor + 4)
            bounded_windows.append((cursor, bounded_end))
            cursor = bounded_end + 1
    expanded = bounded_windows

    windows: list[dict[str, Any]] = []
    for number, (caption_start, caption_end) in enumerate(expanded, start=1):
        window_captions = captions[caption_start : caption_end + 1]
        start_i = int(window_captions[0]["source_indices"][0])
        end_i = int(window_captions[-1]["source_indices"][-1])
        reasons = sorted(
            {
                reason
                for index in range(caption_start, caption_end + 1)
                for reason in flagged.get(index, set())
            }
        )
        windows.append(
            {
                "repair_id": f"R{number:03d}",
                "caption_range": [caption_start, caption_end],
                "token_range": [start_i, end_i],
                "reasons": reasons,
                "current_texts": [
                    str(caption.get("display_text") or "")
                    for caption in window_captions
                ],
            }
        )
    return windows


def _strip_json_fence(value: str) -> str:
    text = str(value or "").strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _finalize_caption_boundaries_v1(
    *,
    source_tokens: list[dict[str, Any]],
    retained_tokens: list[dict[str, Any]],
    semantic_lines: list[dict[str, Any]],
    semantic_markup: dict[str, Any],
    semantic_raw: str,
    semantic_trace: dict[str, Any],
    semantic_risks_initial: list[dict[str, Any]],
    deletions: list[dict[str, Any]],
    corrections: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    fast_model: str,
    reasoning_model: str,
    timeout: float,
    layout: dict[str, Any] | None,
    style: dict[str, Any] | None,
    width: int | None,
    height: int | None,
    include_debug: bool,
    caption_only: bool,
    business_terms: list[str],
    semantic_prompts: dict[str, str],
    cache_dir: str | Path | None,
    started: float,
) -> dict[str, Any]:
    protocol = "caption-boundaries-v1"
    caption_model = reasoning_model or fast_model
    caption_stage = "Pro · 字幕断句"
    physical, caption_tokens = build_holistic_request(
        retained_tokens,
        layout=layout,
        style=style,
        width=width,
        height=height,
    )
    request_input = build_anchored_request(physical, caption_tokens)
    layout_capacity = request_input.get("layout") or {}
    protected_breaks, lexical_boundary_source = _lexical_protected_breaks(
        [str(token.get("text") or "") for token in caption_tokens],
        business_terms,
    )
    boundary_transcript, boundary_map = build_caption_boundary_source(
        caption_tokens,
        pause_marker_ms=80,
        forbidden_after_indices=protected_breaks,
    )
    total_visible_characters = visible_caption_character_count(
        "".join(str(token.get("text") or "") for token in caption_tokens)
    )
    clean_transcript_parts: list[str] = []
    for token_index, token in enumerate(caption_tokens):
        clean_transcript_parts.append(str(token.get("text") or ""))
        if token_index < len(caption_tokens) - 1:
            pause_ms = _caption_boundary_pause_ms(caption_tokens, token_index)
            if pause_ms >= 80:
                clean_transcript_parts.append(f"[{pause_ms / 1000:.1f}s]")
    clean_transcript = "".join(clean_transcript_parts)
    caption_source = (
        f"协议：{protocol}\n"
        f"全文共有 {total_visible_characters} 个可见字符。"
        "不要追求固定字幕数量；只按真实停顿、自然语义和容量选择必要边界。\n"
        f"硬约束：每条最多 {MAX_AUTO_CAPTION_CHARACTERS} 个可见字符。\n"
        "连续口播（只用于理解语义和节奏，不从这里复制文字或创造边界）：\n"
        + clean_transcript
        + "\n\n边界定位稿（只从这里选择已有 B 编号）：\n"
        + boundary_transcript
    )
    chunk_ranges: list[tuple[int, int]] = []
    if len(caption_source) > CAPTION_SINGLE_REQUEST_MAX_CHARS:
        start_i = 0
        while start_i < len(caption_tokens):
            visible = 0
            target_end = start_i
            while target_end < len(caption_tokens):
                visible += len(str(caption_tokens[target_end].get("text") or "")) + 28
                if visible >= CAPTION_CHUNK_TARGET_CHARS:
                    break
                target_end += 1
            if target_end >= len(caption_tokens) - 1:
                chunk_ranges.append((start_i, len(caption_tokens) - 1))
                break
            search_start = max(start_i, target_end - max(32, (target_end - start_i) // 3))
            candidates = [
                index
                for index in range(search_start, target_end + 1)
                if index not in protected_breaks
            ]
            if not candidates:
                candidates = [
                    index
                    for index in range(start_i, target_end + 1)
                    if index not in protected_breaks
                ]
            if not candidates:
                raise ValueError(
                    "字幕全文超过模型安全输入量，但当前范围没有可用于分块的合法边界"
                )

            def chunk_boundary_score(index: int) -> tuple[float, int]:
                token = caption_tokens[index]
                pause_ms = float(token.get("pause_after_ms") or 0)
                if pause_ms <= 0 and index + 1 < len(caption_tokens):
                    pause_ms = max(
                        0.0,
                        (
                            float(caption_tokens[index + 1].get("start") or 0)
                            - float(token.get("end") or 0)
                        )
                        * 1000,
                    )
                prosody = token.get("prosody_after") or {}
                strength = str(prosody.get("prosody_strength") or "")
                bonus = {"strong": 1200.0, "medium": 600.0}.get(strength, 0.0)
                return pause_ms + bonus, index

            end_i = max(candidates, key=chunk_boundary_score)
            if end_i < start_i:
                raise ValueError("字幕长文分块没有取得有效进展")
            chunk_ranges.append((start_i, end_i))
            start_i = end_i + 1
    else:
        chunk_ranges = [(0, len(caption_tokens) - 1)]
    caption_prompt = str(
        semantic_prompts.get("markdown_caption") or CAPTION_MARKDOWN_PROMPT
    )
    cache_key = _cache_key(
        f"{MARKDOWN_CAPTION_PROMPT_VERSION}:{protocol}",
        caption_model,
        {
            "caption_tokens": [
                {
                    "id": str(token.get("id") or ""),
                    "text": str(token.get("text") or ""),
                    "start": token.get("start"),
                    "end": token.get("end"),
                    "pause_after_ms": token.get("pause_after_ms"),
                    "prosody_after": token.get("prosody_after"),
                }
                for token in caption_tokens
            ],
            "semantic_response_sha256": hashlib.sha256(
                semantic_raw.encode("utf-8")
            ).hexdigest(),
            "model": caption_model,
            "prompt": caption_prompt,
            "protected_breaks": sorted(protected_breaks),
        },
    )

    def parse_and_materialize(
        raw: str,
        *,
        allow_constraint_draft: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        markup = parse_caption_boundary_ids(raw, boundary_map)
        failures = list(markup.get("line_failures") or [])
        if failures:
            details = "；".join(
                f"{row.get('line_id') or '响应'}：{row.get('reason') or '格式错误'}"
                for row in failures
            )
            raise ValueError(details)
        result = _materialize_exact_markdown_captions(
            [int(value) for value in markup.get("caption_ends", [])],
            caption_tokens,
            layout_capacity,
            style=style,
            width=width,
            height=height,
            forbidden_after_indices=protected_breaks,
            reject_obvious_boundary_errors=False,
            allow_constraint_draft=allow_constraint_draft,
        )
        return markup, result

    def request_overflow_additions(
        markup: dict[str, Any],
        draft_result: dict[str, Any],
    ) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], str]:
        tasks: list[dict[str, Any]] = []
        task_choices: dict[str, dict[str, list[int]]] = {}

        def verified_choice_plans(start_i: int, end_i: int) -> list[dict[str, Any]]:
            min_segments: dict[int, int] = {end_i + 1: 0}
            transitions: dict[int, list[int]] = {}
            for cursor in range(end_i, start_i - 1, -1):
                candidates: list[tuple[int, int]] = []
                for candidate_end in range(cursor, end_i + 1):
                    if candidate_end < end_i and candidate_end in protected_breaks:
                        continue
                    candidate_text = "".join(
                        str(token.get("text") or "")
                        for token in caption_tokens[cursor : candidate_end + 1]
                    )
                    if (
                        visible_caption_character_count(candidate_text)
                        > MAX_AUTO_CAPTION_CHARACTERS
                    ):
                        break
                    remaining = min_segments.get(candidate_end + 1)
                    if remaining is not None:
                        candidates.append((1 + remaining, candidate_end))
                if not candidates:
                    continue
                best = min(value for value, _ in candidates)
                min_segments[cursor] = best
                best_ends = [end for value, end in candidates if value == best]
                remaining_visible = visible_caption_character_count(
                    "".join(
                        str(token.get("text") or "")
                        for token in caption_tokens[cursor : end_i + 1]
                    )
                )
                target = remaining_visible / max(1, best)
                best_ends.sort(
                    key=lambda value: (
                        abs(
                            visible_caption_character_count(
                                "".join(
                                    str(token.get("text") or "")
                                    for token in caption_tokens[cursor : value + 1]
                                )
                            )
                            - target
                        ),
                        value,
                    )
                )
                transitions[cursor] = best_ends
            if start_i not in min_segments:
                raise ValueError(
                    f"字幕片段 token {start_i}-{end_i} 没有满足11字上限的物理路径"
                )

            raw_paths: list[list[int]] = []

            def collect(cursor: int, selected: list[int]) -> None:
                if len(raw_paths) >= 256:
                    return
                if cursor > end_i:
                    raw_paths.append(list(selected))
                    return
                for candidate_end in transitions.get(cursor, []):
                    next_selected = selected
                    if candidate_end < end_i:
                        next_selected = [*selected, candidate_end]
                    collect(candidate_end + 1, next_selected)

            collect(start_i, [])
            if not raw_paths:
                raise ValueError(
                    f"字幕片段 token {start_i}-{end_i} 没有可执行的11字完整断法"
                )
            if len(raw_paths) > 24:
                selected_indices = sorted(
                    {
                        round(index * (len(raw_paths) - 1) / 23)
                        for index in range(24)
                    }
                )
                raw_paths = [raw_paths[index] for index in selected_indices]

            choices: list[dict[str, Any]] = []
            for choice_index, path in enumerate(raw_paths, start=1):
                caption_start = start_i
                captions: list[str] = []
                for caption_end in [*path, end_i]:
                    captions.append(
                        "".join(
                            str(token.get("text") or "")
                            for token in caption_tokens[
                                caption_start : caption_end + 1
                            ]
                        )
                    )
                    caption_start = caption_end + 1
                if any(
                    visible_caption_character_count(value)
                    > MAX_AUTO_CAPTION_CHARACTERS
                    for value in captions
                ):
                    raise AssertionError("已验证字幕候选出现超过11字的片段")
                choices.append(
                    {
                        "choice_id": f"P{choice_index:03d}",
                        "caption_ends": [f"B{value + 1}" for value in path],
                        "captions": captions,
                    }
                )
            return choices

        for caption_index, caption in enumerate(
            draft_result.get("captions") or [], start=1
        ):
            text = str(caption.get("display_text") or caption.get("text") or "")
            source_indices = list(caption.get("source_indices") or [])
            if len(source_indices) < 2:
                continue
            if visible_caption_character_count(text) <= MAX_AUTO_CAPTION_CHARACTERS:
                continue
            start_i, end_i = int(source_indices[0]), int(source_indices[-1])
            owned = caption_tokens[start_i : end_i + 1]
            local_forbidden = {
                index - start_i
                for index in protected_breaks
                if start_i <= index < end_i
            }
            local_source, local_map = build_caption_boundary_source(
                owned,
                pause_marker_ms=80,
                forbidden_after_indices=local_forbidden,
                boundary_index_offset=start_i,
            )
            repair_id = f"R{caption_index:04d}"
            choices = verified_choice_plans(start_i, end_i)
            task_choices[repair_id] = {
                str(choice["choice_id"]): [
                    int(value[1:]) - 1 for value in choice["caption_ends"]
                ]
                for choice in choices
            }
            before = "".join(
                str(token.get("text") or "")
                for token in caption_tokens[max(0, start_i - 8) : start_i]
            )
            after = "".join(
                str(token.get("text") or "")
                for token in caption_tokens[end_i + 1 : end_i + 9]
            )
            tasks.append(
                {
                    "repair_id": repair_id,
                    "before": before,
                    "text_with_boundaries": local_source,
                    "after": after,
                    "visible_characters": visible_caption_character_count(text),
                    "physical_minimum_captions": len(choices[0]["captions"]),
                    "choices": choices,
                }
            )
        if not tasks:
            raise ValueError("字幕补断点没有可修复的11字超限任务")
        addition_source = json.dumps(
            {
                "protocol": "caption-overflow-batch-v1",
                "max_visible_characters": MAX_AUTO_CAPTION_CHARACTERS,
                "repair_tasks": tasks,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        addition_raw, addition_trace = call_markdown_model(
            base_url,
            api_key=api_key,
            model=caption_model,
            system_prompt=CAPTION_OVERFLOW_BATCH_PROMPT,
            source_text=addition_source,
            timeout=timeout,
            reasoning_effort="disabled",
            stage="Pro · 字幕11字补断点",
            empty_retries=0,
        )
        try:
            payload = loads_json(_strip_json_fence(addition_raw), "Pro 字幕11字批量补断")
        except RuntimeError as exc:
            failure = ValueError(str(exc))
            failure.trace = addition_trace
            failure.source_text = addition_source
            raise failure from exc
        if not isinstance(payload, dict):
            failure = ValueError("字幕批量补断必须返回JSON对象")
            failure.trace = addition_trace
            failure.source_text = addition_source
            raise failure
        expected_ids = set(task_choices)
        returned_ids = {str(key) for key in payload}
        if returned_ids != expected_ids:
            missing = sorted(expected_ids - returned_ids)
            extra = sorted(returned_ids - expected_ids)
            failure = ValueError(
                f"字幕批量补断任务不完整：缺失={missing}，额外={extra}"
            )
            failure.trace = addition_trace
            failure.source_text = addition_source
            raise failure
        additions: list[int] = []
        for repair_id in sorted(expected_ids):
            choice_id = str(payload.get(repair_id) or "")
            if choice_id not in task_choices[repair_id]:
                failure = ValueError(
                    f"{repair_id}返回了不存在的完整断法 {choice_id or '空值'}"
                )
                failure.trace = addition_trace
                failure.source_text = addition_source
                raise failure
            additions.extend(task_choices[repair_id][choice_id])
        existing = {int(value) for value in markup.get("caption_ends") or []}
        duplicate = sorted(existing.intersection(additions))
        if duplicate:
            failure = ValueError(
                "字幕补断点重复返回已有边界："
                + "、".join(f"B{value + 1}" for value in duplicate)
            )
            failure.trace = addition_trace
            failure.source_text = addition_source
            raise failure
        merged_ids = sorted(existing.union(additions))
        merged_raw = json.dumps(
            {"caption_ends": [f"B{value + 1}" for value in merged_ids]},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        try:
            final_markup, final_result = parse_and_materialize(merged_raw)
        except ValueError as exc:
            exc.trace = addition_trace
            exc.source_text = addition_source
            raise
        return merged_raw, addition_trace, final_markup, final_result, addition_source

    def request_local_repairs(
        markup: dict[str, Any],
        draft_result: dict[str, Any],
        *,
        repair_pass: int = 0,
    ) -> tuple[
        str,
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        list[dict[str, Any]],
        str,
    ]:
        windows = _caption_local_repair_windows(
            draft_result,
            caption_tokens,
            layout_capacity,
            style=style,
            width=width,
            height=height,
        )
        if not windows:
            strict_raw = json.dumps(
                {"caption_ends": list(markup.get("selected_boundary_ids") or [])},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            strict_markup, strict_result = parse_and_materialize(strict_raw)
            return (
                strict_raw,
                {
                    "stage": "Flash · 字幕断句局部修复",
                    "model": fast_model or reasoning_model,
                    "latency_ms": 0,
                    "usage": _empty_usage(),
                    "raw_response": "{}",
                    "finish_reason": "not_needed",
                    "attempt_count": 0,
                    "request_attempts": [],
                    "empty_response_retries": 0,
                },
                strict_markup,
                strict_result,
                [],
                "",
            )

        task_maps: dict[str, dict[str, int]] = {}
        task_caption_budgets: dict[str, tuple[int, int]] = {}
        task_sources: list[str] = []
        hard_width_px = float(layout_capacity.get("hard_width_px") or 0.0)
        local_layout_context = (
            build_layout_context(style or {}, int(width), int(height))
            if width and height
            else None
        )
        for window in windows:
            repair_id = str(window["repair_id"])
            start_i, end_i = [int(value) for value in window["token_range"]]
            owned = caption_tokens[start_i : end_i + 1]
            local_forbidden = {
                index - start_i
                for index in protected_breaks
                if start_i <= index < end_i
            }
            owned_text, owned_map = build_caption_boundary_source(
                owned,
                pause_marker_ms=80,
                forbidden_after_indices=local_forbidden,
                boundary_index_offset=start_i,
            )
            task_maps[repair_id] = owned_map
            minimum_captions = 0
            next_start = 0
            while next_start < len(owned):
                farthest_end: int | None = None
                for local_end in range(next_start, len(owned)):
                    if (
                        local_end < len(owned) - 1
                        and local_end in local_forbidden
                    ):
                        continue
                    candidate = "".join(
                        str(token.get("text") or "")
                        for token in owned[next_start : local_end + 1]
                    )
                    if (
                        visible_caption_character_count(candidate)
                        > MAX_AUTO_CAPTION_CHARACTERS
                    ):
                        break
                    if (
                        hard_width_px
                        and local_layout_context is not None
                        and measure_text(candidate, local_layout_context)
                        > hard_width_px + 0.5
                    ):
                        break
                    farthest_end = local_end
                if farthest_end is None:
                    raise ValueError(
                        f"{repair_id} 存在单个不可拆单元超过字幕物理上限"
                    )
                minimum_captions += 1
                next_start = farthest_end + 1
            maximum_captions = min(len(owned), minimum_captions + 2)
            task_caption_budgets[repair_id] = (
                minimum_captions,
                maximum_captions,
            )
            before = "".join(
                str(token.get("text") or "")
                for token in caption_tokens[max(0, start_i - 16) : start_i]
            )
            after = "".join(
                str(token.get("text") or "")
                for token in caption_tokens[end_i + 1 : end_i + 17]
            )
            task_sources.append(
                "\n".join(
                    [
                        repair_id,
                        "问题：" + "；".join(window.get("reasons") or []),
                        f"硬约束：最多 {MAX_AUTO_CAPTION_CHARACTERS} 字，"
                        f"真实像素不超过 {hard_width_px:.1f}px。",
                        f"数量约束：该窗口物理上最少需要 {minimum_captions} 条字幕；"
                        f"建议返回 {minimum_captions}–{maximum_captions} 条字幕，"
                        f"但只硬性要求不少于 {minimum_captions} 条；"
                        "不要为了满足建议上限牺牲自然断句。",
                        "只读前文：" + (before or "无"),
                        "待修窗口：" + owned_text,
                        "当前断法：" + " / ".join(window.get("current_texts") or []),
                        "只读后文：" + (after or "无"),
                    ]
                )
            )
        repair_source = (
            f"协议：caption-local-repair-v1，共 {len(windows)} 个互不重叠窗口。\n"
            "只返回每个 repair_id 对应的窗口内部边界；窗口末尾和窗口外边界已经冻结。\n\n"
            + "\n\n".join(task_sources)
        )
        use_pro_fallback = repair_pass >= 2 and bool(reasoning_model)
        repair_model = (
            reasoning_model if use_pro_fallback else fast_model or reasoning_model
        )
        repair_stage = (
            "Pro · 字幕断句最终疑难修复"
            if use_pro_fallback
            else "Flash · 字幕断句局部修复"
        )
        repair_raw, repair_trace = call_markdown_model(
            base_url,
            api_key=api_key,
            model=repair_model,
            system_prompt=CAPTION_LOCAL_REPAIR_PROMPT,
            source_text=repair_source,
            timeout=timeout,
            reasoning_effort="medium" if use_pro_fallback else "disabled",
            stage=repair_stage,
            empty_retries=1,
        )
        payload_text = _strip_json_fence(repair_raw)
        if payload_text.startswith("{") and not payload_text.endswith("}"):
            payload_text += "}"
        try:
            payload = loads_json(payload_text, "Flash 字幕断句局部修复")
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
        if not isinstance(payload, dict):
            raise ValueError("局部修复必须返回 JSON 对象")
        expected_ids = {str(window["repair_id"]) for window in windows}
        returned_ids = {str(key) for key in payload}
        if returned_ids != expected_ids:
            missing = sorted(expected_ids - returned_ids)
            extra = sorted(returned_ids - expected_ids)
            raise ValueError(
                f"局部修复任务不完整：缺失={missing}，额外={extra}"
            )

        selected = {
            int(value) for value in list(markup.get("caption_ends") or [])
        }
        for window in windows:
            repair_id = str(window["repair_id"])
            start_i, end_i = [int(value) for value in window["token_range"]]
            values = payload.get(repair_id)
            if not isinstance(values, list):
                raise ValueError(f"{repair_id} 必须返回边界编号数组")
            minimum_captions, maximum_captions = task_caption_budgets[repair_id]
            returned_caption_count = len(values) + 1
            if returned_caption_count < minimum_captions:
                raise ValueError(
                    f"{repair_id} 返回了 {returned_caption_count} 条字幕，"
                    f"物理上至少需要 {minimum_captions} 条"
                )
            local_raw = json.dumps(
                {"caption_ends": values},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            parsed = parse_caption_boundary_ids(local_raw, task_maps[repair_id])
            failures = list(parsed.get("line_failures") or [])
            if failures:
                details = "；".join(
                    str(row.get("reason") or "格式错误") for row in failures
                )
                raise ValueError(f"{repair_id} 无法执行：{details}")
            local_ends = [
                int(value) - start_i for value in parsed.get("caption_ends", [])
            ]
            local_forbidden = {
                index - start_i
                for index in protected_breaks
                if start_i <= index < end_i
            }
            _materialize_exact_markdown_captions(
                local_ends,
                caption_tokens[start_i : end_i + 1],
                layout_capacity,
                style=style,
                width=width,
                height=height,
                forbidden_after_indices=local_forbidden,
                reject_obvious_boundary_errors=False,
                # A local model choice may still miss one required physical
                # boundary. Keep it as a draft so the merged plan reaches the
                # deterministic audit and physical-candidate chooser below.
                # The final plan is still parsed strictly before it can ship.
                allow_constraint_draft=True,
            )
            selected = {
                value for value in selected if not (start_i <= value < end_i)
            }
            selected.update(int(value) for value in parsed.get("caption_ends", []))

        final_ids = [f"B{value + 1}" for value in sorted(selected)]
        final_raw = json.dumps(
            {"caption_ends": final_ids},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        final_markup, final_result = parse_and_materialize(
            final_raw,
            allow_constraint_draft=True,
        )
        final_errors = list(
            (final_result.get("validation") or {}).get("errors") or []
        )
        remaining_windows = _caption_local_repair_windows(
            final_result,
            caption_tokens,
            layout_capacity,
            style=style,
            width=width,
            height=height,
        )
        if final_errors or remaining_windows:
            if repair_pass >= 1 and final_errors:
                # Free-form boundary generation has already failed twice (the
                # full draft plus a focused local pass). Stop asking the model
                # to count arbitrary B ids. Enumerate only physically legal
                # plans and let Pro choose their semantics. A selected repair
                # can expose a neighbouring overflow, so repeat the same
                # deterministic audit/choice loop a few times instead of
                # silently accepting an invalid plan.
                candidate_result = final_result
                candidate_raw = final_raw
                candidate_markup = final_markup
                candidate_traces: list[dict[str, Any]] = []
                candidate_sources: list[dict[str, Any]] = []
                candidate_usage = _empty_usage()
                candidate_latency_ms = 0
                candidate_api_calls = 0
                candidate_errors = list(final_errors)
                for _candidate_pass in range(4):
                    candidate_captions = list(
                        candidate_result.get("captions") or []
                    )
                    final_audit = detect_caption_sequence_risks(
                        caption_tokens,
                        candidate_captions,
                        hard_width_px=float(
                            layout_capacity.get("hard_width_px") or 0.0
                        ),
                    )
                    hard_issues = [
                        issue
                        for issue in list(
                            final_audit.get("actionable_issues") or []
                        )
                        if _is_hard_caption_issue(issue)
                    ]
                    if not hard_issues:
                        candidate_markup, candidate_result = (
                            parse_and_materialize(candidate_raw)
                        )
                        candidate_errors = []
                        break
                    candidate_repair = repair_caption_sequence_batch(
                        caption_tokens,
                        candidate_captions,
                        hard_issues,
                        base_url=base_url,
                        api_key=api_key,
                        model=reasoning_model or fast_model,
                        reasoning_model=None,
                        timeout=min(timeout, 120.0),
                        reasoning_effort="medium",
                        layout=layout_capacity,
                        style=style,
                        width=width,
                        height=height,
                        forbidden_boundary_ends=protected_breaks,
                    )
                    candidate_sources.append(
                        dict(candidate_repair.get("request_source") or {})
                    )
                    candidate_traces.extend(
                        list(candidate_repair.get("decision_traces") or [])
                    )
                    repair_usage = dict(candidate_repair.get("usage") or {})
                    candidate_usage = {
                        key: int(candidate_usage.get(key, 0) or 0)
                        + int(repair_usage.get(key, 0) or 0)
                        for key in (
                            "prompt_tokens",
                            "completion_tokens",
                            "total_tokens",
                        )
                    }
                    candidate_latency_ms += int(
                        candidate_repair.get("latency_ms") or 0
                    )
                    candidate_api_calls += int(
                        candidate_repair.get("api_calls") or 0
                    )
                    if candidate_repair.get("failures"):
                        raise ValueError(
                            "物理合法候选选择失败："
                            + str(candidate_repair["failures"][:3])
                        )
                    refined = apply_caption_sequence_repairs(
                        caption_tokens,
                        candidate_captions,
                        candidate_repair,
                        layout=layout_capacity,
                        style=style,
                        width=width,
                        height=height,
                    )
                    selected_ids = [
                        f"B{int(caption['source_indices'][-1]) + 1}"
                        for caption in refined[:-1]
                    ]
                    candidate_raw = json.dumps(
                        {"caption_ends": selected_ids},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    candidate_markup, candidate_result = parse_and_materialize(
                        candidate_raw,
                        allow_constraint_draft=True,
                    )
                    candidate_errors = list(
                        (candidate_result.get("validation") or {}).get(
                            "errors"
                        )
                        or []
                    )
                if candidate_errors:
                    raise ValueError(
                        "物理合法候选选择后仍未通过硬约束："
                        + "；".join(candidate_errors)
                    )
                candidate_trace = {
                    "stage": "Pro · 物理合法字幕候选选择",
                    "model": reasoning_model or fast_model,
                    "latency_ms": candidate_latency_ms,
                    "usage": candidate_usage,
                    "raw_response": json.dumps(
                        {"passes": candidate_traces},
                        ensure_ascii=False,
                    ),
                    "finish_reason": "physical_candidate_selection",
                    "attempt_count": candidate_api_calls,
                    "request_attempts": candidate_traces,
                    "empty_response_retries": 0,
                }
                merged_trace = _merge_markdown_stage_trace(
                    repair_trace,
                    candidate_trace,
                    repair_reason="；".join(final_errors),
                    repair_category="hard_validation",
                )
                return (
                    candidate_raw,
                    merged_trace,
                    candidate_markup,
                    candidate_result,
                    windows,
                    repair_source
                    + "\n\n--- 物理合法候选选择 ---\n"
                    + json.dumps(candidate_sources, ensure_ascii=False),
                )
            if repair_pass >= 2:
                # These remaining windows are semantic advisories only. Pro
                # has already made the final semantic choice and the strict
                # physical checks above passed, so the program must not veto
                # it with local language heuristics.
                final_markup, final_result = parse_and_materialize(final_raw)
                return (
                    final_raw,
                    repair_trace,
                    final_markup,
                    final_result,
                    windows,
                    repair_source,
                )
            (
                second_raw,
                second_trace,
                second_markup,
                second_result,
                second_windows,
                second_source,
            ) = request_local_repairs(
                final_markup,
                final_result,
                repair_pass=repair_pass + 1,
            )
            merged_trace = _merge_markdown_stage_trace(
                repair_trace,
                second_trace,
                repair_reason="；".join(final_errors),
                repair_category="hard_validation",
            )
            return (
                second_raw,
                merged_trace,
                second_markup,
                second_result,
                [*windows, *second_windows],
                repair_source + "\n\n--- 第二轮剩余窗口 ---\n" + second_source,
            )
        final_markup, final_result = parse_and_materialize(final_raw)
        return (
            final_raw,
            repair_trace,
            final_markup,
            final_result,
            windows,
            repair_source,
        )

    def request_chunked_boundaries() -> tuple[
        str, dict[str, Any], dict[str, Any], dict[str, Any], str, int
    ]:
        selected_ids: list[str] = []
        chunk_traces: list[dict[str, Any]] = []
        first_chunk_error = ""
        chunk_retry_count = 0
        total_usage = _empty_usage()
        total_latency = 0
        total_attempts = 0
        for chunk_index, (start_i, end_i) in enumerate(chunk_ranges, start=1):
            owned = caption_tokens[start_i : end_i + 1]
            local_forbidden = {
                index - start_i
                for index in protected_breaks
                if start_i <= index <= end_i
            }
            owned_text, owned_map = build_caption_boundary_source(
                owned,
                pause_marker_ms=80,
                forbidden_after_indices=local_forbidden,
                boundary_index_offset=start_i,
                include_terminal_boundary=end_i + 1 < len(caption_tokens),
            )
            before = "".join(
                str(token.get("text") or "")
                for token in caption_tokens[
                    max(0, start_i - CAPTION_CHUNK_CONTEXT_TOKENS) : start_i
                ]
            )
            after = "".join(
                str(token.get("text") or "")
                for token in caption_tokens[
                    end_i + 1 : end_i + 1 + CAPTION_CHUNK_CONTEXT_TOKENS
                ]
            )
            terminal_id = f"B{end_i + 1}" if end_i + 1 < len(caption_tokens) else ""
            owned_visible = visible_caption_character_count(
                "".join(str(token.get("text") or "") for token in owned)
            )
            chunk_source = (
                f"协议：{protocol}；这是超长文稿的第 {chunk_index}/{len(chunk_ranges)} 块。\n"
                f"本块共有 {owned_visible} 个可见字符。\n"
                f"硬约束：每条最多 {MAX_AUTO_CAPTION_CHARACTERS} 个可见字符。\n"
                f"只读前文（不得为它返回边界）：{before or '无'}\n"
                f"本块负责正文：{owned_text}\n"
                f"只读后文（不得为它返回边界）：{after or '无'}\n"
                + (
                    f"必须把 {terminal_id} 作为本块最后一个 caption_ends，"
                    "以保证与下一块安全衔接。\n"
                    if terminal_id
                    else ""
                )
                + "只能返回本块负责正文中已有的 B 编号。"
            )

            def parse_chunk(raw: str) -> tuple[dict[str, Any], dict[str, Any]]:
                parsed = parse_caption_boundary_ids(raw, owned_map)
                failures = list(parsed.get("line_failures") or [])
                if terminal_id and (
                    not parsed.get("selected_boundary_ids")
                    or parsed["selected_boundary_ids"][-1] != terminal_id
                ):
                    failures.append(
                        {
                            "line_id": terminal_id,
                            "reason": "分块结果必须以负责范围的终止边界结束",
                        }
                    )
                if failures:
                    raise ValueError(
                        "；".join(
                            f"{row.get('line_id') or '响应'}：{row.get('reason') or '格式错误'}"
                            for row in failures
                        )
                    )
                local_ends = [
                    int(value) - start_i
                    for value in parsed.get("caption_ends", [])
                ]
                if terminal_id and local_ends and local_ends[-1] == len(owned) - 1:
                    local_ends.pop()
                materialized = _materialize_exact_markdown_captions(
                    local_ends,
                    owned,
                    layout_capacity,
                    style=style,
                    width=width,
                    height=height,
                    forbidden_after_indices=local_forbidden,
                    reject_obvious_boundary_errors=False,
                    allow_constraint_draft=False,
                )
                return parsed, materialized

            raw, trace = call_markdown_model(
                base_url,
                api_key=api_key,
                model=caption_model,
                system_prompt=caption_prompt,
                source_text=chunk_source,
                timeout=timeout,
                reasoning_effort="disabled",
                stage=f"{caption_stage}（长文块 {chunk_index}）",
                empty_retries=1,
            )
            try:
                parsed, _ = parse_chunk(raw)
            except ValueError as exc:
                error = str(exc)
                if not first_chunk_error:
                    first_chunk_error = error
                repair_source = (
                    "上一次分块结果没有通过硬约束。请返回本块完整替换结果，不要解释。\n"
                    f"全部错误：\n- {error}\n\n"
                    f"上一次结果：\n{raw}\n\n"
                    f"本块完整原输入：\n{chunk_source}"
                )
                raw, retry_trace = call_markdown_model(
                    base_url,
                    api_key=api_key,
                    model=caption_model,
                    system_prompt=caption_prompt,
                    source_text=repair_source,
                    timeout=timeout,
                    reasoning_effort="disabled",
                    stage=f"{caption_stage}完整重试（长文块 {chunk_index}）",
                    empty_retries=1,
                )
                trace = _merge_markdown_stage_trace(
                    trace,
                    retry_trace,
                    repair_reason=error,
                    repair_category="hard_validation",
                )
                chunk_retry_count += 1
                try:
                    parsed, _ = parse_chunk(raw)
                except ValueError as retry_exc:
                    raise ValueError(
                        f"Flash 字幕断句第 {chunk_index} 块完整重试后仍未通过硬约束："
                        + str(retry_exc)
                    ) from retry_exc
            selected_ids.extend(parsed.get("selected_boundary_ids") or [])
            chunk_traces.append(
                {
                    **trace,
                    "chunk_index": chunk_index,
                    "chunk_count": len(chunk_ranges),
                    "responsible_range": [start_i, end_i],
                    "source_text": chunk_source,
                }
            )
            total_latency += int(trace.get("latency_ms") or 0)
            total_attempts += int(trace.get("attempt_count") or 0)
            for key in total_usage:
                total_usage[key] += int((trace.get("usage") or {}).get(key) or 0)
        combined_raw = json.dumps(
            {"caption_ends": selected_ids},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        parsed, materialized = parse_and_materialize(combined_raw)
        combined_trace = {
            "stage": f"{caption_stage}（长文分块）",
            "model": caption_model,
            "latency_ms": total_latency,
            "usage": total_usage,
            "raw_response": combined_raw,
            "finish_reason": "chunked",
            "attempt_count": total_attempts,
            "request_attempts": chunk_traces,
            "empty_response_retries": 0,
            "chunk_count": len(chunk_ranges),
        }
        return (
            combined_raw,
            combined_trace,
            parsed,
            materialized,
            first_chunk_error,
            chunk_retry_count,
        )

    cached = _read_cache(cache_dir, cache_key)
    cache_hit = False
    caption_raw = ""
    caption_trace: dict[str, Any] = {}
    caption_markup: dict[str, Any]
    caption_result: dict[str, Any]
    if cached is not None and cached.get("status") == "ok":
        cached_ids = list(cached.get("selected_boundary_ids") or [])
        caption_raw = json.dumps(
            {"caption_ends": cached_ids},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        try:
            caption_markup, caption_result = parse_and_materialize(caption_raw)
            cache_hit = True
            caption_trace = {
                "stage": caption_stage,
                "model": caption_model,
                "latency_ms": 0,
                "usage": _empty_usage(),
                "raw_response": caption_raw,
                "finish_reason": "cache",
                "attempt_count": 0,
                "request_attempts": [],
                "empty_response_retries": 0,
                "cache_hit": True,
            }
        except ValueError:
            cached = None

    first_error = ""
    retry_source = ""
    retry_count = 0
    overflow_repair_source = ""
    overflow_repair_count = 0
    if not cache_hit:
        if len(chunk_ranges) > 1:
            (
                caption_raw,
                caption_trace,
                caption_markup,
                caption_result,
                first_error,
                retry_count,
            ) = request_chunked_boundaries()
        else:
            caption_raw, caption_trace = call_markdown_model(
                base_url,
                api_key=api_key,
                model=caption_model,
                system_prompt=caption_prompt,
                source_text=caption_source,
                timeout=timeout,
                reasoning_effort="disabled",
                stage=caption_stage,
                empty_retries=1,
            )
            try:
                caption_markup, caption_result = parse_and_materialize(caption_raw)
            except ValueError as exc:
                first_error = str(exc)
                if (
                    isinstance(exc, _CaptionBoundaryConstraintError)
                    and exc.repair_mode == "additional_boundaries"
                ):
                    try:
                        draft_markup, draft_result = parse_and_materialize(
                            caption_raw,
                            allow_constraint_draft=True,
                        )
                        (
                            caption_raw,
                            addition_trace,
                            caption_markup,
                            caption_result,
                            overflow_repair_source,
                        ) = request_overflow_additions(draft_markup, draft_result)
                    except ValueError as addition_exc:
                        failed_addition_trace = getattr(addition_exc, "trace", None)
                        failed_addition_source = str(
                            getattr(addition_exc, "source_text", "") or ""
                        )
                        failed_caption_trace = caption_trace
                        if isinstance(failed_addition_trace, dict):
                            failed_caption_trace = _merge_markdown_stage_trace(
                                caption_trace,
                                failed_addition_trace,
                                repair_reason=first_error,
                                repair_category="character_overflow",
                            )
                        failure = ValueError(
                            "Pro 字幕超过11字补断点后仍未通过硬约束："
                            + str(addition_exc)
                        )
                        failure.trace = {
                            **failed_caption_trace,
                            "source_text": caption_source,
                            "first_validation_error": first_error,
                            "overflow_repair_source": failed_addition_source,
                            "overflow_repair_count": 1,
                            "caption_protocol": protocol,
                        }
                        raise failure from addition_exc
                    overflow_repair_count = 1
                    caption_trace = _merge_markdown_stage_trace(
                        caption_trace,
                        addition_trace,
                        repair_reason=first_error,
                        repair_category="character_overflow",
                    )
                    # The additional-boundary response is the only repair for
                    # a structurally valid plan. Do not rewrite the full plan or
                    # enter legacy candidate/window selection afterward.
                    exc = None
                if exc is None:
                    pass
                else:
                    retry_source = (
                        "上一次 caption-boundaries-v1 结果没有通过确定性硬约束。"
                        "请重新阅读完整原文并返回一份完整替换结果，不要只返回增量，不要解释。\n"
                        f"全部错误：\n- {first_error}\n\n"
                        f"上一次结果：\n{caption_raw}\n\n"
                        f"完整原输入：\n{caption_source}"
                    )
                    repaired_raw, repaired_trace = call_markdown_model(
                        base_url,
                        api_key=api_key,
                        model=caption_model,
                        system_prompt=caption_prompt,
                        source_text=retry_source,
                        timeout=timeout,
                        reasoning_effort="disabled",
                        stage=f"{caption_stage}完整重试",
                        empty_retries=1,
                    )
                    retry_count = 1
                    caption_trace = _merge_markdown_stage_trace(
                        caption_trace,
                        repaired_trace,
                        repair_reason=first_error,
                        repair_category="hard_validation",
                    )
                    caption_raw = repaired_raw
                    try:
                        caption_markup, caption_result = parse_and_materialize(caption_raw)
                    except ValueError as retry_exc:
                        failure = ValueError(
                            "Pro 字幕断句完整重试后仍未通过硬约束："
                            + str(retry_exc)
                        )
                        failure.trace = {
                            **caption_trace,
                            "source_text": caption_source,
                            "first_validation_error": first_error,
                            "full_retry_count": retry_count,
                            "caption_protocol": protocol,
                        }
                        raise failure from retry_exc

        _write_cache(
            cache_dir,
            cache_key,
            {
                "status": "ok",
                "protocol": protocol,
                "selected_boundary_ids": list(
                    caption_markup.get("selected_boundary_ids") or []
                ),
                "prompt_version": MARKDOWN_CAPTION_PROMPT_VERSION,
                "model": caption_model,
            },
        )

    original_index = {
        str(token.get("id") or ""): index
        for index, token in enumerate(source_tokens)
    }
    for caption in caption_result.get("captions", []):
        indices = [
            original_index[str(token_id)]
            for token_id in caption.get("token_ids", [])
            if str(token_id) in original_index
        ]
        if indices:
            caption["source_indices"] = [indices[0], indices[-1]]

    caption_validation = dict(caption_result.get("validation") or {})
    caption_validation.update(
        {
            "valid": True,
            "errors": [],
            "protocol": protocol,
            "caption_request_count": int(caption_trace.get("attempt_count") or 0),
            "caption_chunk_count": len(chunk_ranges),
            "protocol_normalization": str(
                caption_markup.get("protocol_normalization") or ""
            ),
            "full_retry_count": retry_count,
            "overflow_repair_count": overflow_repair_count,
            "first_validation_error": first_error,
            "final_plan_cache_hit": cache_hit,
            "lexical_boundary_source": lexical_boundary_source,
            "boundary_source": protocol,
            "local_boundary_repairs": 0,
            "global_boundary_repairs": 0,
            "batched_boundary_repairs": 0,
            "remaining_soft_risks": [],
            "caption_repair_diagnostics": {
                "strategy": (
                    "ai_character_limit_additions"
                    if overflow_repair_count
                    else "full_plan_only"
                ),
                "windows": [],
            },
        }
    )
    caption_result["validation"] = caption_validation
    caption_result["pipeline_version"] = protocol
    caption_result["prompt_version"] = MARKDOWN_CAPTION_PROMPT_VERSION
    caption_result["raw_markdown"] = caption_raw if include_debug else ""
    caption_result["usage"] = caption_trace.get("usage") or {}
    caption_result["api_calls"] = int(caption_trace.get("attempt_count") or 0)
    caption_result["attempt_count"] = caption_result["api_calls"]
    caption_result["latency_ms"] = int(caption_trace.get("latency_ms") or 0)
    caption_result["model"] = caption_model
    caption_result.setdefault("layout_decision", {}).update(
        {"status": "ai", "source": protocol}
    )

    deleted_ids = {
        str(token_id)
        for row in deletions
        for token_id in row.get("token_ids", [])
    }
    semantic_failures = list(semantic_markup.get("line_failures") or [])
    semantic_status = "passed"
    semantic_validation = {
        "valid": True,
        "errors": [],
        "token_coverage": 1.0,
        "deleted_token_count": len(deleted_ids),
        "retained_token_count": len(retained_tokens),
        "line_failures": semantic_failures,
        "initial_semantic_risks": semantic_risks_initial,
        "semantic_risk_warnings": semantic_risks_initial,
        "semantic_risk_fallbacks": [],
        "rejected_risky_deletions": 0,
    }
    semantic_result = {
        "version": MARKDOWN_PROTOCOL_VERSION,
        "status": "ok",
        "prompt_version": MARKDOWN_SEMANTIC_PROMPT_VERSION,
        "source": {
            "format": MARKDOWN_PROTOCOL_VERSION,
            "token_count": len(source_tokens),
            "line_count": len(semantic_lines),
        },
        "candidates": deletions,
        "reviews": [],
        "correction_candidates": corrections,
        "corrections": corrections,
        "verified_deletions": deletions,
        "delete_ranges": deletions,
        "deletion_candidates": deletions,
        "rejected_operations": [],
        "uncertain_operations": [],
        "validation": semantic_validation,
        "normalized_operations": list(
            semantic_markup.get("normalized_operations") or []
        ),
        "semantic_quality_status": semantic_status,
        "uncertain_operation_count": 0,
        "critical_uncertain_count": 0,
        "window_failures": semantic_failures,
        "usage": semantic_trace.get("usage") or {},
        "api_calls": int(semantic_trace.get("attempt_count") or 0),
        "latency_ms": int(semantic_trace.get("latency_ms") or 0),
        "models": {
            "semantic_markdown": "" if caption_only else reasoning_model or fast_model,
            "caption_markdown": caption_model,
        },
    }
    if include_debug:
        semantic_result["debug_source"] = {
            "lines": semantic_lines,
            "raw_markdown": semantic_raw,
        }

    total_usage = {
        key: int((semantic_trace.get("usage") or {}).get(key, 0) or 0)
        + int((caption_trace.get("usage") or {}).get(key, 0) or 0)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    validation = {
        **caption_validation,
        "token_coverage": 1.0,
        "caption_coverage": 1.0,
        "semantic_line_failures": semantic_failures,
        "caption_line_failures": [],
        "semantic_risk_warnings": semantic_risks_initial,
        "semantic_risk_fallbacks": [],
        "rejected_risky_deletions": 0,
    }
    debug_stages = [
        *(
            []
            if caption_only
            else [
                {
                    "order": 1,
                    "stage": "Pro · 语义编辑",
                    "model": reasoning_model or fast_model,
                    "thinking": "enabled",
                    "user_message": markdown_source(semantic_lines),
                }
            ]
        ),
        {
            "order": 1 if caption_only else 2,
            "stage": caption_stage,
            "model": caption_model,
            "thinking": "disabled",
            "system_prompt": caption_prompt,
            "prompt_version": MARKDOWN_CAPTION_PROMPT_VERSION,
            "user_message": caption_source,
            "raw_response": caption_trace.get("request_attempts", []),
        },
    ]
    if retry_source:
        debug_stages.append(
            {
                "order": 2 if caption_only else 3,
                "stage": f"{caption_stage}完整重试",
                "model": caption_model,
                "thinking": "disabled",
                "system_prompt": caption_prompt,
                "prompt_version": MARKDOWN_CAPTION_PROMPT_VERSION,
                "user_message": retry_source,
            }
        )
    if overflow_repair_source:
        debug_stages.append(
            {
                "order": 2 if caption_only else 3,
                "stage": "Pro · 字幕11字补断点",
                "model": caption_model,
                "thinking": "disabled",
                "system_prompt": caption_prompt,
                "prompt_version": MARKDOWN_CAPTION_PROMPT_VERSION,
                "user_message": overflow_repair_source,
            }
        )
    return {
        **caption_result,
        "status": "ok",
        "pipeline_version": MARKDOWN_PROTOCOL_VERSION,
        "caption_protocol": protocol,
        "semantic_schema_version": MARKDOWN_PROTOCOL_VERSION,
        "prompt_version": (
            f"{MARKDOWN_SEMANTIC_PROMPT_VERSION}+"
            f"{MARKDOWN_CAPTION_PROMPT_VERSION}+{MARKDOWN_TOKEN_BINDING_VERSION}"
        ),
        "semantic_decisions": semantic_result,
        "corrections": corrections,
        "correction_candidates": corrections,
        "deletion_candidates": deletions,
        "delete_ranges": deletions,
        "verified_deletions": deletions,
        "rejected_operations": [],
        "uncertain_operations": [],
        "uncertain_operation_count": 0,
        "critical_uncertain_count": 0,
        "semantic_quality_status": semantic_status,
        "quality_status": semantic_status,
        "validation": validation,
        "usage": total_usage,
        "api_calls": int(semantic_trace.get("attempt_count") or 0)
        + int(caption_trace.get("attempt_count") or 0),
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "models": semantic_result["models"],
        "decision_traces": [semantic_trace, caption_trace] if include_debug else [],
        "debug_request": (
            {
                "protocol": protocol,
                "stages": debug_stages,
                "layout_validation": layout_capacity,
                "cache_key": cache_key,
                "cache_hit": cache_hit,
                "first_validation_error": first_error,
            }
            if include_debug
            else {}
        ),
    }


def _analyze_anchored_markdown(
    tokens: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    fast_model: str,
    reasoning_model: str,
    timeout: float,
    layout: dict[str, Any] | None,
    style: dict[str, Any] | None,
    width: int | None,
    height: int | None,
    include_debug: bool,
    semantic_prompts: dict[str, str],
    cache_dir: str | Path | None,
    caption_only: bool = False,
    business_terms: list[str] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    semantic_trace: dict[str, Any] = {}
    caption_trace: dict[str, Any] = {}
    semantic_risks_initial: list[dict[str, Any]] = []
    try:
        semantic_lines = build_markdown_lines(
            tokens,
            prefix="M",
            max_characters=120,
            pause_marker_ms=SEMANTIC_PAUSE_MARKER_MS,
            split_on_utterance=False,
            split_on_long_pause=True,
            pause_split_ms=SEMANTIC_LINE_SPLIT_PAUSE_MS,
            min_characters_before_pause_break=48,
            include_terminal_pause_marker=True,
            capacity_slack_characters=SEMANTIC_LINE_CAPACITY_SLACK,
        )
        semantic_prompt = str(
            semantic_prompts.get("markdown_semantic") or SEMANTIC_MARKDOWN_PROMPT
        )
        semantic_source = (
            "以下是完整口播。请逐行返回带标记文案：\n"
            + markdown_source(semantic_lines)
        )
        semantic_cache_key = _cache_key(
            f"{MARKDOWN_SEMANTIC_PROMPT_VERSION}:intermediate",
            reasoning_model or fast_model,
            {"system_prompt": semantic_prompt, "source_text": semantic_source},
        )
        cached_semantic = (
            {"caption_only": True}
            if caption_only
            else _read_cache(cache_dir, semantic_cache_key)
        )
        if caption_only:
            semantic_raw = markdown_source(semantic_lines)
            semantic_markup = parse_semantic_markdown(
                semantic_raw, semantic_lines, tokens
            )
            semantic_trace = {
                "stage": "已验证文稿",
                "model": "",
                "latency_ms": 0,
                "usage": _empty_usage(),
                "raw_response": semantic_raw,
                "finish_reason": "caption_only",
                "attempt_count": 0,
                "request_attempts": [],
                "empty_response_retries": 0,
                "cache_hit": False,
            }
        elif cached_semantic is not None:
            semantic_raw = str(cached_semantic.get("raw_response") or "")
            # Parsed operations contain task-local token IDs. The same spoken
            # text can receive different utterance IDs on another ASR run, so
            # only the model's anchored text response is reusable. Rebind it
            # against the current immutable token list on every cache hit.
            semantic_markup = parse_semantic_markdown(
                semantic_raw, semantic_lines, tokens
            )
            semantic_trace = {
                "stage": "语义编辑",
                "model": reasoning_model or fast_model,
                "latency_ms": 0,
                "usage": _empty_usage(),
                "raw_response": semantic_raw,
                "finish_reason": "cache",
                "attempt_count": 0,
                "request_attempts": [],
                "empty_response_retries": 0,
                "cache_hit": True,
            }
        else:
            semantic_raw, semantic_trace = call_markdown_model(
                base_url,
                api_key=api_key,
                model=reasoning_model or fast_model,
                system_prompt=semantic_prompt,
                source_text=semantic_source,
                timeout=timeout,
                reasoning_effort="medium",
                stage="语义编辑",
                empty_retries=1,
            )
            semantic_markup = parse_semantic_markdown(
                semantic_raw, semantic_lines, tokens
            )
        semantic_failures = list(semantic_markup.get("line_failures") or [])
        if semantic_failures:
            repair_errors = [
                f"{row.get('line_id') or '未知行'}：{row.get('reason') or '格式错误'}"
                for row in semantic_failures
            ]
            semantic_repair_source = _markdown_structure_repair_source(
                original_source=semantic_source,
                previous_response=semantic_raw,
                errors=repair_errors,
                stage="语义编辑",
            )
            repaired_raw, repaired_trace = call_markdown_model(
                base_url,
                api_key=api_key,
                model=reasoning_model or fast_model,
                system_prompt=semantic_prompt,
                source_text=semantic_repair_source,
                timeout=timeout,
                reasoning_effort="medium",
                stage="语义编辑格式修复",
                empty_retries=1,
            )
            semantic_trace = _merge_markdown_stage_trace(
                semantic_trace,
                repaired_trace,
                repair_reason="；".join(repair_errors[:8]),
            )
            semantic_raw = repaired_raw
            semantic_markup = parse_semantic_markdown(
                semantic_raw, semantic_lines, tokens
            )
            semantic_failures = list(semantic_markup.get("line_failures") or [])
        if semantic_failures:
            details = "；".join(
                f"{row.get('line_id') or '未知行'}：{row.get('reason') or '格式错误'}"
                for row in semantic_failures[:8]
            )
            raise ValueError(f"语义编辑格式修复后仍无法精确执行：{details}")
        semantic_risks_initial = detect_semantic_markup_risks(
            semantic_markup, tokens
        )
        # Local heuristics can describe suspicious shapes for diagnostics, but
        # they do not understand the spoken meaning. Once Pro returns a
        # structurally exact token edit, deterministic code must not rejudge or
        # roll it back merely because the span crosses a pause or resembles a
        # protected pattern.
        if cached_semantic is None:
            _write_cache(
                cache_dir,
                semantic_cache_key,
                {
                    "status": "ok",
                    "raw_response": semantic_raw,
                    "prompt_version": MARKDOWN_SEMANTIC_PROMPT_VERSION,
                    "model": reasoning_model or fast_model,
                },
            )
        deletions = list(semantic_markup.get("deletions") or [])
        corrections = list(semantic_markup.get("corrections") or [])
        deleted_ids = {
            str(token_id)
            for row in deletions
            for token_id in row.get("token_ids", [])
        }
        correction_text_by_id = {
            str(token_id): str(replacement)
            for row in corrections
            for token_id, replacement in zip(
                row.get("token_ids", []),
                row.get("replacement_token_texts", []),
                strict=False,
            )
        }
        retained: list[dict[str, Any]] = []
        for token in tokens:
            token_id = str(token.get("id") or "")
            if token_id in deleted_ids:
                continue
            copied = dict(token)
            if token_id in correction_text_by_id:
                copied["text"] = correction_text_by_id[token_id]
            if str(copied.get("text") or ""):
                retained.append(copied)
        if not retained:
            raise ValueError("Markdown 语义编辑后没有可保留 token")

        return _finalize_caption_boundaries_v1(
            source_tokens=tokens,
            retained_tokens=retained,
            semantic_lines=semantic_lines,
            semantic_markup=semantic_markup,
            semantic_raw=semantic_raw,
            semantic_trace=semantic_trace,
            semantic_risks_initial=semantic_risks_initial,
            deletions=deletions,
            corrections=corrections,
            base_url=base_url,
            api_key=api_key,
            fast_model=fast_model,
            reasoning_model=reasoning_model,
            timeout=timeout,
            layout=layout,
            style=style,
            width=width,
            height=height,
            include_debug=include_debug,
            caption_only=caption_only,
            business_terms=list(business_terms or []),
            semantic_prompts=semantic_prompts,
            cache_dir=cache_dir,
            started=started,
        )

        physical, caption_tokens = build_holistic_request(
            retained, layout=layout, style=style, width=width, height=height
        )
        request_input = build_anchored_request(physical, caption_tokens)
        protected_caption_breaks, lexical_boundary_source = _lexical_protected_breaks(
            [str(token.get("text") or "") for token in caption_tokens],
            business_terms,
        )
        boundary_transcript, caption_boundary_map = build_caption_boundary_source(
            caption_tokens,
            pause_marker_ms=80,
            forbidden_after_indices=protected_caption_breaks,
        )
        caption_source = (
            "以下是已经清理的完整口播。文字不可改写；只选择其中已有的 B 编号作为最终字幕边界：\n"
            + boundary_transcript
        )
        caption_prompt = str(
            semantic_prompts.get("markdown_caption") or CAPTION_MARKDOWN_PROMPT
        )
        caption_plan_cache_key = _cache_key(
            (
                f"{MARKDOWN_CAPTION_PROMPT_VERSION}:"
                f"{CAPTION_SEQUENCE_BATCH_REPAIR_VERSION}:final-plan"
            ),
            fast_model or reasoning_model,
            {
                "caption_tokens": [
                    {
                        "text": str(token.get("text") or ""),
                        "start": token.get("start"),
                        "end": token.get("end"),
                        "pause_after_ms": token.get("pause_after_ms"),
                        "prosody_after": token.get("prosody_after"),
                    }
                    for token in caption_tokens
                ],
                "semantic_response_sha256": hashlib.sha256(
                    semantic_raw.encode("utf-8")
                ).hexdigest(),
                "caption_prompt": caption_prompt,
                "layout": request_input.get("layout") or {},
                "style": style or {},
                "width": width,
                "height": height,
            },
        )
        cached_caption_plan = _read_cache(cache_dir, caption_plan_cache_key)
        cached_end_indices = [
            int(value)
            for value in (
                (cached_caption_plan or {}).get("caption_end_indices") or []
            )
        ]
        boundary_id_by_end = {
            int(token_index): boundary_id
            for boundary_id, token_index in caption_boundary_map.items()
        }
        caption_plan_cache_hit = bool(
            cached_caption_plan is not None
            and cached_end_indices
            and all(end_i in boundary_id_by_end for end_i in cached_end_indices)
        )
        if caption_plan_cache_hit:
            caption_raw = "\n".join(
                boundary_id_by_end[end_i] for end_i in cached_end_indices
            )
            caption_trace = {
                "stage": "字幕断句",
                "model": fast_model or reasoning_model,
                "latency_ms": 0,
                "usage": _empty_usage(),
                "raw_response": caption_raw,
                "finish_reason": "final_plan_cache",
                "attempt_count": 0,
                "request_attempts": [],
                "empty_response_retries": 0,
                "cache_hit": True,
            }
        else:
            caption_raw, caption_trace = call_markdown_model(
                base_url,
                api_key=api_key,
                model=fast_model or reasoning_model,
                system_prompt=caption_prompt,
                source_text=caption_source,
                timeout=timeout,
                reasoning_effort="disabled",
                stage="字幕断句",
                empty_retries=1,
            )

        def parse_caption_response(
            raw: str,
            allowed_boundary_map: dict[str, int] | None = None,
        ) -> dict[str, Any]:
            markup = parse_caption_boundary_ids(
                raw,
                (
                    caption_boundary_map
                    if allowed_boundary_map is None
                    else allowed_boundary_map
                ),
            )
            line_failures = list(markup.get("line_failures") or [])
            if line_failures:
                details = "；".join(
                    f"{row.get('line_id') or '未知行'}：{row.get('reason') or '格式错误'}"
                    for row in line_failures[:8]
                )
                raise ValueError(f"字幕标记无法精确执行：{details}")
            return markup

        def materialize_caption_response(markup: dict[str, Any]) -> dict[str, Any]:
            ends = [int(value) for value in markup.get("caption_ends", [])]
            return _materialize_exact_markdown_captions(
                ends,
                caption_tokens,
                request_input.get("layout") or {},
                style=style,
                width=width,
                height=height,
                forbidden_after_indices=protected_caption_breaks,
                # The first Flash pass is a draft. Obvious semantic boundary
                # risks are repaired below with a small context-rich request;
                # rerunning the entire transcript made long videos less stable.
                reject_obvious_boundary_errors=False,
                # Length and pixel violations are materialized as a draft and
                # converted into scoped repair tasks below. They must not
                # trigger another whole-transcript boundary response.
                allow_constraint_draft=True,
            )

        caption_first_error = ""
        caption_global_repair_debugs: list[str] = []
        caption_global_repair_count = 0
        caption_markup: dict[str, Any] | None = None
        try:
            caption_markup = parse_caption_response(caption_raw)
            caption_result = materialize_caption_response(caption_markup)
        except ValueError as exc:
            caption_first_error = str(exc)
            addition_mode = (
                isinstance(exc, _CaptionBoundaryConstraintError)
                and exc.repair_mode == "additional_boundaries"
            )
            rejected_boundary_ids = (
                set(exc.rejected_boundary_ids)
                if isinstance(exc, _CaptionBoundaryConstraintError)
                else set()
            )
            repair_boundary_map = {
                boundary_id: token_index
                for boundary_id, token_index in caption_boundary_map.items()
                if boundary_id not in rejected_boundary_ids
            }
            repair_original_source = _without_caption_boundary_ids(
                caption_source,
                rejected_boundary_ids,
            )
            caption_repair_source = (
                _caption_boundary_addition_source(
                    original_source=repair_original_source,
                    previous_response=caption_raw,
                    errors=[caption_first_error],
                )
                if addition_mode
                else _caption_boundary_repair_source(
                    original_source=repair_original_source,
                    previous_response=caption_raw,
                    errors=[caption_first_error],
                )
            )
            caption_global_repair_debugs.append(caption_repair_source)
            caption_global_repair_count += 1
            repaired_caption_raw, repaired_caption_trace = call_markdown_model(
                base_url,
                api_key=api_key,
                model=fast_model or reasoning_model,
                system_prompt=caption_prompt,
                source_text=caption_repair_source,
                timeout=timeout,
                reasoning_effort="medium" if addition_mode else "disabled",
                stage="全片字幕统一修复",
                empty_retries=1,
            )
            caption_trace = _merge_markdown_stage_trace(
                caption_trace,
                repaired_caption_trace,
                repair_reason=caption_first_error,
            )
            caption_raw = repaired_caption_raw
            try:
                repaired_markup = parse_caption_response(
                    repaired_caption_raw,
                    repair_boundary_map,
                )
                if addition_mode and caption_markup is not None:
                    existing_ids = list(caption_markup.get("selected_boundary_ids") or [])
                    repaired_ids = list(
                        repaired_markup.get("selected_boundary_ids") or []
                    )
                    repeated_existing_ids = [
                        boundary_id
                        for boundary_id in repaired_ids
                        if boundary_id in existing_ids
                    ]
                    added_ids = [
                        boundary_id
                        for boundary_id in repaired_ids
                        if boundary_id not in existing_ids
                    ]
                    if not added_ids:
                        raise ValueError("字幕断句修复没有返回任何新增边界")
                    combined_ids = sorted(
                        [*existing_ids, *added_ids],
                        key=lambda boundary_id: caption_boundary_map[boundary_id],
                    )
                    caption_raw = "\n".join(combined_ids)
                    caption_markup = parse_caption_response(caption_raw)
                    caption_trace["repair_mode"] = "additional_boundaries"
                    caption_trace["repair_additions"] = added_ids
                    caption_trace["repair_repeated_existing_ids"] = (
                        repeated_existing_ids
                    )
                else:
                    caption_markup = repaired_markup
                    caption_trace["repair_mode"] = "complete_replacement"
                    caption_trace["repair_rejected_boundary_ids"] = sorted(
                        rejected_boundary_ids,
                        key=lambda boundary_id: caption_boundary_map.get(
                            boundary_id,
                            -1,
                        ),
                    )
                caption_result = materialize_caption_response(caption_markup)
            except ValueError as repair_exc:
                raise ValueError(
                    f"字幕断句修复后仍无法精确执行：{repair_exc}"
                ) from repair_exc

        sequence_audits: list[dict[str, Any]] = []
        sequence_repairs: list[dict[str, Any]] = []
        refined_captions = list(caption_result.get("captions") or [])
        caption_hard_width = float(
            (request_input.get("layout") or {}).get("hard_width_px") or 0.0
        )
        risk_audit = detect_caption_sequence_risks(
            caption_tokens,
            refined_captions,
            hard_width_px=caption_hard_width,
        )
        sequence_audits.append(risk_audit)
        actionable = (
            []
            if caption_plan_cache_hit
            else list(risk_audit.get("actionable_issues") or [])
        )
        caption_batch_repair: dict[str, Any] | None = None
        if actionable:
            caption_batch_repair = repair_caption_sequence_batch(
                caption_tokens,
                refined_captions,
                actionable,
                base_url=base_url,
                api_key=api_key,
                model=fast_model or reasoning_model,
                reasoning_model=reasoning_model,
                timeout=min(timeout, 120.0),
                reasoning_effort="disabled",
                layout=request_input.get("layout") or {},
                style=style,
                width=width,
                height=height,
            )
            sequence_repairs.append(caption_batch_repair)
            if caption_batch_repair.get("failures"):
                first_failure = dict(caption_batch_repair["failures"][0])
                failure_type = str(first_failure.get("error_type") or "")
                failure_label = {
                    "physical_path_unavailable": "字幕无物理路径",
                    "flash_protocol_failure": "Flash字幕选择协议失败",
                    "pro_escalation_failure": "Pro字幕疑难升级失败",
                    "external_dependency_failure": "字幕模型外部依赖失败",
                }.get(failure_type, "批量字幕修复失败")
                raise ValueError(
                    failure_label + "："
                    + str(caption_batch_repair["failures"][:3])
                )
            refined_captions = apply_caption_sequence_repairs(
                caption_tokens,
                refined_captions,
                caption_batch_repair,
                layout=request_input.get("layout") or {},
                style=style,
                width=width,
                height=height,
            )
            risk_audit = detect_caption_sequence_risks(
                caption_tokens,
                refined_captions,
                hard_width_px=caption_hard_width,
            )
            sequence_audits.append(risk_audit)
            remaining_issues = list(risk_audit.get("actionable_issues") or [])
            remaining_hard_issues = [
                issue
                for issue in remaining_issues
                if _is_hard_caption_issue(issue)
            ]
            if remaining_hard_issues:
                first_issue = remaining_hard_issues[0]
                raise ValueError(
                    "批量字幕修复后仍存在物理硬错误："
                    f"{first_issue.get('left', '')}｜{first_issue.get('right', '')}"
                )
            caption_result["captions"] = refined_captions
            caption_result["final_sentences"] = [
                dict(row) for row in refined_captions
            ]
            caption_result["semantic_breaks"] = [
                {
                    "after_i": int(row.get("source_indices", [0, 0])[-1]),
                    "confidence": 1.0,
                    "reason": "Flash 全片批量候选选择",
                }
                for row in refined_captions[:-1]
            ]
            caption_result.setdefault("validation", {}).update({
                "local_boundary_repairs": 0,
                "global_boundary_repairs": 0,
                "batched_boundary_repairs": len(
                    caption_batch_repair.get("repairs") or []
                ),
                "global_boundary_issue_count": len(actionable),
                "boundary_source": "ai_batched_validation_repair",
                "remaining_soft_risks": remaining_issues,
                "caption_repair_diagnostics": (
                    caption_batch_repair.get("diagnostics") or {}
                ),
            })
            actionable = []
        global_issue_count = 0
        while actionable and caption_global_repair_count < 2:
            global_issue_count += len(actionable)
            issue_errors = [
                (
                    f"{issue.get('repair_id') or '字幕问题'}："
                    f"{issue.get('reason') or issue.get('category') or '边界不合格'}；"
                    f"当前={issue.get('left', '')}"
                    + (
                        f"｜{issue.get('right', '')}"
                        if issue.get("right")
                        else ""
                    )
                )
                for issue in actionable
            ]
            caption_first_error = "；".join(issue_errors)
            caption_global_repair_debug = _caption_boundary_repair_source(
                original_source=caption_source,
                previous_response=caption_raw,
                errors=issue_errors,
            )
            caption_global_repair_debugs.append(caption_global_repair_debug)
            repaired_caption_raw, repaired_caption_trace = call_markdown_model(
                base_url,
                api_key=api_key,
                model=fast_model or reasoning_model,
                system_prompt=caption_prompt,
                source_text=caption_global_repair_debug,
                timeout=timeout,
                reasoning_effort="disabled",
                stage="全片字幕统一修复",
                empty_retries=1,
            )
            caption_trace = _merge_markdown_stage_trace(
                caption_trace,
                repaired_caption_trace,
                repair_reason=caption_first_error,
                repair_category="global_caption_validation",
            )
            caption_global_repair_count += 1
            caption_raw = repaired_caption_raw
            try:
                caption_markup = parse_caption_response(caption_raw)
                caption_result = materialize_caption_response(caption_markup)
            except ValueError as repair_exc:
                raise ValueError(
                    f"全片字幕统一修复后仍无法精确执行：{repair_exc}"
                ) from repair_exc
            refined_captions = list(caption_result.get("captions") or [])
            sequence_repairs.append(
                {
                    "mode": "global_full_replacement",
                    "issue_count": len(actionable),
                    "issues": actionable,
                }
            )
            risk_audit = detect_caption_sequence_risks(
                caption_tokens,
                refined_captions,
                hard_width_px=caption_hard_width,
            )
            sequence_audits.append(risk_audit)
            actionable = list(risk_audit.get("actionable_issues") or [])

        if actionable:
            first_issue = actionable[0]
            raise ValueError(
                "全片字幕统一修复两轮后仍不合格："
                f"{first_issue.get('left', '')}｜{first_issue.get('right', '')}"
            )
        if caption_global_repair_count and caption_batch_repair is None:
            caption_result.setdefault("validation", {}).update(
                {
                    "local_boundary_repairs": 0,
                    "global_boundary_repairs": caption_global_repair_count,
                    "global_boundary_issue_count": global_issue_count,
                    "boundary_source": "ai_global_validation_retry",
                }
            )
        caption_result.setdefault("validation", {}).update({
            "valid": True,
            "errors": [],
            "pixel_overflows": 0,
            "character_overflows": 0,
            "final_plan_cache_hit": caption_plan_cache_hit,
        })
        if not caption_plan_cache_hit:
            _write_cache(
                cache_dir,
                caption_plan_cache_key,
                {
                    "status": "ok",
                    "caption_end_indices": [
                        int(row.get("source_indices", [0, 0])[-1])
                        for row in refined_captions[:-1]
                    ],
                    "prompt_version": MARKDOWN_CAPTION_PROMPT_VERSION,
                    "repair_version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
                    "model": fast_model or reasoning_model,
                },
            )
        caption_result["sequence_audits"] = sequence_audits
        caption_result["sequence_repairs"] = sequence_repairs
        caption_batch_usage = (
            caption_batch_repair.get("usage") or {}
            if caption_batch_repair is not None
            else {}
        )
        caption_usage = {
            key: int((caption_trace.get("usage") or {}).get(key, 0) or 0)
            + int(caption_batch_usage.get(key, 0) or 0)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        caption_api_calls = int(caption_trace.get("attempt_count") or 0) + int(
            (caption_batch_repair or {}).get("api_calls") or 0
        )
        caption_latency_ms = int(caption_trace.get("latency_ms") or 0) + int(
            (caption_batch_repair or {}).get("latency_ms") or 0
        )
        caption_result.update(
            {
                "status": "ok",
                "pipeline_version": MARKDOWN_PROTOCOL_VERSION,
                "prompt_version": MARKDOWN_CAPTION_PROMPT_VERSION,
                "line_failures": caption_markup.get("line_failures", []),
                "line_count": caption_markup.get("line_count", 0),
                "raw_markdown": caption_raw if include_debug else "",
                "usage": caption_usage,
                "api_calls": caption_api_calls,
                "attempt_count": caption_api_calls,
                "structure_repair_count": int(
                    caption_trace.get("structure_repair_count") or 0
                ),
                "structure_repair_reason": caption_first_error,
                "latency_ms": caption_latency_ms,
                "model": fast_model or reasoning_model,
            }
        )
        caption_result.setdefault("validation", {})["lexical_boundary_source"] = (
            lexical_boundary_source
        )

        original_index = {
            str(token.get("id") or ""): index for index, token in enumerate(tokens)
        }
        for caption in caption_result.get("captions", []):
            indices = [
                original_index[str(token_id)]
                for token_id in caption.get("token_ids", [])
                if str(token_id) in original_index
            ]
            if indices:
                caption["source_indices"] = [indices[0], indices[-1]]

        semantic_failures = list(semantic_markup.get("line_failures") or [])
        caption_failures = list(caption_markup.get("line_failures") or [])
        semantic_status = "passed"
        semantic_validation = {
            "valid": True,
            "errors": [],
            "token_coverage": 1.0,
            "deleted_token_count": len(deleted_ids),
            "retained_token_count": len(retained),
            "line_failures": semantic_failures,
            "initial_semantic_risks": semantic_risks_initial,
            "semantic_risk_warnings": semantic_risks_initial,
            "semantic_risk_fallbacks": [],
            "rejected_risky_deletions": 0,
        }
        semantic_result = {
            "version": MARKDOWN_PROTOCOL_VERSION,
            "status": "ok",
            "prompt_version": MARKDOWN_SEMANTIC_PROMPT_VERSION,
            "source": {
                "format": MARKDOWN_PROTOCOL_VERSION,
                "token_count": len(tokens),
                "line_count": len(semantic_lines),
            },
            "candidates": deletions,
            "reviews": [],
            "correction_candidates": corrections,
            "corrections": corrections,
            "verified_deletions": deletions,
            "delete_ranges": deletions,
            "deletion_candidates": deletions,
            "rejected_operations": [],
            "uncertain_operations": [],
            "validation": semantic_validation,
            "normalized_operations": list(
                semantic_markup.get("normalized_operations") or []
            ),
            "semantic_quality_status": semantic_status,
            "uncertain_operation_count": 0,
            "critical_uncertain_count": 0,
            "window_failures": semantic_failures,
            "usage": semantic_trace.get("usage") or {},
            "api_calls": int(semantic_trace.get("attempt_count") or 0),
            "structure_repair_count": int(
                semantic_trace.get("structure_repair_count") or 0
            ),
            "semantic_risk_repair_count": int(
                semantic_trace.get("semantic_risk_repair_count") or 0
            ),
            "latency_ms": int(semantic_trace.get("latency_ms") or 0),
            "models": {
                "semantic_markdown": "" if caption_only else reasoning_model or fast_model,
                "caption_markdown": fast_model or reasoning_model,
            },
        }
        if include_debug:
            semantic_result["debug_source"] = {
                "lines": semantic_lines,
                "raw_markdown": semantic_raw,
            }

        semantic_usage = semantic_trace.get("usage") or {}
        caption_usage = caption_result.get("usage") or {}
        total_usage = {
            key: int(semantic_usage.get(key, 0) or 0)
            + int(caption_usage.get(key, 0) or 0)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        caption_validation = caption_result.get("validation") or {}
        validation = {
            "valid": bool(caption_validation.get("valid")),
            "errors": list(caption_validation.get("errors") or []),
            "token_coverage": 1.0,
            "caption_coverage": caption_validation.get("caption_coverage", 0),
            "pixel_overflows": caption_validation.get("pixel_overflows", 0),
            "character_overflows": caption_validation.get("character_overflows", 0),
            "hard_max_characters": int(
                caption_validation.get("hard_max_characters")
                or MAX_AUTO_CAPTION_CHARACTERS
            ),
            "boundary_source": caption_validation.get("boundary_source", "ai_only"),
            "lexical_boundary_source": caption_validation.get(
                "lexical_boundary_source", "unknown"
            ),
            "pruned_word_internal_boundaries": int(
                caption_validation.get("pruned_word_internal_boundaries", 0) or 0
            ),
            "local_boundary_repairs": int(
                caption_validation.get("local_boundary_repairs", 0) or 0
            ),
            "global_boundary_repairs": int(
                caption_validation.get("global_boundary_repairs", 0) or 0
            ),
            "batched_boundary_repairs": int(
                caption_validation.get("batched_boundary_repairs", 0) or 0
            ),
            "global_boundary_issue_count": int(
                caption_validation.get("global_boundary_issue_count", 0) or 0
            ),
            "remaining_soft_risks": list(
                caption_validation.get("remaining_soft_risks") or []
            ),
            "caption_repair_diagnostics": dict(
                caption_validation.get("caption_repair_diagnostics") or {}
            ),
            "final_plan_cache_hit": bool(
                caption_validation.get("final_plan_cache_hit")
            ),
            "semantic_line_failures": semantic_failures,
            "caption_line_failures": caption_failures,
            "semantic_risk_repairs": int(
                semantic_trace.get("semantic_risk_repair_count") or 0
            ),
            "semantic_risk_warnings": semantic_risks_initial,
            "semantic_risk_fallbacks": [],
            "rejected_risky_deletions": 0,
        }
        return {
            **caption_result,
            "status": "ok" if validation["valid"] else "failed",
            "pipeline_version": MARKDOWN_PROTOCOL_VERSION,
            "semantic_schema_version": MARKDOWN_PROTOCOL_VERSION,
            "prompt_version": (
                f"{MARKDOWN_SEMANTIC_PROMPT_VERSION}+{MARKDOWN_CAPTION_PROMPT_VERSION}"
                f"+{CAPTION_SEQUENCE_BATCH_REPAIR_VERSION}+{MARKDOWN_TOKEN_BINDING_VERSION}"
            ),
            "semantic_decisions": semantic_result,
            "corrections": corrections,
            "correction_candidates": corrections,
            "deletion_candidates": deletions,
            "delete_ranges": deletions,
            "verified_deletions": deletions,
            "rejected_operations": [],
            "uncertain_operations": [],
            "uncertain_operation_count": 0,
            "critical_uncertain_count": 0,
            "semantic_quality_status": semantic_status,
            "quality_status": semantic_status,
            "validation": validation,
            "usage": total_usage,
            "api_calls": int(semantic_trace.get("attempt_count") or 0)
            + caption_api_calls,
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "models": semantic_result["models"],
            "decision_traces": [
                semantic_trace,
                caption_trace,
                *(
                    list(caption_batch_repair.get("decision_traces") or [])
                    if caption_batch_repair is not None
                    else []
                ),
            ]
            if include_debug
            else [],
            "debug_request": (
                {
                    "protocol": MARKDOWN_PROTOCOL_VERSION,
                    "stages": [
                        *(
                            []
                            if caption_only
                            else [
                                {
                                    "order": 1,
                                    "stage": "Pro · 语义编辑",
                                    "model": reasoning_model or fast_model,
                                    "thinking": "enabled",
                                    "user_message": semantic_source,
                                }
                            ]
                        ),
                        {
                            "order": 1 if caption_only else 2,
                            "stage": "Flash · 最终字幕断句",
                            "model": fast_model or reasoning_model,
                            "thinking": "disabled",
                            "user_message": caption_source,
                        },
                        *[
                            {
                                "order": 3 + repair_index,
                                "stage": (
                                    "Flash · 全片字幕统一修复"
                                    f"（第{repair_index + 1}轮）"
                                ),
                                "model": fast_model or reasoning_model,
                                "thinking": "disabled",
                                "system_prompt": caption_prompt,
                                "prompt_version": MARKDOWN_CAPTION_PROMPT_VERSION,
                                "user_message": repair_source,
                            }
                            for repair_index, repair_source in enumerate(
                                caption_global_repair_debugs
                            )
                        ],
                        *(
                            [
                                {
                                    "order": 3 + len(caption_global_repair_debugs),
                                    "stage": "Flash · 全片问题批量重选",
                                    "model": fast_model or reasoning_model,
                                    "thinking": "disabled",
                                    "system_prompt": CAPTION_SEQUENCE_BATCH_REPAIR_PROMPT,
                                    "prompt_version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
                                    "user_message": json.dumps(
                                        {
                                            "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
                                            "source": caption_batch_repair.get(
                                                "request_source"
                                            )
                                            or {},
                                        },
                                        ensure_ascii=False,
                                    ),
                                }
                            ]
                            if caption_batch_repair is not None
                            else []
                        ),
                    ],
                    "layout_validation": request_input.get("layout") or {},
                }
                if include_debug
                else {}
            ),
        }
    except Exception as exc:
        failed_batch_repair = (
            caption_batch_repair
            if "caption_batch_repair" in locals()
            and isinstance(caption_batch_repair, dict)
            else {}
        )
        failure_trace = (
            dict(getattr(exc, "trace"))
            if isinstance(getattr(exc, "trace", None), dict)
            else {}
        )
        usage = {
            key: int((semantic_trace.get("usage") or {}).get(key, 0) or 0)
            + int((caption_trace.get("usage") or {}).get(key, 0) or 0)
            + int((failed_batch_repair.get("usage") or {}).get(key, 0) or 0)
            + int((failure_trace.get("usage") or {}).get(key, 0) or 0)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        return {
            **_empty_analysis(f"{exc.__class__.__name__}: {str(exc)[:1000]}"),
            "status": "failed",
            "pipeline_version": MARKDOWN_PROTOCOL_VERSION,
            "caption_protocol": "caption-boundaries-v1",
            "semantic_schema_version": MARKDOWN_PROTOCOL_VERSION,
            "prompt_version": (
                f"{MARKDOWN_SEMANTIC_PROMPT_VERSION}+{MARKDOWN_CAPTION_PROMPT_VERSION}"
                f"+{MARKDOWN_TOKEN_BINDING_VERSION}"
            ),
            "quality_status": "blocked",
            "semantic_quality_status": "blocked",
            "validation": {
                "valid": False,
                "errors": [str(exc)[:1000]],
                "caption_request_count": int(
                    failure_trace.get("attempt_count") or 0
                ),
                "full_retry_count": int(
                    failure_trace.get("full_retry_count") or 0
                ),
                "batched_boundary_repairs": int(
                    failure_trace.get("local_repair_count") or 0
                ),
                "first_validation_error": str(
                    failure_trace.get("first_validation_error") or ""
                ),
                "caption_repair_diagnostics": dict(
                    failed_batch_repair.get("diagnostics") or {}
                ),
            },
            "usage": usage,
            "api_calls": sum(
                int(row.get("attempt_count") or 0)
                for row in (semantic_trace, caption_trace, failure_trace)
                if row
            )
            + int(failed_batch_repair.get("api_calls") or 0),
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "decision_traces": [
                row
                for row in (semantic_trace, caption_trace, failure_trace)
                if row
            ]
            + list(failed_batch_repair.get("decision_traces") or [])
            if include_debug
            else [],
            "debug_request": (
                {
                    "protocol": "caption-boundaries-v1",
                    "stages": [
                        *(
                            []
                            if caption_only
                            else [
                                {
                                    "order": 1,
                                    "stage": "Pro · 语义编辑",
                                    "model": reasoning_model or fast_model,
                                    "thinking": "enabled",
                                    "user_message": semantic_source,
                                }
                            ]
                        ),
                        *(
                            [
                                {
                                    "order": 1 if caption_only else 2,
                                    "stage": "Pro · 字幕断句（失败）",
                                    "model": reasoning_model or fast_model,
                                    "thinking": "disabled",
                                    "system_prompt": str(
                                        semantic_prompts.get("markdown_caption")
                                        or CAPTION_MARKDOWN_PROMPT
                                    ),
                                    "prompt_version": MARKDOWN_CAPTION_PROMPT_VERSION,
                                    "user_message": str(
                                        failure_trace.get("source_text") or ""
                                    ),
                                }
                            ]
                            if failure_trace
                            else []
                        ),
                    ],
                }
                if include_debug
                else {}
            ),
        }


def _analyze_semantic_then_caption(
    tokens: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    fast_model: str,
    reasoning_model: str,
    timeout: float,
    layout: dict[str, Any] | None,
    style: dict[str, Any] | None,
    width: int | None,
    height: int | None,
    business_terms: list[str],
    max_attempts: int,
    include_debug: bool,
    audio_evidence_provider: Callable[[dict[str, Any]], dict[str, Any] | None] | None,
    semantic_prompts: dict[str, str],
) -> dict[str, Any]:
    semantic = analyze_semantic_edits(
        tokens,
        base_url=base_url,
        api_key=api_key,
        fast_model=fast_model,
        reasoning_model=reasoning_model,
        timeout=timeout,
        business_terms=business_terms,
        include_debug=include_debug,
        audio_evidence_provider=audio_evidence_provider,
        prompt_overrides=semantic_prompts,
    )
    combined_prompt_version = f"{SEMANTIC_PROMPT_VERSION}+{CAPTION_WINDOW_PROMPT_VERSION}"
    if semantic.get("status") != "ok":
        return {
            **semantic,
            "pipeline_version": "semantic-edit-v1",
            "semantic_schema_version": SEMANTIC_EDIT_VERSION,
            "prompt_version": combined_prompt_version,
            "quality_status": "blocked",
        }

    deleted_ids = {
        str(token_id)
        for row in semantic.get("verified_deletions", [])
        for token_id in row.get("token_ids", [])
    }
    correction_text_by_id = {
        str(token_id): str(replacement_text)
        for row in semantic.get("corrections", [])
        for token_id, replacement_text in zip(
            row.get("token_ids", []), row.get("replacement_token_texts", []), strict=False
        )
    }
    retained: list[dict[str, Any]] = []
    for token in tokens:
        token_id = str(token.get("id") or "")
        if token_id in deleted_ids:
            continue
        copied = dict(token)
        if token_id in correction_text_by_id:
            copied["text"] = correction_text_by_id[token_id]
        if str(copied.get("text") or ""):
            retained.append(copied)
    if not retained:
        return {
            **semantic,
            "status": "failed",
            "reason": "语义编辑后没有可保留 token",
            "quality_status": "blocked",
            "prompt_version": combined_prompt_version,
        }

    physical, validation_tokens = build_holistic_request(
        retained, layout=layout, style=style, width=width, height=height
    )
    request_input = build_anchored_request(physical, validation_tokens)
    caption_plans: list[dict[str, Any]] = []
    caption_plan: dict[str, Any] = {}
    try:
        def request_caption_plan(
            repair_feedback: str = "", *, repair_model: str = ""
        ) -> dict[str, Any]:
            plan = plan_caption_windows(
                validation_tokens,
                layout=request_input.get("layout") or {},
                base_url=base_url,
                api_key=api_key,
                model=repair_model or fast_model,
                timeout=timeout,
                include_debug=include_debug,
                prompt_override=str(semantic_prompts.get("caption") or ""),
                repair_feedback=repair_feedback,
            )
            caption_plans.append(plan)
            return plan

        layout_repair_errors: list[str] = []
        # One full Pro pass is cheaper and more reliable than a Flash draft
        # followed by up to sixteen local Pro patches. Window validators now
        # enforce exact copy, <=10 planning characters and lexical safety, so a
        # successful plan already contains a complete renderable path.
        caption_plan = request_caption_plan(repair_model=reasoning_model)
        caption_result: dict[str, Any] | None = None
        for _plan_attempt in range(2):
            if caption_plan.get("failure_kind") == "external_dependency":
                raise RuntimeError(str(caption_plan.get("reason") or "DeepSeek API 外部依赖错误"))
            failure = ""
            if caption_plan.get("status") != "ok":
                failure = str(caption_plan.get("reason") or "边界覆盖不完整")
            else:
                try:
                    caption_result = _materialize_holistic_index_result(
                        caption_plan,
                        validation_tokens,
                        request_input.get("layout") or {},
                        style=style,
                        width=width,
                        height=height,
                        allow_local_pixel_repair=True,
                    )
                    break
                except ValueError as layout_error:
                    failure = str(layout_error)
                    layout_repair_errors.append(failure[:1800])
            if _plan_attempt == 0:
                request_caption_plan(failure[:1800], repair_model=reasoning_model)
                caption_plan = merge_caption_plans(validation_tokens, caption_plans)
        if caption_result is None:
            raise ValueError(str(caption_plan.get("reason") or failure or "字幕规划未形成合法路径"))

        sequence_audits: list[dict[str, Any]] = []
        sequence_repairs: list[dict[str, Any]] = []
        refined_captions = list(caption_result.get("captions") or [])
        ignored_boundary_ends: set[int] = set()
        for _sequence_round in range(2):
            risk_audit = detect_caption_sequence_risks(
                validation_tokens,
                refined_captions,
                ignored_boundary_ends=ignored_boundary_ends,
            )
            sequence_audits.append(risk_audit)
            actionable = risk_audit.get("actionable_issues") or []
            if not actionable:
                break
            review = repair_caption_sequence(
                validation_tokens,
                refined_captions,
                actionable,
                base_url=base_url,
                api_key=api_key,
                model=reasoning_model,
                timeout=min(timeout, 90.0),
                reasoning_effort="medium",
            )
            sequence_repairs.append(review)
            if review.get("failures"):
                raise ValueError("字幕风险候选复核失败：" + str(review["failures"][:3]))
            for rejection in review.get("rejections") or []:
                if rejection.get("validated"):
                    ignored_boundary_ends.update(
                        int(value) for value in rejection.get("validated_boundary_ends") or []
                    )
            if not review.get("repairs"):
                break
            refined_captions = apply_caption_sequence_repairs(
                validation_tokens,
                refined_captions,
                review,
                layout=request_input.get("layout") or {},
                style=style,
                width=width,
                height=height,
            )
        final_risk_audit = detect_caption_sequence_risks(
            validation_tokens,
            refined_captions,
            ignored_boundary_ends=ignored_boundary_ends,
        )
        if not sequence_audits or sequence_audits[-1] is not final_risk_audit:
            sequence_audits.append(final_risk_audit)
        if final_risk_audit.get("actionable_issues"):
            first_risk = final_risk_audit["actionable_issues"][0]
            raise ValueError(
                "字幕风险复核后仍未解决："
                f"{first_risk.get('left', '')}｜{first_risk.get('right', '')}"
            )
        caption_result["captions"] = refined_captions
        caption_result["final_sentences"] = [dict(row) for row in refined_captions]
        caption_result["semantic_breaks"] = [
            {
                "after_i": int(row.get("source_indices", [0, 0])[-1]),
                "confidence": 1.0,
                "reason": "Pro 全文断句 + 确定性风险候选复核",
            }
            for row in refined_captions[:-1]
        ]
        caption_result["sequence_audits"] = sequence_audits
        caption_result["sequence_repairs"] = sequence_repairs
        caption_plan["forced_boundary_repair"] = " | ".join(layout_repair_errors)[:3000]

        caption_stages = [*caption_plans, *sequence_repairs]
        combined_caption_usage = _sum_usage(caption_stages)
        combined_caption_calls = sum(int(plan.get("api_calls") or 0) for plan in caption_stages)
        combined_caption_latency = sum(int(plan.get("latency_ms") or 0) for plan in caption_stages)
        combined_caption_failures = [
            failure
            for plan in caption_plans
            for failure in (plan.get("window_failures") or [])
            if isinstance(failure, dict)
        ]
        caption_result.update({
            "status": "ok",
            "pipeline_version": CAPTION_WINDOW_VERSION,
            "prompt_version": CAPTION_WINDOW_PROMPT_VERSION,
            "usage": combined_caption_usage,
            "api_calls": combined_caption_calls,
            "attempt_count": combined_caption_calls,
            "retry_errors": [str(row.get("reason") or "") for row in combined_caption_failures],
            "window_failures": combined_caption_failures,
            "window_count": caption_plan.get("window_count", 0),
            "forced_boundary_repair": caption_plan.get("forced_boundary_repair", ""),
            "decision_traces": [
                trace
                for plan in caption_stages
                for trace in (plan.get("decision_traces") or [])
                if isinstance(trace, dict)
            ],
            "latency_ms": combined_caption_latency,
            "model": reasoning_model,
        })
        if include_debug:
            caption_result["debug_request"] = caption_plan.get("debug_request") or {}
    except (KeyError, IndexError, TypeError, ValueError, RuntimeError) as exc:
        failed_caption_usage = _sum_usage(caption_plans)
        failed_caption_calls = sum(int(plan.get("api_calls") or 0) for plan in caption_plans)
        caption_result = _empty_analysis(f"{exc.__class__.__name__}: {str(exc)[:1000]}")
        caption_result.update({
            "pipeline_version": CAPTION_WINDOW_VERSION,
            "prompt_version": CAPTION_WINDOW_PROMPT_VERSION,
            "usage": failed_caption_usage,
            "api_calls": failed_caption_calls,
            "latency_ms": sum(int(plan.get("latency_ms") or 0) for plan in caption_plans),
            "model": fast_model,
            "decision_traces": [
                trace
                for plan in caption_plans
                for trace in (plan.get("decision_traces") or [])
                if isinstance(trace, dict)
            ],
        })
    if caption_result.get("status") != "ok":
        semantic_usage = semantic.get("usage") or {}
        caption_usage = caption_result.get("usage") or {}
        return {
            **semantic,
            "status": "failed",
            "reason": "字幕规划失败：" + str(caption_result.get("reason") or "invalid response"),
            "caption_analysis": caption_result,
            "quality_status": "blocked",
            "prompt_version": combined_prompt_version,
            "usage": {
                key: int(semantic_usage.get(key, 0) or 0) + int(caption_usage.get(key, 0) or 0)
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            },
            "api_calls": int(semantic.get("api_calls", 0)) + int(caption_result.get("api_calls", 0)),
            "latency_ms": int(semantic.get("latency_ms", 0)) + int(caption_result.get("latency_ms", 0)),
        }

    original_index = {str(token.get("id") or ""): index for index, token in enumerate(tokens)}
    for caption in caption_result.get("captions", []):
        original_indices = [
            original_index[str(token_id)]
            for token_id in caption.get("token_ids", [])
            if str(token_id) in original_index
        ]
        if original_indices:
            caption["source_indices"] = [original_indices[0], original_indices[-1]]

    semantic_usage = semantic.get("usage") or {}
    caption_usage = caption_result.get("usage") or {}
    total_usage = {
        key: int(semantic_usage.get(key, 0) or 0) + int(caption_usage.get(key, 0) or 0)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    semantic_validation = semantic.get("validation") or {}
    caption_validation = caption_result.get("validation") or {}
    validation = {
        "valid": bool(semantic_validation.get("valid")) and bool(caption_validation.get("valid")),
        "errors": [*(semantic_validation.get("errors") or []), *(caption_validation.get("errors") or [])],
        "token_coverage": semantic_validation.get("token_coverage", 0),
        "caption_coverage": caption_validation.get("caption_coverage", 0),
        "pixel_overflows": caption_validation.get("pixel_overflows", 0),
        "character_overflows": caption_validation.get("character_overflows", 0),
        "hard_max_characters": int(
            caption_validation.get("hard_max_characters") or MAX_AUTO_CAPTION_CHARACTERS
        ),
    }
    return {
        **caption_result,
        "status": "ok" if validation["valid"] else "failed",
        "pipeline_version": f"semantic-edit-v1+{CAPTION_WINDOW_VERSION}",
        "semantic_schema_version": SEMANTIC_EDIT_VERSION,
        "prompt_version": combined_prompt_version,
        "semantic_decisions": semantic,
        "corrections": semantic.get("corrections", []),
        "correction_candidates": semantic.get("correction_candidates", []),
        "deletion_candidates": semantic.get("deletion_candidates", []),
        "delete_ranges": semantic.get("verified_deletions", []),
        "verified_deletions": semantic.get("verified_deletions", []),
        "rejected_operations": semantic.get("rejected_operations", []),
        "uncertain_operations": semantic.get("uncertain_operations", []),
        "uncertain_operation_count": semantic.get("uncertain_operation_count", 0),
        "critical_uncertain_count": semantic.get("critical_uncertain_count", 0),
        "semantic_quality_status": semantic.get("semantic_quality_status", "blocked"),
        "quality_status": semantic.get("semantic_quality_status", "blocked"),
        "validation": validation,
        "usage": total_usage,
        "api_calls": int(semantic.get("api_calls", 0)) + int(caption_result.get("api_calls", 0)),
        "models": semantic.get("models", {}),
    }


def _validate_deletion_survival(result: dict[str, Any], tokens: list[dict[str, Any]]) -> None:
    """Reject AI delete plans that remove the antecedent of a retained consequence."""
    operations = [row for row in result.get("delete_ranges", []) if isinstance(row, dict)]
    if not operations or not tokens:
        return
    token_index = {str(token.get("id") or ""): index for index, token in enumerate(tokens)}
    deleted_indices: set[int] = set()
    operation_ranges: list[tuple[int, int, dict[str, Any]]] = []
    for operation in operations:
        source_indices = operation.get("source_indices") or []
        if isinstance(source_indices, list) and len(source_indices) == 2:
            start_i, end_i = int(source_indices[0]), int(source_indices[1])
        else:
            indices = sorted(
                token_index[token_id]
                for token_id in (str(value) for value in operation.get("token_ids", []))
                if token_id in token_index
            )
            if not indices:
                continue
            start_i, end_i = indices[0], indices[-1]
        if start_i < 0 or end_i >= len(tokens) or end_i < start_i:
            continue
        operation_ranges.append((start_i, end_i, operation))
        deleted_indices.update(range(start_i, end_i + 1))

    if not deleted_indices:
        return
    ordered = sorted(deleted_indices)
    runs: list[tuple[int, int]] = []
    run_start = run_end = ordered[0]
    for index in ordered[1:]:
        if index == run_end + 1:
            run_end = index
            continue
        runs.append((run_start, run_end))
        run_start = run_end = index
    runs.append((run_start, run_end))

    condition_markers = ("如果", "假如", "要是", "只要", "倘若")
    consequence_markers = ("那", "那么", "所以", "因此")
    for start_i, end_i in runs:
        removed_text = "".join(str(tokens[index].get("text") or "") for index in range(start_i, end_i + 1))
        left_indices = [index for index in range(max(0, start_i - 36), start_i) if index not in deleted_indices]
        right_indices = [index for index in range(end_i + 1, min(len(tokens), end_i + 37)) if index not in deleted_indices]
        left_text = "".join(str(tokens[index].get("text") or "") for index in left_indices)
        right_text = "".join(str(tokens[index].get("text") or "") for index in right_indices)
        removed_condition = any(marker in removed_text for marker in condition_markers)
        retained_condition = any(marker in left_text for marker in condition_markers)
        orphaned_consequence = right_text.startswith(consequence_markers) and removed_condition and not retained_condition
        if orphaned_consequence:
            raise ValueError(
                f"删除 token {start_i}-{end_i} 会移除完整条件句，导致后文“{right_text[:10]}”失去前置条件；"
                "请只删除失败的假起始和重复部分，保留一版完整的‘如果……’表达"
            )

    for start_i, end_i, operation in operation_ranges:
        if str(operation.get("type") or "") == "redundant" and end_i - start_i + 1 > 24:
            raise ValueError(
                f"赘词删除 token {start_i}-{end_i} 范围过大；请按重说链拆成较小删除段，"
                "并保留信息最完整、能与后文连续朗读的一版"
            )


def _markup_user_content(request_input: dict[str, Any]) -> str:
    layout = request_input.get("layout") or {}
    recommended = layout.get("recommended_max_units", 8)
    absolute = layout.get("absolute_max_units", 9)
    inline_transcript = str(request_input.get("inline_transcript") or "")
    return (
        f"排版参考容量：推荐约 {recommended} 单位，硬上限约 {absolute} 单位，"
        f"真实像素硬宽度 {layout.get('hard_width_px', 0)}px。\n"
        "你只标注语义：用 / 标强断点、用 | 尽量标全长句内可自然朗读的备用断点；"
        "每个 / 或 | 区间绝不能超过上述硬上限。"
        "不需要估算最终字幕宽度，后端会用真实字体全局选择。\n"
        "【完整口播（只出现一次）】\n"
        "其中 [0.4s] 是前后原文实际测得的停顿；这些停顿标记不是原文，"
        "输出时必须全部去掉。去掉这些标记后的文字就是必须逐字投影的完整原文。\n"
        "口播开始\n"
        f"{inline_transcript}\n"
        "口播结束"
    )


def _materialize_holistic_markup_result(
    raw_markup: str,
    tokens: list[dict[str, Any]],
    layout: dict[str, Any],
    *,
    style: dict[str, Any] | None,
    width: int | None,
    height: int | None,
) -> dict[str, Any]:
    """Parse a human-readable full transcript while conserving every ASR character."""
    if not tokens:
        raise ValueError("完整标注文案没有输入 token")
    markup = str(raw_markup or "").strip()
    if markup.startswith("```"):
        lines = markup.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        markup = "\n".join(lines).strip()
    if not markup:
        raise ValueError("DeepSeek 返回了空标注文案")
    # Repair a single missing outer delimiter. This is purely structural: the
    # exact source-projection validator below still rejects any missing, added,
    # reordered, or rewritten transcript character.
    outer_delimiter_repaired = False
    if not markup.startswith("/") and markup.endswith("/"):
        markup = "/" + markup
        outer_delimiter_repaired = True
    elif markup.startswith("/") and not markup.endswith("/"):
        markup += "/"
        outer_delimiter_repaired = True
    normalized_markup = re.sub(r"\[-([^/\]\n]+?)/\]-", r"[-\1-]", markup)
    # A common long-output slip is to copy the source once literally and then
    # repeat it as a correction marker: 美茶店[美茶店=>美甲店]. This repair is
    # deterministic because both adjacent source strings are byte-for-byte
    # identical; it does not infer or alter the correction itself.
    duplicate_correction_pattern = re.compile(
        r"(?P<source>[^\[\]/|\n]{1,24})\[(?P=source)=>(?P<replacement>[^\]\n]+)\]"
    )
    duplicate_correction_repairs: list[str] = []

    def collapse_duplicate_correction(match: re.Match[str]) -> str:
        duplicate_correction_repairs.append(match.group("source"))
        return f"[{match.group('source')}=>{match.group('replacement')}]"

    normalized_markup = duplicate_correction_pattern.sub(collapse_duplicate_correction, normalized_markup)
    syntax_repaired = normalized_markup != markup
    markup = normalized_markup

    source = "".join(str(token.get("text") or "") for token in tokens)
    token_char_ranges: list[tuple[int, int]] = []
    char_cursor = 0
    for token in tokens:
        text = str(token.get("text") or "")
        token_char_ranges.append((char_cursor, char_cursor + len(text)))
        char_cursor += len(text)
    token_boundaries = {0, *[end for _, end in token_char_ranges]}

    def consume(fragment: str, label: str, source_cursor: int) -> tuple[int, int]:
        if not fragment:
            raise ValueError(f"{label}不能为空")
        expected = source[source_cursor : source_cursor + len(fragment)]
        if expected != fragment:
            mismatch = next((i for i, (left, right) in enumerate(zip(expected, fragment)) if left != right), min(len(expected), len(fragment)))
            absolute = source_cursor + mismatch
            raise ValueError(
                f"标注文案在原文字符 {absolute} 处不一致："
                f"期望“{source[absolute:absolute + 12]}”，实际“{fragment[mismatch:mismatch + 12]}”"
            )
        return source_cursor, source_cursor + len(fragment)

    def token_span(start_char: int, end_char: int, label: str) -> tuple[int, int]:
        if start_char not in token_boundaries or end_char not in token_boundaries:
            raise ValueError(f"{label}落在 ASR token 内部，无法映射精确时间戳")
        indices = [
            index for index, (start, end) in enumerate(token_char_ranges)
            if start >= start_char and end <= end_char and end > start
        ]
        if not indices:
            raise ValueError(f"{label}没有对应的 ASR token")
        return indices[0], indices[-1]

    source_cursor = 0
    caption_specs: list[dict[str, Any]] = []
    deletion_specs: list[dict[str, Any]] = []
    correction_specs: list[dict[str, Any]] = []
    markup_repairs: list[dict[str, Any]] = []
    if outer_delimiter_repaired:
        markup_repairs.append({"at_char": None, "restored_text": "", "reason": "自动补齐了缺失的单个外层字幕分隔符"})
    if syntax_repaired:
        markup_repairs.append({"at_char": None, "restored_text": "", "reason": "自动修复了可确定恢复的标记格式"})
    markup_repairs.extend(
        {"at_char": None, "restored_text": text, "reason": "移除了纠错标记前重复抄写的同一段原文"}
        for text in duplicate_correction_repairs
    )
    if not markup.startswith("/") or not markup.endswith("/"):
        raise ValueError("标注文案必须以 / 开始并以 / 结束")

    # `/` is a strong semantic boundary and `|` is an acceptable fallback
    # boundary.  They are model hints, not final captions.  Split only at the
    # top level so correction/deletion syntax remains opaque to the scanner.
    raw_segments: list[tuple[str, str]] = []
    segment_start_index = 1
    in_brackets = False
    for marker_index in range(1, len(markup)):
        character = markup[marker_index]
        if character == "[":
            in_brackets = True
        elif character == "]":
            in_brackets = False
        elif not in_brackets and character in {"/", "|"}:
            raw_segments.append((markup[segment_start_index:marker_index], character))
            segment_start_index = marker_index + 1
    if not raw_segments:
        raise ValueError("标注文案没有任何语义区间")
    ai_boundary_chars: list[dict[str, Any]] = []
    for segment_index, (raw_segment, closing_marker) in enumerate(raw_segments, start=1):
        if raw_segment == "":
            # Tolerate the old paired-slash habit without creating an empty span.
            continue
        segment_start = source_cursor
        display_parts: list[str] = []
        segment_cursor = 0
        while segment_cursor < len(raw_segment):
            if raw_segment.startswith("[-", segment_cursor):
                close = raw_segment.find("-]", segment_cursor + 2)
                if close < 0:
                    raise ValueError(f"区间[{segment_index}]删除标记缺少结尾 -]")
                deleted_text = raw_segment[segment_cursor + 2 : close]
                expected_deleted_text = source[source_cursor : source_cursor + len(deleted_text)]
                mismatch_count = sum(
                    left != right for left, right in zip(expected_deleted_text, deleted_text)
                )
                if (
                    expected_deleted_text != deleted_text
                    and len(deleted_text) >= 4
                    and len(expected_deleted_text) == len(deleted_text)
                    and mismatch_count == 1
                ):
                    markup_repairs.append({
                        "at_char": source_cursor,
                        "restored_text": expected_deleted_text,
                        "model_text": deleted_text,
                        "reason": "删除标记抄错一个字符，按当前位置恢复为 ASR 原文",
                    })
                    deleted_text = expected_deleted_text
                start_char, end_char = consume(deleted_text, "删除原文", source_cursor)
                deletion_specs.append({"source_text": deleted_text, "start_char": start_char, "end_char": end_char})
                source_cursor = end_char
                segment_cursor = close + 2
                continue
            if raw_segment[segment_cursor] == "[":
                close = raw_segment.find("]", segment_cursor + 1)
                if close < 0:
                    raise ValueError(f"区间[{segment_index}]纠错标记缺少结尾 ]")
                body = raw_segment[segment_cursor + 1 : close]
                if "=>" not in body:
                    raise ValueError("普通方括号不受支持；纠错必须写成 [原文=>正确文字]")
                original, replacement = body.split("=>", 1)
                if not replacement:
                    raise ValueError("纠错后的文字不能为空")
                start_char, end_char = consume(original, "纠错原文", source_cursor)
                correction_specs.append({
                    "source_text": original,
                    "replacement": replacement,
                    "start_char": start_char,
                    "end_char": end_char,
                })
                display_parts.append(replacement)
                source_cursor = end_char
                segment_cursor = close + 1
                continue
            next_markers = [
                position for position in (
                    raw_segment.find("[-", segment_cursor),
                    raw_segment.find("[", segment_cursor),
                ) if position >= 0
            ]
            next_marker = min(next_markers) if next_markers else len(raw_segment)
            literal = raw_segment[segment_cursor:next_marker]
            if not source.startswith(literal, source_cursor):
                nearby = source.find(literal, source_cursor + 1, min(len(source), source_cursor + 25))
                if nearby > source_cursor:
                    restored = source[source_cursor:nearby]
                    display_parts.append(restored)
                    markup_repairs.append({
                        "at_char": source_cursor,
                        "restored_text": restored,
                        "reason": "模型漏抄原文，按安全策略恢复为保留内容",
                    })
                    source_cursor = nearby
            start_char, end_char = consume(literal, "字幕原文", source_cursor)
            display_parts.append(literal)
            source_cursor = end_char
            segment_cursor = next_marker
        display_text = "".join(display_parts).strip()
        if display_text:
            caption_specs.append({
                "source_start": segment_start,
                "source_end": source_cursor,
                "display_text": display_text,
            })
        elif not any(
            spec["start_char"] >= segment_start and spec["end_char"] <= source_cursor
            for spec in deletion_specs
        ):
            raise ValueError(f"区间[{segment_index}]为空且不是纯删除区间")
        if source_cursor > 0 and source_cursor < len(source):
            ai_boundary_chars.append({
                "after_char": source_cursor,
                "strength": "strong" if closing_marker == "/" else "allowed",
            })
    if source_cursor != len(source):
        raise ValueError(
            f"标注文案没有覆盖完整原文：从字符 {source_cursor} 开始缺少“{source[source_cursor:source_cursor + 20]}”"
        )
    if not caption_specs:
        raise ValueError("标注文案没有任何 /字幕/ 块")

    deletions: list[dict[str, Any]] = []
    deleted_indices: set[int] = set()
    for spec in deletion_specs:
        start_i, end_i = token_span(spec["start_char"], spec["end_char"], "删除标记")
        indices = set(range(start_i, end_i + 1))
        if deleted_indices & indices:
            raise ValueError("删除标记范围重叠")
        deleted_indices.update(indices)
        deleted_text = spec["source_text"]
        left = source[max(0, spec["start_char"] - max(12, len(deleted_text) * 2 + 4)) : spec["start_char"]]
        right = source[spec["end_char"] : spec["end_char"] + max(12, len(deleted_text) * 2 + 4)]
        if right.startswith(deleted_text):
            kind, reason = "exact_repeat", "相邻精确重复，保留后一遍"
        elif left.endswith(deleted_text):
            kind, reason = "exact_repeat", "相邻精确重复，保留前一遍"
        elif deleted_text in {"嗯", "啊", "呃", "额", "那个", "这个", "就是"}:
            kind, reason = "filler", "无意义填充词"
        elif len(deleted_text) >= 2 and (
            right.startswith(deleted_text[:2]) or deleted_text in right[: max(8, len(deleted_text) + 4)]
        ):
            kind, reason = "false_start", "未完成表达后重新起句"
        elif deleted_text and right.startswith(deleted_text[-1]):
            kind, reason = "stutter", "重复起音"
        else:
            kind, reason = "redundant", "AI 完整文案标记的赘词候选"
        span = tokens[start_i : end_i + 1]
        deletions.append({
            "token_ids": [str(token.get("id") or "") for token in span],
            "type": kind,
            "confidence": 0.99 if kind != "redundant" else 0.95,
            "reason": reason,
            "source_indices": [start_i, end_i],
        })

    corrections: list[dict[str, Any]] = []
    correction_indices: set[int] = set()
    for spec in correction_specs:
        start_i, end_i = token_span(spec["start_char"], spec["end_char"], "纠错标记")
        indices = set(range(start_i, end_i + 1))
        if correction_indices & indices or deleted_indices & indices:
            raise ValueError("纠错标记与删除或其他纠错范围重叠")
        correction_indices.update(indices)
        span = tokens[start_i : end_i + 1]
        corrections.append({
            "token_ids": [str(token.get("id") or "") for token in span],
            "replacement": spec["replacement"],
            "confidence": 0.99,
            "reason": "AI 完整文案显式纠错",
            "source_indices": [start_i, end_i],
        })

    context = build_layout_context(style, int(width), int(height)) if style is not None and width and height else None
    hard_width = float(layout.get("hard_width_px") or (context.hard_width if context is not None else 0.0))
    comfort_width = float(context.comfort_width if context is not None else hard_width)

    # Reconstruct display text locally.  A correction is attached to its first
    # source token and its remaining source tokens become zero-width pieces;
    # boundaries inside that correction are forbidden.  Deletion proposals are
    # deliberately kept in the layout projection until the deterministic safety
    # gate approves them.  Applied deletions disappear later when retained tokens
    # are mapped to the cut timeline; rejected proposals therefore remain visible
    # without requiring a second layout pass.
    corrected_pieces = [str(token.get("text") or "") for token in tokens]
    correction_internal_breaks: set[int] = set()
    for row in corrections:
        start_i, end_i = row["source_indices"]
        corrected_pieces[start_i] = str(row["replacement"])
        for index in range(start_i + 1, end_i + 1):
            corrected_pieces[index] = ""
        correction_internal_breaks.update(range(start_i, end_i))
    ai_boundary_scores: dict[int, float] = {}
    ai_boundary_strengths: dict[int, str] = {}
    ai_boundary_sources: dict[int, str] = {}
    ignored_ai_boundaries: list[dict[str, Any]] = []
    token_end_to_index = {end: index for index, (_, end) in enumerate(token_char_ranges)}
    for boundary in ai_boundary_chars:
        after_char = int(boundary["after_char"])
        after_i = token_end_to_index.get(after_char)
        if after_i is None:
            ignored_ai_boundaries.append({**boundary, "reason": "落在 ASR token 内部"})
            continue
        strength = str(boundary["strength"])
        score = 1.0 if strength == "strong" else 0.72
        if score > ai_boundary_scores.get(after_i, -1.0):
            ai_boundary_scores[after_i] = score
            ai_boundary_strengths[after_i] = strength
            ai_boundary_sources[after_i] = "deepseek"

    protected_term_breaks: set[int] = set()
    corrected_full_text = "".join(corrected_pieces)
    corrected_char_to_token = [
        token_index
        for token_index, piece in enumerate(corrected_pieces)
        for _ in piece
    ]
    for term in DEFAULT_PROTECTED_TERMS:
        search_from = 0
        while True:
            found = corrected_full_text.casefold().find(term.casefold(), search_from)
            if found < 0:
                break
            char_end = found + len(term) - 1
            if char_end < len(corrected_char_to_token):
                first_token = corrected_char_to_token[found]
                last_token = corrected_char_to_token[char_end]
                protected_term_breaks.update(range(first_token, last_token))
            search_from = found + max(1, len(term))

    # Adjacent identical ASCII words often represent a role hand-off rather
    # than a stutter (“告诉 AI / AI 能…”).  If the deletion safety gate later
    # proves one copy redundant it disappears naturally; otherwise this is the
    # least destructive and most readable boundary.
    for index in range(len(corrected_pieces) - 1):
        left = corrected_pieces[index].strip()
        right = corrected_pieces[index + 1].strip()
        if (
            left and right and left.casefold() == right.casefold()
            and all(character.isascii() for character in left + right)
            and ai_boundary_scores.get(index, 0.0) < 0.95
        ):
            ai_boundary_scores[index] = 0.95
            ai_boundary_strengths[index] = "strong"
            ai_boundary_sources[index] = "adjacent_ascii_role_boundary"

    def source_group(index: int) -> str:
        value = str(tokens[index].get("id") or "")
        match = re.match(r"^(u\d+|s\d+)", value)
        return match.group(1) if match else re.split(r"-(?:w|edit)-?", value, maxsplit=1)[0]

    number_expression_chars = set("零〇一二三四五六七八九十百千万亿两点年月日号0123456789.%％")
    numeric_unit_prefixes = (
        "块", "元", "万", "亿", "家", "个", "条", "次", "年", "月", "日", "号",
        "点", "分", "秒", "岁", "米", "斤", "杯", "张", "台", "套", "份", "名", "位",
        "款", "期", "折", "倍", "%", "％",
    )
    bad_right_starts = {"的", "地", "得", "了", "着", "过", "吗", "呢", "吧", "啊", "呀", "嘛", "系", "品", "角", "告"}
    bad_left_ends = {"的", "地", "得", "而", "但", "并", "且", "把", "将", "被", "让", "给", "跟", "和", "与", "或", "在", "从", "向", "对", "为", "因", "如", "若"}

    def safe_boundary(after_i: int, run_end: int) -> bool:
        if after_i == run_end:
            return True
        if after_i < 0 or after_i >= len(tokens) - 1:
            return False
        if after_i in correction_internal_breaks or after_i in protected_term_breaks:
            return False
        left_id = str(tokens[after_i].get("id") or "")
        right_id = str(tokens[after_i + 1].get("id") or "")
        if re.sub(r"-c\d+$", "", left_id) == re.sub(r"-c\d+$", "", right_id) and "-c" in left_id:
            return False
        # Multi-token corrections keep their replacement on the first token
        # and project the remaining source tokens as zero-width placeholders.
        # A boundary immediately after such a correction is still valid; use
        # the nearest visible pieces for linguistic checks instead of rejecting
        # the boundary because the final placeholder is empty.
        visible_left_i = after_i
        while visible_left_i >= 0 and not corrected_pieces[visible_left_i].strip():
            visible_left_i -= 1
        visible_right_i = after_i + 1
        while visible_right_i < len(corrected_pieces) and not corrected_pieces[visible_right_i].strip():
            visible_right_i += 1
        left_text = corrected_pieces[visible_left_i].strip() if visible_left_i >= 0 else ""
        right_text = corrected_pieces[visible_right_i].strip() if visible_right_i < len(corrected_pieces) else ""
        if not left_text or not right_text:
            return False
        left_context = "".join(
            corrected_pieces[max(0, visible_left_i - 8) : visible_left_i + 1]
        ).strip()
        right_prefix = "".join(
            corrected_pieces[visible_right_i : min(len(corrected_pieces), visible_right_i + 5)]
        ).strip()
        if (
            left_text[-1:].isascii() and right_text[:1].isascii()
            and left_text[-1:].isalnum() and right_text[:1].isalnum()
            and left_text.casefold() != right_text.casefold()
        ):
            return False
        if (
            left_text[-1:] in number_expression_chars
            and right_text[:1] in number_expression_chars
            and not _is_time_enumeration_boundary(left_context, right_prefix)
        ):
            return False
        if left_text[-1:].isdigit() and right_prefix.startswith(numeric_unit_prefixes):
            return False
        if right_text[:1] in bad_right_starts:
            return False
        if left_text[-1:] in bad_left_ends:
            return False
        return True

    dependency_tails = set("的在往从向把将给跟和与或而被让叫使为对比因如若但并且就才又还更最很太也都能会要需可")
    dependency_heads = set("的了着过吗呢吧啊呀嘛么")

    def solve_run(start_i: int, end_i: int) -> list[tuple[int, int]]:
        best: dict[int, tuple[float, int | None]] = {start_i: (0.0, None)}
        for cursor in range(start_i, end_i + 1):
            if cursor not in best:
                continue
            for candidate_end in range(cursor, end_i + 1):
                if not safe_boundary(candidate_end, end_i):
                    continue
                # DeepSeek boundaries remain authoritative whenever their span
                # fits.  Inside an over-wide AI span, deterministic local
                # candidates are allowed so one missed `|` cannot invalidate a
                # complete transcript. `safe_boundary` still forbids protected
                # terms, correction spans, dependent particles and word splits.
                if any(
                    ai_boundary_strengths.get(index) == "strong" and safe_boundary(index, end_i)
                    for index in range(cursor, candidate_end)
                ):
                    continue
                display_text = "".join(corrected_pieces[cursor : candidate_end + 1]).strip()
                if not display_text:
                    continue
                if visible_caption_character_count(display_text) > MAX_AUTO_CAPTION_CHARACTERS:
                    break
                measured = measure_text(display_text, context) if context is not None else 0.0
                if hard_width and measured > hard_width + 0.5:
                    break
                ratio = measured / max(1.0, comfort_width)
                next_cursor = candidate_end + 1
                duration = max(
                    0.0,
                    float(tokens[candidate_end].get("end", 0)) - float(tokens[cursor].get("start", 0)),
                )
                pause = (
                    max(0.0, float(tokens[next_cursor].get("start", 0)) - float(tokens[candidate_end].get("end", 0)))
                    if next_cursor <= end_i else 0.0
                )
                utterance_boundary = next_cursor <= end_i and source_group(candidate_end) != source_group(next_cursor)
                ai_score = ai_boundary_scores.get(candidate_end, 0.0) if candidate_end < end_i else 0.0
                crossed_strong = sum(
                    1 for index in range(cursor, candidate_end)
                    if ai_boundary_strengths.get(index) == "strong" and safe_boundary(index, end_i)
                )
                crossed_allowed = sum(
                    1 for index in range(cursor, candidate_end)
                    if ai_boundary_strengths.get(index) == "allowed" and safe_boundary(index, end_i)
                )
                # `|` is optional only when it would create an unsafe fragment;
                # otherwise it is still DeepSeek's explicit semantic advice and
                # must outweigh the optimizer's generic preference for fewer
                # captions. This prevents physically fitting but unreadable
                # merges such as “你的工厂你的服务告诉AI”.
                semantic_crossing_penalty = crossed_strong * 4.4 + crossed_allowed * 3.8
                left_tail = display_text[-1:]
                next_head = corrected_pieces[next_cursor].strip()[:1] if next_cursor <= end_i else ""
                dependency_penalty = (1.5 if left_tail in dependency_tails else 0.0) + (1.0 if next_head in dependency_heads else 0.0)
                short_penalty = 5.0 if len(display_text) <= 2 and candidate_end < end_i else (1.5 if len(display_text) <= 3 and candidate_end < end_i else 0.0)
                duration_penalty = max(0.0, duration - 3.8) ** 2 * 0.35
                signal_bonus = ai_score * 2.2 + min(1.4, pause * 3.5) + (0.8 if utterance_boundary else 0.0)
                local_boundary_penalty = (
                    2.6 if candidate_end < end_i and candidate_end not in ai_boundary_scores else 0.0
                )
                cost = (
                    best[cursor][0]
                    + 3.2
                    + (ratio - 0.84) ** 2 * 1.6
                    + semantic_crossing_penalty
                    + dependency_penalty
                    + short_penalty
                    + duration_penalty
                    + local_boundary_penalty
                    - signal_bonus
                )
                previous = best.get(next_cursor)
                if previous is None or cost < previous[0]:
                    best[next_cursor] = (cost, cursor)
        target = end_i + 1
        if target not in best:
            text = "".join(corrected_pieces[start_i : end_i + 1]).strip()
            measured = measure_text(text, context) if context is not None else 0.0
            raise ValueError(
                "真实像素全局断句器找不到合法路径：AI 语义断点和本地安全候选均无法避开超宽；"
                f"token {start_i}-{end_i}，整段宽度 {measured:.1f}px，硬上限 {hard_width:.1f}px"
            )
        ranges: list[tuple[int, int]] = []
        cursor = target
        while cursor > start_i:
            previous_cursor = best[cursor][1]
            if previous_cursor is None:
                raise ValueError("真实像素全局断句器回溯失败")
            ranges.append((previous_cursor, cursor - 1))
            cursor = previous_cursor
        ranges.reverse()
        return ranges

    optimized_ranges = solve_run(0, len(tokens) - 1)
    captions: list[dict[str, Any]] = []
    caption_indices: set[int] = set()
    semantic_breaks: list[dict[str, Any]] = []
    used_ai_boundaries: list[dict[str, Any]] = []
    used_local_boundaries: list[int] = []
    for item_index, (start_i, end_i) in enumerate(optimized_ranges, start=1):
        retained = list(range(start_i, end_i + 1))
        caption_indices.update(retained)
        display_text = "".join(corrected_pieces[start_i : end_i + 1]).strip()
        if visible_caption_character_count(display_text) > MAX_AUTO_CAPTION_CHARACTERS:
            raise ValueError(
                f"全局断句器内部错误：字幕[{item_index}]超过 {MAX_AUTO_CAPTION_CHARACTERS} 个可见字符"
            )
        measured = measure_text(display_text, context) if context is not None else 0.0
        if hard_width and measured > hard_width + 0.5:
            raise ValueError(f"全局断句器内部错误：字幕[{item_index}]真实宽度 {measured:.1f}px 超过 {hard_width:.1f}px")
        captions.append({
            "token_ids": [str(tokens[index].get("id") or "") for index in retained],
            "text": display_text,
            "display_text": display_text,
            "model_display_text": None,
            "source_indices": [start_i, end_i],
            "width_px": round(measured, 1) if context is not None else None,
        })
        if item_index < len(optimized_ranges):
            strength = ai_boundary_strengths.get(end_i)
            if strength:
                boundary_source = ai_boundary_sources.get(end_i, "deepseek")
                used_ai_boundaries.append({"after_i": end_i, "strength": strength, "source": boundary_source})
                if boundary_source == "parallel_possessive_heuristic":
                    reason = "并列领属结构候选断点"
                elif boundary_source == "adjacent_ascii_role_boundary":
                    reason = "相邻英文词语法角色切换断点"
                else:
                    reason = "DeepSeek 强语义断点" if strength == "strong" else "DeepSeek 备用语义断点"
                confidence = ai_boundary_scores[end_i]
            else:
                used_local_boundaries.append(end_i)
                reason = "真实像素约束下的本地安全边界"
                confidence = 0.7
            semantic_breaks.append({"after_i": end_i, "confidence": confidence, "reason": reason})

    expected_source_indices = set(range(len(tokens)))
    if caption_indices != expected_source_indices:
        missing = sorted(expected_source_indices - caption_indices)
        unexpected = sorted(caption_indices - expected_source_indices)
        raise ValueError(f"全局断句字幕覆盖异常：缺失={missing[:12]}，额外={unexpected[:12]}")
    validation = {
        "valid": True,
        "errors": [],
        "checked_tokens": len(tokens),
        "caption_coverage": 1.0,
        "caption_token_count": len(caption_indices),
        "deleted_token_count": len(deleted_indices),
        "caption_coverage_basis": "all_source_tokens_before_verified_deletion",
        "pixel_overflows": 0,
        "character_overflows": 0,
        "hard_max_characters": MAX_AUTO_CAPTION_CHARACTERS,
        "caption_text_source": "ai_full_transcript_markup",
        "source_projection_exact": True,
        "markup_repairs": markup_repairs,
        "semantic_boundary_optimizer": {
            "status": "validated",
            "ai_candidate_count": len(ai_boundary_scores),
            "used_ai_boundaries": used_ai_boundaries,
            "used_local_boundaries": used_local_boundaries,
            "ignored_ai_boundaries": ignored_ai_boundaries,
            "caption_count": len(captions),
        },
        "layout_capacity": layout,
    }
    return {
        "corrections": corrections,
        "deletion_candidates": deletions,
        "delete_ranges": deletions,
        "repeat_candidates": [row for row in deletions if row["type"] in {"stutter", "false_start", "exact_repeat"}],
        "captions": captions,
        "semantic_breaks": semantic_breaks,
        "final_sentences": captions,
        "break_hints": [],
        "allowed_breaks": [
            {
                "after_token_id": str(tokens[index].get("id") or ""),
                "after_i": index,
                "confidence": ai_boundary_scores[index],
                "reason": (
                    "并列领属结构候选断点"
                    if ai_boundary_sources.get(index) == "parallel_possessive_heuristic"
                    else (
                        "相邻英文词语法角色切换断点"
                        if ai_boundary_sources.get(index) == "adjacent_ascii_role_boundary"
                        else ("DeepSeek 强语义断点" if ai_boundary_strengths[index] == "strong" else "DeepSeek 备用语义断点")
                    )
                ),
            }
            for index in sorted(ai_boundary_scores)
        ],
        "forbidden_breaks": [],
        "protected_spans": [],
        "layout_capacity": layout,
        "layout_decision": {
            "status": "validated_local",
            "source": "deepseek_semantics_deterministic_pixel_optimizer",
            "chunks": [{
                "status": "validated_local",
                "source": "deepseek_semantics_deterministic_pixel_optimizer",
                "sentences": captions,
                "used_ai_boundaries": used_ai_boundaries,
                "used_local_boundaries": used_local_boundaries,
            }],
        },
        "validation": validation,
        "warnings": [row["reason"] + f"：{row['restored_text']}" for row in markup_repairs],
        "annotated_transcript": markup,
    }


def _materialize_holistic_index_result(
    parsed: dict[str, Any],
    tokens: list[dict[str, Any]],
    layout: dict[str, Any],
    *,
    style: dict[str, Any] | None,
    width: int | None,
    height: int | None,
    allow_local_pixel_repair: bool = True,
) -> dict[str, Any]:
    """Validate index-only AI decisions and rebuild every caption locally."""
    if not tokens:
        raise ValueError("完整分析没有输入 token")
    last_index = len(tokens) - 1

    def indexed_ranges(key: str, *, min_confidence: float = 0.0) -> list[dict[str, Any]]:
        values = parsed.get(key)
        if not isinstance(values, list):
            raise ValueError(f"{key} 必须是数组")
        rows: list[dict[str, Any]] = []
        for item_index, item in enumerate(values, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"{key}[{item_index}] 必须是对象")
            if key == "captions" and any(field in item for field in ("text", "display_text")):
                raise ValueError(f"captions[{item_index}] 只允许返回索引，不得重新抄写字幕正文")
            try:
                start_i = int(item.get("start_i"))
                end_i = int(item.get("end_i"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key}[{item_index}] start_i/end_i 必须是整数") from exc
            if start_i < 0 or end_i < start_i or end_i > last_index:
                raise ValueError(f"{key}[{item_index}] 索引越界或顺序错误")
            default_confidence = 1.0 if key == "captions" else 0.0
            try:
                confidence = float(item.get("confidence", default_confidence))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key}[{item_index}] confidence 必须是数字") from exc
            if not 0 <= confidence <= 1 or confidence < min_confidence:
                raise ValueError(f"{key}[{item_index}] 置信度低于 {min_confidence:.2f}")
            rows.append({**item, "start_i": start_i, "end_i": end_i, "confidence": confidence})
        return rows

    corrections_raw = indexed_ranges("corrections", min_confidence=0.92)
    deletions_raw = indexed_ranges("deletions")
    captions_raw: list[dict[str, Any]] = []
    if "caption_ends" in parsed:
        if parsed.get("captions") not in (None, []):
            raise ValueError("使用 caption_ends 时禁止同时返回 captions")
        raw_caption_ends = parsed.get("caption_ends")
        if not isinstance(raw_caption_ends, list):
            raise ValueError("caption_ends 必须是整数索引数组")
        deleted_for_caption_build = {
            index
            for row in deletions_raw
            for index in range(row["start_i"], row["end_i"] + 1)
        }
        caption_ends: list[int] = []
        previous_end = -1
        for item_index, value in enumerate(raw_caption_ends, start=1):
            try:
                end_i = int(value.get("end_i")) if isinstance(value, dict) else int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"caption_ends[{item_index}] 必须是整数索引") from exc
            if end_i < 0 or end_i > last_index:
                raise ValueError(f"caption_ends[{item_index}] 索引越界")
            if end_i <= previous_end:
                raise ValueError("caption_ends 必须严格递增")
            if end_i in deleted_for_caption_build:
                raise ValueError(f"caption_ends[{item_index}] 不能落在 deletion 范围内")
            caption_ends.append(end_i)
            previous_end = end_i
        requested_ends = set(caption_ends)
        current_start: int | None = None
        for index in range(last_index + 1):
            if index in deleted_for_caption_build:
                if current_start is not None:
                    captions_raw.append({"start_i": current_start, "end_i": index - 1, "confidence": 1.0})
                    current_start = None
                continue
            if current_start is None:
                current_start = index
            next_is_deleted = index < last_index and index + 1 in deleted_for_caption_build
            if index in requested_ends or next_is_deleted or index == last_index:
                captions_raw.append({"start_i": current_start, "end_i": index, "confidence": 1.0})
                current_start = None
    else:
        # Read-only compatibility for historical AI artifacts and cached tests.
        captions_raw = indexed_ranges("captions")
    raw_allowed_breaks = parsed.get("allowed_breaks")
    if not isinstance(raw_allowed_breaks, list):
        raise ValueError("allowed_breaks 必须是整数索引数组")
    allowed_break_scores: dict[int, float] = {}
    allowed_break_meta: dict[int, dict[str, Any]] = {}
    for item_index, value in enumerate(raw_allowed_breaks, start=1):
        try:
            after_i = int(value.get("after_i")) if isinstance(value, dict) else int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"allowed_breaks[{item_index}] 必须是整数索引") from exc
        if after_i == last_index:
            # The final token is the natural transcript terminator, not an
            # internal break candidate. Models commonly include it.
            continue
        if after_i < 0 or after_i > last_index:
            raise ValueError(f"allowed_breaks[{item_index}] 索引越界")
        if isinstance(value, dict):
            grade = str(value.get("grade") or "acceptable")
            default_score = {
                "emergency": 1.0,
                "acceptable": 2.0,
                "preferred": 3.0,
                "mandatory": 4.0,
            }.get(grade, 2.0)
            score = float(value.get("score", default_score) or default_score)
            meta = {**value, "after_i": after_i, "grade": grade, "score": score}
        else:
            # Historical artifacts used integer-only allowed_breaks. Preserve
            # their previous strong preference without applying that weight to
            # the new rated-boundary contract.
            score = 4.0
            meta = {"after_i": after_i, "grade": "legacy", "score": score}
        if score > allowed_break_scores.get(after_i, -1.0):
            allowed_break_scores[after_i] = score
            allowed_break_meta[after_i] = meta
    allowed_break_indices = set(allowed_break_scores)
    if not captions_raw and len(deletions_raw) != 1:
        raise ValueError("captions 不能为空，除非唯一 deletion 覆盖全文")

    occupied_by_kind: dict[str, set[int]] = {}
    for key, rows in (("corrections", corrections_raw), ("deletions", deletions_raw), ("captions", captions_raw)):
        occupied: set[int] = set()
        previous_end = -1
        for item_index, row in enumerate(rows, start=1):
            indexes = set(range(row["start_i"], row["end_i"] + 1))
            if occupied & indexes:
                raise ValueError(f"{key}[{item_index}] 与同类范围重叠")
            if row["start_i"] <= previous_end:
                raise ValueError(f"{key} 必须按索引严格递增")
            occupied.update(indexes)
            previous_end = row["end_i"]
        occupied_by_kind[key] = occupied

    correction_indices = occupied_by_kind["corrections"]
    deleted_indices = occupied_by_kind["deletions"]
    caption_indices = occupied_by_kind["captions"]
    if correction_indices & deleted_indices:
        raise ValueError("corrections 与 deletions 不得重叠")
    if caption_indices & deleted_indices:
        raise ValueError("captions 不得包含或跨越 deletion token")
    expected_retained = set(range(len(tokens))) - deleted_indices
    if caption_indices != expected_retained:
        missing = sorted(expected_retained - caption_indices)
        unexpected = sorted(caption_indices - expected_retained)
        raise ValueError(
            "captions 必须恰好覆盖全部未删除 token："
            f"缺失={missing[:12]}，额外={unexpected[:12]}"
        )
    if deleted_indices and not captions_raw and deleted_indices != set(range(len(tokens))):
        raise ValueError("captions 未覆盖删除范围之外的 token")

    corrected_pieces = [str(token.get("text") or "") for token in tokens]
    corrections: list[dict[str, Any]] = []
    for item_index, row in enumerate(corrections_raw, start=1):
        replacement = str(row.get("replacement") or "").strip()
        if not replacement:
            raise ValueError(f"corrections[{item_index}] replacement 不能为空")
        corrected_pieces[row["start_i"]] = replacement
        for index in range(row["start_i"] + 1, row["end_i"] + 1):
            corrected_pieces[index] = ""
        span = tokens[row["start_i"] : row["end_i"] + 1]
        corrections.append({
            "token_ids": [str(token.get("id") or "") for token in span],
            "replacement": replacement,
            "confidence": row["confidence"],
            "reason": str(row.get("reason") or "")[:300],
            "source_indices": [row["start_i"], row["end_i"]],
        })

    for item_index, row in enumerate(corrections_raw, start=1):
        if not any(
            row["start_i"] >= caption["start_i"] and row["end_i"] <= caption["end_i"]
            for caption in captions_raw
        ):
            raise ValueError(f"corrections[{item_index}] 不得跨越字幕边界")

    allowed_delete_types = {"stutter", "false_start", "exact_repeat", "semantic_repeat", "filler", "redundant"}
    deletions: list[dict[str, Any]] = []
    for item_index, row in enumerate(deletions_raw, start=1):
        kind = str(row.get("type") or "redundant")
        if kind not in allowed_delete_types:
            raise ValueError(f"deletions[{item_index}] 不支持的类型：{kind}")
        span = tokens[row["start_i"] : row["end_i"] + 1]
        deletions.append({
            "token_ids": [str(token.get("id") or "") for token in span],
            "type": kind,
            "confidence": row["confidence"],
            "reason": str(row.get("reason") or "")[:300],
            "source_indices": [row["start_i"], row["end_i"]],
        })

    def hard_boundary_allowed(after_i: int) -> bool:
        if after_i >= last_index:
            return True
        next_i = after_i + 1
        while next_i <= last_index and next_i in deleted_indices:
            next_i += 1
        if next_i > last_index or next_i != after_i + 1:
            return True
        left = tokens[after_i]
        right = tokens[next_i]
        right_text = corrected_pieces[next_i].strip()
        right_prefix = "".join(corrected_pieces[next_i : min(len(corrected_pieces), next_i + 5)]).strip()
        left_text = corrected_pieces[after_i].strip()
        left_context = "".join(corrected_pieces[max(0, after_i - 8) : after_i + 1]).strip()
        colloquial_yes_no = (
            left_text[-1:] == "不"
            and right_prefix.startswith(("如果", "假如", "要是", "倘若"))
        )
        if left_text[-1:] in {"不", "没", "未", "无", "别", "莫"} and not colloquial_yes_no:
            return False
        if left_context.endswith("自我") and not right_prefix.startswith(
            ("是", "不是", "也", "都", "会", "能", "要", "想", "不", "没", "已经", "正在", "却")
        ) and not left_context.endswith(("认识自我", "发现自我", "找回自我", "成为自我", "坚持自我")):
            return False
        topic_is_boundary = _is_topic_is_boundary(left_context, right_prefix)
        nominalized_de_boundary = _is_nominalized_de_boundary(left_context, right_prefix)
        sentence_final_de_boundary = _is_sentence_final_de_boundary(left_context, right_prefix)
        adverbial_ba_boundary = _is_adverbial_ba_boundary(left_context, right_prefix)
        locative_posture_boundary = _is_locative_posture_boundary(left_context, right_prefix)
        if (
            _is_open_time_range_boundary(left_context, right_prefix)
            or _is_open_time_modifier_boundary(left_context, right_prefix)
            or _is_pronoun_time_modifier_boundary(left_context, right_prefix)
            or _is_domain_direction_boundary(left_context, right_prefix)
            or _is_pronoun_attributive_boundary(left_context, right_prefix)
            or _is_open_adverb_chain_boundary(left_context, right_prefix)
            or _is_open_quantity_head_boundary(left_context)
            or _is_split_numeric_unit_boundary(left_context, right_prefix)
            or _is_open_because_subject_boundary(left_context, right_prefix)
            or _is_open_causative_subject_boundary(left_context)
            or _is_open_condition_subject_boundary(left_context)
            or _is_early_condition_time_boundary(left_context, right_prefix)
        ):
            return False
        if (
            _has_open_transitive_aspect_tail(left_context, right_prefix)
            and not _is_choice_frame_boundary(left_context, right_prefix)
        ):
            return False
        if (
            _has_open_dependency_tail(left_context)
            and not topic_is_boundary
            and not nominalized_de_boundary
            and not sentence_final_de_boundary
            and not adverbial_ba_boundary
            and not locative_posture_boundary
        ):
            return False
        if left_context[-1:] in {"这", "那", "哪", "每"} and right_prefix[:1] in {
            "个", "位", "条", "家", "种", "套", "台", "份", "次", "件", "片", "张", "座", "本", "辆",
        }:
            return False
        if left_text[-1:] in {"我", "你", "他", "她", "它", "您"} and right_prefix.startswith(
            ("朋友", "同事", "老板", "客户", "孩子", "老婆", "老公", "团队", "公司", "门店", "家人")
        ):
            return False
        if right_text[:1] in {"的", "地", "得"}:
            return False
        if right_text[:1] in {"里", "内"}:
            return False
        if right_text[:1] == "了" and not right_prefix.startswith("了解"):
            return False
        if right_text[:1] in {"过", "着"}:
            return False
        # Negation can either continue the same predicate ("play count is not
        # the point") or begin a new explanatory clause ("the clear sound /
        # was not because...").  Text shape alone cannot distinguish those
        # cases, so this semantic decision belongs to the model rather than a
        # deterministic boundary ban.
        if (
            right_prefix.startswith(("不是", "没有"))
            and not left_context.endswith(("了", "过", "完", "起来", "下去", "里", "中", "内", "上", "下", "一样"))
        ):
            return False
        if right_text[:1] == "来" and left_text.endswith(("气", "回", "出", "上", "下", "进")):
            return False
        if (
            right_text[:1] in {"最", "更"}
            and "是" in left_context
            and not left_context.endswith(("里", "中", "内", "上", "下"))
        ):
            return False
        if right_text[:1] == "系" and left_text.endswith("体"):
            return False
        if right_text[:1] == "品" and left_text.endswith("产"):
            return False
        if right_text[:1] == "角" and left_text.endswith(("上", "下")):
            return False
        left_id = str(left.get("id") or "")
        right_id = str(right.get("id") or "")
        if re.sub(r"-c\d+$", "", left_id) == re.sub(r"-c\d+$", "", right_id) and "-c" in left_id:
            return False
        if (
            left_text[-1:].isascii()
            and right_text[:1].isascii()
            and left_text[-1:].isalnum()
            and right_text[:1].isalnum()
            and left_text.casefold() != right_text.casefold()
        ):
            return False
        return True

    context = build_layout_context(style, int(width), int(height)) if style is not None and width and height else None
    hard_width = float(layout.get("hard_width_px") or (context.hard_width if context is not None else 0.0))
    comfort_width = float(context.comfort_width if context is not None else hard_width)
    correction_internal_breaks = {
        after_i
        for row in corrections_raw
        for after_i in range(row["start_i"], row["end_i"])
    }
    allowed_break_indices -= deleted_indices
    allowed_break_indices -= correction_internal_breaks
    allowed_break_scores = {
        after_i: score for after_i, score in allowed_break_scores.items()
        if after_i in allowed_break_indices
    }
    allowed_break_meta = {
        after_i: meta for after_i, meta in allowed_break_meta.items()
        if after_i in allowed_break_indices
    }

    # A short vocative belongs with the following direct speech.  Models
    # sometimes mark both sides mandatory, producing a one-word caption such
    # as “小李”.  Keep the boundary available but downgrade it so the width
    # solver can merge the address with “你的前途……”.
    for after_i, meta in allowed_break_meta.items():
        left_context = "".join(corrected_pieces[max(0, after_i - 11) : after_i + 1]).strip()
        right_prefix = "".join(corrected_pieces[after_i + 1 : min(len(corrected_pieces), after_i + 5)]).strip()
        if _is_time_enumeration_boundary(left_context, right_prefix):
            first_item_in_condition = (
                any(marker in left_context for marker in ("如果", "假如", "要是"))
                and left_context.count("年") == 1
            )
            meta["grade"] = "acceptable" if first_item_in_condition else "preferred"
            meta["score"] = 1.0 if first_item_in_condition else min(3.0, float(meta.get("score", 3.0)))
            meta["reason"] = (
                "条件句后的首个时间枚举项不宜过早切断"
                if first_item_in_condition
                else "连续时间枚举应按宽度平衡，不强制在第一个年份后切断"
            )
            allowed_break_scores[after_i] = float(meta["score"])
        elif (
            re.search(
                r"(?:(?:小|老)[\u4e00-\u9fff]|[\u4e00-\u9fff](?:总|老师|哥|姐|先生|女士|老板))$",
                left_context,
            )
            and right_prefix.startswith(("你", "您", "我", "他", "她", "我们", "你们", "他们"))
        ):
            meta["grade"] = "preferred"
            meta["score"] = min(3.0, float(meta.get("score", 3.0)))
            meta["reason"] = "称呼应与后续直接引语共同呈现，避免孤立短字幕"
            allowed_break_scores[after_i] = float(meta["score"])

    mandatory_break_indices = {
        after_i
        for after_i, meta in allowed_break_meta.items()
        if str(meta.get("grade") or "") == "mandatory"
    }

    # The AI already proposed these boundaries; the compiler merely upgrades
    # an unmistakable punctuationless clause closure so two parallel questions
    # are not merged just because their combined width happens to fit.
    for after_i, meta in allowed_break_meta.items():
        if after_i >= last_index:
            continue
        left_context = "".join(corrected_pieces[max(0, after_i - 9) : after_i + 1]).strip()
        right_prefix = "".join(corrected_pieces[after_i + 1 : min(len(corrected_pieces), after_i + 5)]).strip()
        vocative_continuation = bool(
            re.search(
                r"(?:(?:小|老)[\u4e00-\u9fff]|[\u4e00-\u9fff](?:总|老师|哥|姐|先生|女士|老板))$",
                left_context,
            )
            and right_prefix.startswith(("你", "您", "我", "他", "她", "我们", "你们", "他们"))
        )
        if (
            left_context.endswith(("谁", "什么问题", "为什么", "怎么做", "多少"))
            and right_prefix[:1] in {"你", "我", "他", "她", "它", "谁", "这", "那"}
        ) or (
            left_context.endswith("了")
            and right_prefix.startswith(("后面", "然后", "接着", "但是", "所以", "其实", "否则", "不过"))
        ) or (
            right_prefix.startswith(("点", "点击", "打开", "进入", "选择", "关注", "添加", "联系", "私信", "扫码"))
        ) or (
            right_prefix.startswith((
                "很多人", "有人", "大家", "人们", "我朋友", "我们", "他们", "她们",
                "我的", "你的", "他的", "她的",
                "您的",
                "而我", "而你", "而他", "而她", "而我们", "而他们",
            ))
            and not vocative_continuation
        ) or (
            re.match(r"(?:19|20)\d{2}年", right_prefix)
        ) or (
            left_context.endswith("了") and right_prefix.startswith(("从", "由"))
        ) or (
            left_context.endswith(("一样", "相同", "不同"))
            and right_prefix.startswith(("不是", "并不是", "但", "但是", "不过"))
        ) or (
            left_context.endswith("之后")
            and right_prefix.startswith(("会不会", "能不能", "是不是", "有没有"))
        ) or (
            left_context.endswith("也是")
            and right_prefix.startswith(("之前", "现在", "后来", "当时", "原来", "曾经"))
        ) or (
            right_prefix.startswith(("完全没有", "这样就", "就能", "就可以", "从而", "因此"))
            and left_context[-1:] not in {"我", "你", "他", "她", "它", "您", "的", "地", "得"}
        ) or (
            len(re.findall(r"(?:你|我|他|她|它|我们|你们|他们)的", left_context)) >= 2
            and right_prefix.startswith(("自动", "开始", "生成", "进行", "进入", "帮助", "实现", "完成"))
        ):
            meta["grade"] = "mandatory"
            meta["score"] = 4.0
            meta["reason"] = "AI 候选命中明确句义/话题切换，确定性升级为强边界"
            mandatory_break_indices.add(after_i)

    protected_term_breaks, lexical_boundary_source = _lexical_protected_breaks(corrected_pieces)

    effective_captions_raw: list[dict[str, Any]] = []
    ai_break_repairs: list[dict[str, Any]] = []
    validated_local_repairs: list[dict[str, Any]] = []
    relaxed_dependency_breaks: set[int] = set()

    def source_group(index: int) -> str:
        value = str(tokens[index].get("id") or "")
        match = re.match(r"^(u\d+|s\d+)", value)
        return match.group(1) if match else re.split(r"-(?:w|edit)-?", value, maxsplit=1)[0]

    number_expression_chars = set("零〇一二三四五六七八九十百千万亿两点年月日号0123456789.%％")
    numeric_unit_prefixes = (
        "块", "元", "万", "亿", "家", "个", "条", "次", "年", "月", "日", "号",
        "点", "分", "秒", "岁", "米", "斤", "杯", "张", "台", "套", "份", "名", "位",
        "款", "期", "折", "倍", "%", "％",
    )

    def locally_safe_boundary(after_i: int, *, allow_dependency_tail: bool = False) -> bool:
        if after_i in correction_internal_breaks or after_i in protected_term_breaks:
            return False
        left_text = corrected_pieces[after_i].strip()
        right_text = corrected_pieces[after_i + 1].strip() if after_i + 1 < len(corrected_pieces) else ""
        right_prefix = "".join(corrected_pieces[after_i + 1 : min(len(corrected_pieces), after_i + 5)]).strip()
        left_context = "".join(corrected_pieces[max(0, after_i - 8) : after_i + 1]).strip()
        # A visible caption ending in a bare negator is never readable.  Keep
        # this outside the dependency-tail relaxation so an emergency width
        # path cannot emit "承认自己不 / 懂".
        colloquial_yes_no = (
            left_text[-1:] == "不"
            and right_prefix.startswith(("如果", "假如", "要是", "倘若"))
        )
        if left_text[-1:] in {"不", "没", "未", "无", "别", "莫"} and not colloquial_yes_no:
            return False
        if left_text[-1:] in {"比", "跟", "和", "与", "或", "而", "但", "把", "将", "被", "让", "给", "在", "从", "向", "对", "为", "因"}:
            return False
        if left_context.endswith("自我") and not right_prefix.startswith(
            ("是", "不是", "也", "都", "会", "能", "要", "想", "不", "没", "已经", "正在", "却")
        ) and not left_context.endswith(("认识自我", "发现自我", "找回自我", "成为自我", "坚持自我")):
            return False
        modal_ba_boundary = _is_modal_ba_boundary(left_context, right_prefix)
        adverbial_ba_boundary = _is_adverbial_ba_boundary(left_context, right_prefix)
        topic_is_boundary = _is_topic_is_boundary(left_context, right_prefix)
        nominalized_de_boundary = _is_nominalized_de_boundary(left_context, right_prefix)
        sentence_final_de_boundary = _is_sentence_final_de_boundary(left_context, right_prefix)
        choice_frame_boundary = _is_choice_frame_boundary(left_context, right_prefix)
        locative_posture_boundary = _is_locative_posture_boundary(left_context, right_prefix)
        if (
            _is_open_time_range_boundary(left_context, right_prefix)
            or _is_open_time_modifier_boundary(left_context, right_prefix)
            or _is_pronoun_time_modifier_boundary(left_context, right_prefix)
            or _is_domain_direction_boundary(left_context, right_prefix)
            or _is_pronoun_attributive_boundary(left_context, right_prefix)
            or _is_open_adverb_chain_boundary(left_context, right_prefix)
            or _is_open_quantity_head_boundary(left_context)
            or _is_split_numeric_unit_boundary(left_context, right_prefix)
            or _is_open_because_subject_boundary(left_context, right_prefix)
            or _is_open_causative_subject_boundary(left_context)
            or _is_open_condition_subject_boundary(left_context)
            or _is_early_condition_time_boundary(left_context, right_prefix)
        ):
            return False
        if (
            not allow_dependency_tail
            and _has_open_dependency_tail(left_context)
            and not modal_ba_boundary
            and not adverbial_ba_boundary
            and not topic_is_boundary
            and not nominalized_de_boundary
            and not sentence_final_de_boundary
            and not choice_frame_boundary
            and not locative_posture_boundary
        ):
            return False
        if (
            not allow_dependency_tail
            and any(left_context.endswith(word) for word in DEPENDENCY_LEFT_WORDS)
            and not modal_ba_boundary
            and not adverbial_ba_boundary
            and not topic_is_boundary
            and not nominalized_de_boundary
            and not sentence_final_de_boundary
            and not choice_frame_boundary
            and not locative_posture_boundary
        ):
            return False
        if re.search(
            r"(?:这|那|哪|每)(?:个|位|条|家|种|套|台|份|次|件|片|张|座|本|辆)$",
            left_context,
        ):
            return False
        # A copular predicate ending at a raw cardinal+classifier still lacks
        # its head noun (e.g. “是三个 / 平台”).  Existential quantity frames such
        # as “有一批 / 从来……” are intentionally not covered by this rule.
        if re.search(r"(?:是|为|成为)[零〇一二三四五六七八九十百千万两0-9]+(?:个|条|家|种|套|台|份|次|件)$", left_context):
            return False
        if left_text[-1:] in {"我", "你", "他", "她", "它", "您"} and right_prefix.startswith("自己"):
            return False
        if left_text[-1:] in {"我", "你", "他", "她", "它", "您"} and right_prefix.startswith(
            (
                "想", "要", "认为", "觉得", "希望", "需要", "可以", "会", "能", "正在", "已经",
                "也", "都", "并", "不", "没", "是", "才", "就", "还",
                "突然", "直接", "马上", "立即", "反而",
            )
        ):
            return False
        if right_prefix.startswith(("都是", "就是", "才是", "也是")):
            return False
        if (
            right_prefix.startswith(("不是", "没有"))
            and not left_context.endswith(("了", "过", "完", "起来", "下去", "里", "中", "内", "上", "下", "一样"))
        ):
            return False
        if (
            left_text[-1:] in number_expression_chars
            and right_text[:1] in number_expression_chars
            and not _is_time_enumeration_boundary(left_context, right_prefix)
        ):
            return False
        if left_text[-1:].isdigit() and right_prefix.startswith(numeric_unit_prefixes):
            return False
        if right_text[:1] in {"的", "地", "得", "了", "过", "着"}:
            return False
        return True

    def lexically_safe_boundary(after_i: int) -> bool:
        """Keep deterministic vetoes limited to boundaries that are provably corrupt."""
        if after_i >= last_index:
            return True
        if (
            not hard_boundary_allowed(after_i)
            or after_i in correction_internal_breaks
            or after_i in protected_term_breaks
        ):
            return False
        left_text = corrected_pieces[after_i].strip()
        right_text = corrected_pieces[after_i + 1].strip()
        right_prefix = "".join(
            corrected_pieces[after_i + 1 : min(len(corrected_pieces), after_i + 5)]
        ).strip()
        if (
            left_text[-1:] in number_expression_chars
            and right_text[:1] in number_expression_chars
            and not _is_time_enumeration_boundary(left_text, right_prefix)
        ):
            return False
        if left_text[-1:].isdigit() and right_prefix.startswith(numeric_unit_prefixes):
            return False
        left_id = str(tokens[after_i].get("id") or "")
        right_id = str(tokens[after_i + 1].get("id") or "")
        if re.sub(r"-c\d+$", "", left_id) == re.sub(r"-c\d+$", "", right_id) and "-c" in left_id:
            return False
        if (
            left_text[-1:].isascii()
            and right_text[:1].isascii()
            and left_text[-1:].isalnum()
            and right_text[:1].isalnum()
            and left_text.casefold() != right_text.casefold()
        ):
            return False
        return True

    def ai_boundary_allowed(after_i: int) -> bool:
        # The model owns semantic segmentation.  The compiler may veto only
        # boundaries that are structurally corrupt (inside a token/correction,
        # protected term, number-unit expression or ASCII word).  Requiring a
        # second overlapping vote made the first window of unseen videos
        # impossible to split and recreated a hidden local semantic judge.
        return lexically_safe_boundary(after_i)

    # A caption must never bridge a long silence between two ASR utterances.
    # This does not guess semantic punctuation: it promotes only a boundary
    # that has already passed the lexical/grammar safety checks above.  It also
    # prevents subtitles from lingering across multi-second dead air.
    for after_i in range(last_index):
        token_end = float(tokens[after_i].get("end", tokens[after_i].get("start", 0)) or 0)
        next_start = float(tokens[after_i + 1].get("start", token_end) or token_end)
        pause_seconds = max(0.0, next_start - token_end)
        if (
            pause_seconds >= 0.65
            and source_group(after_i) != source_group(after_i + 1)
            and locally_safe_boundary(after_i)
        ):
            allowed_break_indices.add(after_i)
            allowed_break_scores[after_i] = max(4.0, allowed_break_scores.get(after_i, 0.0))
            allowed_break_meta[after_i] = {
                **allowed_break_meta.get(after_i, {}),
                "after_i": after_i,
                "grade": "mandatory",
                "score": 4.0,
                "reason": f"ASR 话语切换且停顿 {pause_seconds:.2f}s，语法安全",
                "source": "validated_long_pause_boundary",
            }
            mandatory_break_indices.add(after_i)

    # A completed aspect clause followed by a new source/range construction
    # is a deterministic clause transition, not a pixel-layout guess:
    # “现在四年过去了 / 从一家店到现在的23家店”.  Add it even when the
    # punctuationless model omitted the boundary.
    for after_i in range(last_index):
        left_context = "".join(corrected_pieces[max(0, after_i - 11) : after_i + 1]).strip()
        right_prefix = "".join(corrected_pieces[after_i + 1 : min(len(corrected_pieces), after_i + 6)]).strip()
        completed_range_transition = (
            left_context.endswith("了")
            and right_prefix.startswith((
                "从", "由", "不是", "并不是", "但是", "可是", "不过", "所以", "因此",
            ))
        )
        completed_object_action_transition = (
            any(left_context.casefold().endswith(term.casefold()) for term in DEFAULT_PROTECTED_TERMS)
            and right_prefix.startswith((
                "帮", "跑通", "重塑", "生成", "开始", "实现", "完成", "进入", "发布", "挂上",
            ))
        )
        attributive_person_topic_transition = (
            re.search(r"的(?:老板|客户|企业|院长|老师)$", left_context) is not None
            and right_prefix.startswith(("生意", "业务", "门店", "公司", "产品", "系统"))
        )
        quoted_question_transition = (
            left_context.endswith(("问我", "问你", "问他", "问她", "问我们", "问他们"))
            and right_prefix.startswith(("你", "我", "他", "她", "你们", "我们", "他们"))
        )
        question_condition_transition = (
            left_context.endswith(("不", "吗", "么"))
            and right_prefix.startswith(("如果", "假如", "要是"))
        )
        condition_result_transition = (
            any(marker in left_context for marker in ("如果", "假如", "要是"))
            and right_prefix.startswith(("可能", "那么", "那就", "就会", "就能", "便会", "会不会"))
        )
        comparison_explanation_transition = (
            left_context.endswith(("一样", "相同", "不同"))
            and right_prefix.startswith(("不是", "并不是", "但", "但是", "不过"))
        )
        repeated_predicate_transition = _is_repeated_predicate_clause_boundary(
            left_context, right_prefix
        )
        if repeated_predicate_transition:
            # Dictionary segmentation may read the raw concatenation as one
            # lexical word (for example 图画) even though the timing-free
            # transcript is actually “……的图 / 画的都是……”. The completed
            # clause + repeated predicate pattern is stronger evidence than
            # that ambiguous dictionary join.
            protected_term_breaks.discard(after_i)
        vocative_transition = (
            left_context.endswith(("说", "说道", "问", "问道", "喊", "喊道", "回答", "诧异", "惊讶"))
            and re.match(
                r"(?:(?:小|老)[\u4e00-\u9fff]|[\u4e00-\u9fff](?:总|老师|哥|姐|先生|女士|老板))",
                right_prefix,
            ) is not None
        )
        if (
            (
                completed_range_transition
                or completed_object_action_transition
                or attributive_person_topic_transition
                or quoted_question_transition
                or question_condition_transition
                or condition_result_transition
                or comparison_explanation_transition
                or repeated_predicate_transition
                or vocative_transition
            )
            and locally_safe_boundary(after_i)
        ):
            allowed_break_indices.add(after_i)
            allowed_break_scores[after_i] = 4.0
            allowed_break_meta[after_i] = {
                **allowed_break_meta.get(after_i, {}),
                "after_i": after_i,
                "grade": "mandatory",
                "score": 4.0,
                "reason": "确定性句法检查确认前后已切换为新分句",
                "source": "validated_clause_transition",
            }
            mandatory_break_indices.add(after_i)

    # Consecutive completed year-duration items form a readable enumeration.
    # This is a preferred width escape hatch, not a forced sentence boundary.
    for after_i in range(last_index):
        left_context = "".join(corrected_pieces[max(0, after_i - 11) : after_i + 1]).strip()
        right_prefix = "".join(corrected_pieces[after_i + 1 : min(len(corrected_pieces), after_i + 6)]).strip()
        if _is_time_enumeration_boundary(left_context, right_prefix) and locally_safe_boundary(after_i):
            allowed_break_indices.add(after_i)
            allowed_break_scores[after_i] = max(3.0, allowed_break_scores.get(after_i, 0.0))
            allowed_break_meta[after_i] = {
                **allowed_break_meta.get(after_i, {}),
                "after_i": after_i,
                "grade": "preferred",
                "score": 3.0,
                "reason": "连续时间枚举中的完整年份项",
                "source": "validated_time_enumeration_boundary",
            }

    def solve_split_path(start_i: int, end_i: int, candidate_ends: list[int]) -> list[dict[str, Any]]:
        ordered_ends = sorted(set(candidate_ends))
        if end_i not in ordered_ends:
            ordered_ends.append(end_i)
        active_mandatory_breaks = {
            index
            for index in mandatory_break_indices.intersection(ordered_ends)
            if locally_safe_boundary(index)
        }
        best: dict[int, tuple[float, int | None]] = {start_i: (0.0, None)}
        for cursor in range(start_i, end_i + 1):
            if cursor not in best:
                continue
            next_mandatory = min(
                (index for index in active_mandatory_breaks if cursor <= index < end_i),
                default=None,
            )
            for candidate_end in ordered_ends:
                if candidate_end < cursor:
                    continue
                if next_mandatory is not None and candidate_end > next_mandatory:
                    break
                text = "".join(corrected_pieces[cursor : candidate_end + 1]).strip()
                if visible_caption_character_count(text) > MAX_AUTO_CAPTION_CHARACTERS:
                    break
                measured = measure_text(text, context) if context is not None else 0.0
                if hard_width and measured > hard_width + 0.5:
                    break
                next_cursor = candidate_end + 1
                ratio = measured / max(1.0, comfort_width)
                pause = (
                    max(0.0, float(tokens[candidate_end + 1].get("start", 0)) - float(tokens[candidate_end].get("end", 0)))
                    if candidate_end + 1 < len(tokens) else 0.0
                )
                utterance_boundary = (
                    candidate_end + 1 < len(tokens)
                    and source_group(candidate_end) != source_group(candidate_end + 1)
                )
                left_tail = corrected_pieces[candidate_end].strip()[-1:]
                dependency_penalty = 0.9 if left_tail in {"的", "地", "得", "把", "将", "在", "让", "向", "从", "跟", "和", "与", "而", "因", "为", "可"} else 0.0
                if candidate_end < end_i and not locally_safe_boundary(candidate_end):
                    # Local grammar is a tie-breaker, never a veto.  This keeps
                    # a safer AI-proposed alternative ahead when one exists,
                    # while still allowing the only physically valid model
                    # boundary on unseen phrasing.
                    dependency_penalty += 4.0
                segment_token_count = candidate_end - cursor + 1
                # Do not optimize a long phrase into “十个字 / 两个字” merely
                # because the trailing fragment is the final range.  A genuine
                # two-character utterance remains possible; this is a ranking
                # penalty only, so it loses to a balanced alternative when one
                # exists but is still used when timing/mandatory boundaries
                # leave no other path.
                short_segment_penalty = (
                    8.0
                    if segment_token_count <= 2 and (end_i - start_i + 1) > 2
                    else 0.0
                )
                # Semantic quality comes exclusively from the AI boundary
                # rating. Do not guess Chinese syntax from the first word of
                # the next caption; that heuristic produced breaks such as
                # “今年有 / 一批……”.
                semantic_bonus = allowed_break_scores.get(candidate_end, 0.0) * 1.5
                signal_bonus = min(1.8, pause * 4.0) + (1.15 if utterance_boundary else 0.0) + semantic_bonus
                # Prefer the fewest physical splits. Pause/utterance signals
                # choose between equally short valid paths; they must not
                # create extra one- or two-word captions by themselves.
                # A preferred micro-boundary is evidence, not an instruction
                # to emit another caption. The base split cost must stay above
                # the semantic bonus so adjacent micro-blocks merge whenever
                # the combined text is still readable and fits. Real sentence
                # boundaries retain pause/utterance evidence and still win.
                cost = best[cursor][0] + (ratio - 0.82) ** 2 * 1.4 + 5.5 + dependency_penalty + short_segment_penalty - signal_bonus
                previous = best.get(next_cursor)
                if previous is None or cost < previous[0]:
                    best[next_cursor] = (cost, cursor)
        target = end_i + 1
        if target not in best:
            return []
        ranges: list[dict[str, Any]] = []
        cursor = target
        while cursor > start_i:
            previous_cursor = best[cursor][1]
            if previous_cursor is None:
                return []
            ranges.append({"start_i": previous_cursor, "end_i": cursor - 1, "confidence": 1.0})
            cursor = previous_cursor
        ranges.reverse()
        return ranges

    def describe_split_failure(start_i: int, end_i: int, candidate_ends: list[int]) -> str:
        ordered_ends = sorted({*candidate_ends, end_i})
        reachable: set[int] = {start_i}
        furthest = start_i
        for cursor in range(start_i, end_i + 1):
            if cursor not in reachable:
                continue
            furthest = max(furthest, cursor)
            for candidate_end in ordered_ends:
                if candidate_end < cursor:
                    continue
                text = "".join(corrected_pieces[cursor : candidate_end + 1]).strip()
                if visible_caption_character_count(text) > MAX_AUTO_CAPTION_CHARACTERS:
                    break
                measured = measure_text(text, context) if context is not None else 0.0
                if hard_width and measured > hard_width + 0.5:
                    break
                reachable.add(candidate_end + 1)
        conflict_end = min(end_i, furthest + MAX_AUTO_CAPTION_CHARACTERS + 8)
        conflict = "".join(corrected_pieces[furthest : conflict_end + 1]).strip()
        rejected_boundaries: list[str] = []
        for after_i in sorted(allowed_break_indices):
            if after_i < furthest or after_i > conflict_end or ai_boundary_allowed(after_i):
                continue
            left = "".join(corrected_pieces[max(furthest, after_i - 7) : after_i + 1]).strip()
            right = "".join(corrected_pieces[after_i + 1 : min(end_i + 1, after_i + 9)]).strip()
            rejected_boundaries.append(f"token {after_i}：“{left}｜{right}”")
        required_end = min(end_i - 1, furthest + MAX_AUTO_CAPTION_CHARACTERS - 1)
        detail = (
            f"首个不可达 token={furthest}，冲突片段=“{conflict}”；"
            f"本轮必须在 token {furthest}-{required_end} 内新增至少一个双向完整的边界"
        )
        if rejected_boundaries:
            detail += "；以下旧边界已被确定性结构安全门拒绝，禁止重复：" + "、".join(rejected_boundaries[:4])
        return detail

    # An unsafe outer model boundary cannot be repaired while each model
    # caption is solved independently: the solver would keep carrying that
    # boundary as the forced end of one range. Merge adjacent source captions
    # across such a boundary first, then solve the combined token interval.
    # This removes the bad boundary; it does not relax any lexical rule.
    merged_model_captions: list[dict[str, Any]] = []
    model_cursor = 0
    while model_cursor < len(captions_raw):
        merged = dict(captions_raw[model_cursor])
        merged_from = [model_cursor + 1]
        while (
            int(merged["end_i"]) < last_index
            and not ai_boundary_allowed(int(merged["end_i"]))
            and model_cursor + 1 < len(captions_raw)
            and int(captions_raw[model_cursor + 1]["start_i"]) == int(merged["end_i"]) + 1
        ):
            model_cursor += 1
            following = captions_raw[model_cursor]
            merged["end_i"] = int(following["end_i"])
            merged["confidence"] = min(
                float(merged.get("confidence", 1.0) or 1.0),
                float(following.get("confidence", 1.0) or 1.0),
            )
            merged_from.append(model_cursor + 1)
        if len(merged_from) > 1:
            merged["merged_model_captions"] = merged_from
        merged_model_captions.append(merged)
        model_cursor += 1

    for model_caption_index, row in enumerate(merged_model_captions, start=1):
        start_i, end_i = row["start_i"], row["end_i"]
        model_text = "".join(corrected_pieces[start_i : end_i + 1]).strip()
        model_characters = visible_caption_character_count(model_text)
        model_width = measure_text(model_text, context) if context is not None else 0.0
        if (
            model_characters <= MAX_AUTO_CAPTION_CHARACTERS
            and (not hard_width or model_width <= hard_width + 0.5)
            and (end_i >= last_index or ai_boundary_allowed(end_i))
            and not any(start_i <= index < end_i for index in mandatory_break_indices)
        ):
            effective_captions_raw.append({**row, "boundary_validation_source": "ai"})
            continue
        ai_candidate_ends = sorted(
            after_i
            for after_i in allowed_break_indices
            if start_i <= after_i < end_i and ai_boundary_allowed(after_i)
        )
        ranges = solve_split_path(start_i, end_i, [*ai_candidate_ends, end_i])
        repair_source = "deepseek_allowed_breaks"
        if not ranges and allow_local_pixel_repair:
            local_candidate_ends = [
                after_i
                for after_i in range(start_i, end_i)
                if locally_safe_boundary(after_i)
            ]
            ranges = solve_split_path(start_i, end_i, [*local_candidate_ends, end_i])
            repair_source = "validated_local_pixel_wrap"
        if not ranges and allow_local_pixel_repair:
            # Some very narrow presets make a fully independent phrase
            # physically impossible (for example a long attributive phrase).
            # Relax only the dependency-tail rule; lexical word boundaries,
            # corrections, numbers and protected terms remain inviolable.
            relaxed_candidate_ends = [
                after_i
                for after_i in range(start_i, end_i)
                if locally_safe_boundary(after_i, allow_dependency_tail=True)
            ]
            ranges = solve_split_path(start_i, end_i, [*relaxed_candidate_ends, end_i])
            if ranges:
                relaxed_dependency_breaks.update(item["end_i"] for item in ranges[:-1])
                repair_source = "validated_local_dependency_wrap"
        if not ranges:
            failure_detail = describe_split_failure(start_i, end_i, ai_candidate_ends)
            raise ValueError(
                f"captions[{model_caption_index}]={model_characters}字/{model_width:.1f}px，"
                f"硬上限={MAX_AUTO_CAPTION_CHARACTERS}字/{hard_width:.1f}px；"
                + (
                    "AI 与已验证本地像素边界均无法生成合法拆分路径"
                    if allow_local_pixel_repair
                    else "AI 最终断句超过真实像素硬上限；本地编译器不会新增或移动语义断点"
                )
                + "；" + failure_detail
            )
        for split_row in ranges:
            split_row["confidence"] = row["confidence"]
            split_end_i = int(split_row["end_i"])
            split_row["boundary_validation_source"] = (
                "ai"
                if split_end_i == end_i or split_end_i in ai_candidate_ends
                else (
                    "relaxed_local"
                    if repair_source == "validated_local_dependency_wrap"
                    else "local"
                )
            )
        effective_captions_raw.extend(ranges)
        repair = {
            "model_caption": model_caption_index,
            "source_indices": [start_i, end_i],
            "model_width_px": round(model_width, 1),
            "split_after_i": [item["end_i"] for item in ranges[:-1]],
            "source": repair_source,
        }
        if repair_source == "deepseek_allowed_breaks":
            ai_break_repairs.append(repair)
        else:
            validated_local_repairs.append(repair)

    captions: list[dict[str, Any]] = []
    semantic_breaks: list[dict[str, Any]] = []
    overflows: list[str] = []
    character_overflows: list[str] = []
    advisory_index_overruns: list[dict[str, int]] = []
    for item_index, row in enumerate(effective_captions_raw, start=1):
        start_i, end_i = row["start_i"], row["end_i"]
        hard_end_i = int(tokens[start_i].get("hard_end_i", last_index))
        if end_i > hard_end_i:
            advisory_index_overruns.append({"caption": item_index, "end_i": end_i, "hard_end_i": hard_end_i})
        boundary_validation_source = str(row.get("boundary_validation_source") or "ai")
        if boundary_validation_source == "local":
            boundary_valid = locally_safe_boundary(end_i)
        elif boundary_validation_source == "relaxed_local":
            boundary_valid = (
                end_i in relaxed_dependency_breaks
                and locally_safe_boundary(end_i, allow_dependency_tail=True)
            )
        else:
            boundary_valid = ai_boundary_allowed(end_i)
        if item_index < len(effective_captions_raw) and not boundary_valid:
            diagnostic_left = "".join(
                corrected_pieces[max(0, end_i - 8) : end_i + 1]
            ).strip()
            diagnostic_right = "".join(
                corrected_pieces[end_i + 1 : min(len(corrected_pieces), end_i + 10)]
            ).strip()
            raise ValueError(
                f"captions[{item_index}] 使用了非法词中或承接字边界："
                f"token={end_i}，source={boundary_validation_source}，"
                f"文本=“{diagnostic_left}｜{diagnostic_right}”，"
                f"ai_safe={ai_boundary_allowed(end_i)}，"
                f"local_safe={locally_safe_boundary(end_i)}，"
                f"relaxed_safe={locally_safe_boundary(end_i, allow_dependency_tail=True)}，"
                f"protected={end_i in protected_term_breaks}"
            )
        display_text = "".join(corrected_pieces[start_i : end_i + 1]).strip()
        if not display_text:
            raise ValueError(f"captions[{item_index}] 本地重建后为空")
        visible_characters = visible_caption_character_count(display_text)
        if visible_characters > MAX_AUTO_CAPTION_CHARACTERS:
            character_overflows.append(
                f"captions[{item_index}]={visible_characters}字>{MAX_AUTO_CAPTION_CHARACTERS}字 文本={display_text}"
            )
        measured = measure_text(display_text, context) if context is not None else 0.0
        if hard_width and measured > hard_width + 0.5:
            overflows.append(f"captions[{item_index}]={measured:.1f}px>{hard_width:.1f}px")
        span = tokens[start_i : end_i + 1]
        caption = {
            "token_ids": [str(token.get("id") or "") for token in span],
            "text": display_text,
            "display_text": display_text,
            "model_display_text": None,
            "source_indices": [start_i, end_i],
            "width_px": round(measured, 1) if context is not None else None,
        }
        captions.append(caption)
        if item_index < len(effective_captions_raw):
            semantic_breaks.append({"after_i": end_i, "confidence": 1.0, "reason": "DeepSeek 索引断句"})
    if character_overflows or overflows:
        details = [*character_overflows, *overflows]
        raise ValueError("字幕硬限制未通过（请一次修正全部项目）：" + "；".join(details))

    validation = {
        "valid": True,
        "errors": [],
        "checked_tokens": len(tokens),
        "caption_coverage": 1.0,
        "caption_token_count": len(caption_indices),
        "deleted_token_count": len(deleted_indices),
        "pixel_overflows": 0,
        "character_overflows": 0,
        "hard_max_characters": MAX_AUTO_CAPTION_CHARACTERS,
        "lexical_boundary_source": lexical_boundary_source,
        "advisory_index_overruns": advisory_index_overruns,
        "ai_break_repairs": ai_break_repairs,
        "validated_local_repairs": validated_local_repairs,
        "caption_text_source": "local_token_reconstruction",
        "layout_capacity": layout,
    }
    return {
        "corrections": corrections,
        "deletion_candidates": deletions,
        "delete_ranges": deletions,
        "repeat_candidates": [item for item in deletions if item["type"] in {"stutter", "false_start", "exact_repeat", "semantic_repeat"}],
        "captions": captions,
        "semantic_breaks": semantic_breaks,
        "final_sentences": captions,
        "break_hints": [],
        "allowed_breaks": [
            {
                "after_token_id": str(tokens[index].get("id") or ""),
                "after_i": index,
                "confidence": 1.0,
                "grade": str(allowed_break_meta.get(index, {}).get("grade") or "acceptable"),
                "score": float(allowed_break_scores.get(index, 2.0)),
                "reason": str(allowed_break_meta.get(index, {}).get("reason") or "DeepSeek 已评定语义边界"),
            }
            for index in sorted(allowed_break_indices)
        ],
        "forbidden_breaks": [],
        "protected_spans": [],
        "layout_capacity": layout,
        "layout_decision": {
            "status": "validated_local" if validated_local_repairs else "ai",
            "source": "holistic_index_decisions_with_validated_pixel_wrap" if validated_local_repairs else "holistic_index_decisions",
            "chunks": [{
                "status": "validated_local" if validated_local_repairs else "ai",
                "source": "holistic_index_decisions_with_validated_pixel_wrap" if validated_local_repairs else "holistic_index_decisions",
                "sentences": captions,
                "ai_break_repairs": ai_break_repairs,
                "validated_local_repairs": validated_local_repairs,
            }],
        },
        "validation": validation,
        "warnings": [],
    }


def _materialize_holistic_result_legacy(
    parsed: dict[str, Any],
    tokens: list[dict[str, Any]],
    layout: dict[str, Any],
    *,
    style: dict[str, Any] | None,
    width: int | None,
    height: int | None,
) -> dict[str, Any]:
    if not tokens:
        raise ValueError("完整分析没有输入 token")
    last_index = len(tokens) - 1

    def indexed_ranges(key: str, *, min_confidence: float = 0.0) -> list[dict[str, Any]]:
        values = parsed.get(key)
        if not isinstance(values, list):
            raise ValueError(f"{key} 必须是数组")
        rows: list[dict[str, Any]] = []
        for item_index, item in enumerate(values, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"{key}[{item_index}] 必须是对象")
            try:
                start_i, end_i = int(item.get("start_i")), int(item.get("end_i"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key}[{item_index}] 索引必须是整数") from exc
            if start_i < 0 or end_i < start_i or end_i > last_index:
                raise ValueError(f"{key}[{item_index}] 索引越界或顺序错误")
            confidence = float(item.get("confidence", 1.0 if key == "captions" else 0.0))
            if not 0 <= confidence <= 1 or confidence < min_confidence:
                raise ValueError(f"{key}[{item_index}] 置信度低于 {min_confidence:.2f}")
            rows.append({**item, "start_i": start_i, "end_i": end_i, "confidence": confidence})
        return rows

    corrections_raw = indexed_ranges("corrections", min_confidence=0.92)
    deletions_raw = indexed_ranges("deletions")
    def hard_boundary_allowed(after_i: int) -> bool:
        if after_i < 0 or after_i >= last_index:
            return after_i == last_index
        left = tokens[after_i]
        right = tokens[after_i + 1]
        right_text = str(right.get("text") or "").strip()
        if right_text[:1] in {"的", "了", "系", "品", "角"}:
            return False
        left_id = str(left.get("id") or "")
        right_id = str(right.get("id") or "")
        if re.sub(r"-c\d+$", "", left_id) == re.sub(r"-c\d+$", "", right_id) and "-c" in left_id:
            return False
        left_text = str(left.get("text") or "").strip()
        if left_text[-1:].isascii() and right_text[:1].isascii() and left_text[-1:].isalnum() and right_text[:1].isalnum():
            return False
        return True
    for key, rows in (("corrections", corrections_raw), ("deletions", deletions_raw)):
        occupied: set[int] = set()
        for row in rows:
            indexes = set(range(row["start_i"], row["end_i"] + 1))
            if occupied & indexes:
                raise ValueError(f"{key} 范围重叠")
            occupied.update(indexes)
    corrected_pieces = [str(token.get("text") or "") for token in tokens]
    corrections: list[dict[str, Any]] = []
    for row in corrections_raw:
        replacement = str(row.get("replacement") or "").strip()
        if not replacement:
            raise ValueError("corrections replacement 不能为空")
        corrected_pieces[row["start_i"]] = replacement
        for index in range(row["start_i"] + 1, row["end_i"] + 1):
            corrected_pieces[index] = ""
        span = tokens[row["start_i"] : row["end_i"] + 1]
        corrections.append({
            "token_ids": [str(token.get("id") or "") for token in span],
            "replacement": replacement,
            "confidence": row["confidence"],
            "reason": str(row.get("reason") or "")[:300],
            "source_indices": [row["start_i"], row["end_i"]],
        })
    allowed_delete_types = {"stutter", "false_start", "exact_repeat", "semantic_repeat", "filler", "redundant"}
    deletions: list[dict[str, Any]] = []
    for row in deletions_raw:
        span = tokens[row["start_i"] : row["end_i"] + 1]
        kind = str(row.get("type") or "redundant")
        if kind not in allowed_delete_types:
            raise ValueError(f"不支持的删除类型：{kind}")
        deletions.append({
            "token_ids": [str(token.get("id") or "") for token in span],
            "type": kind,
            "confidence": row["confidence"],
            "reason": str(row.get("reason") or "")[:300],
            "source_indices": [row["start_i"], row["end_i"]],
        })
    segmented_text = str(parsed.get("segmented_text") or "").strip()
    if not segmented_text:
        raise ValueError("segmented_text 不能为空")
    parts = re.split(r"[｜|]", segmented_text)
    if not parts or any(not part for part in parts):
        raise ValueError("segmented_text 包含空字幕段")
    def normalize_segment_text(value: Any) -> str:
        return "".join(
            char for char in str(value or "").casefold()
            if not (char.isspace() or unicodedata.category(char).startswith(("P", "Z")))
        )
    normalized_parts = [normalize_segment_text(part) for part in parts]
    full_normalized_pieces = [normalize_segment_text(piece) for piece in corrected_pieces]
    deleted_indices = {
        index
        for row in deletions_raw
        for index in range(row["start_i"], row["end_i"] + 1)
    }
    post_delete_pieces = ["" if index in deleted_indices else piece for index, piece in enumerate(corrected_pieces)]
    post_delete_normalized_pieces = [normalize_segment_text(piece) for piece in post_delete_pieces]
    joined_model_text = "".join(normalized_parts)
    if joined_model_text == "".join(full_normalized_pieces):
        alignment_pieces = list(corrected_pieces)
        normalized_pieces = full_normalized_pieces
        captions_exclude_deletions = False
    elif joined_model_text == "".join(post_delete_normalized_pieces):
        alignment_pieces = post_delete_pieces
        normalized_pieces = post_delete_normalized_pieces
        captions_exclude_deletions = True
    else:
        full_normalized_text = "".join(full_normalized_pieces)
        char_to_token = [
            token_index
            for token_index, piece in enumerate(full_normalized_pieces)
            for _ in piece
        ]
        matcher = difflib.SequenceMatcher(a=full_normalized_text, b=joined_model_text, autojunk=False)
        diff_summary = []
        safe_diff = True
        reconciled_rows: list[dict[str, Any]] = []
        for tag, a0, a1, b0, b1 in matcher.get_opcodes():
            if tag == "equal":
                continue
            diff_summary.append(f"{tag}:原文[{a0}:{a1}]={full_normalized_text[a0:a1]} 模型[{b0}:{b1}]={joined_model_text[b0:b1]}")
            if tag != "delete" or b0 != b1 or a1 <= a0:
                safe_diff = False
                break
            omitted = full_normalized_text[a0:a1]
            chosen_start = a0
            if chosen_start >= len(char_to_token) or chosen_start + len(omitted) - 1 >= len(char_to_token):
                safe_diff = False
                break
            start_i = char_to_token[chosen_start]
            end_i = char_to_token[chosen_start + len(omitted) - 1]
            declared = next(
                (
                    row for row in deletions_raw
                    if start_i >= row["start_i"] and end_i <= row["end_i"]
                ),
                None,
            )
            if declared is not None:
                reconciled_rows.append({
                    **declared,
                    "start_i": start_i,
                    "end_i": end_i,
                    "reason": str(declared.get("reason") or "") + "；按 segmented_text 收缩实际删除范围",
                })
                continue
            repeat_start = chosen_start
            if a0 >= len(omitted) and full_normalized_text[a0 - len(omitted) : a0] == omitted:
                repeat_start = a0 - len(omitted)
            elif full_normalized_text[a1 : a1 + len(omitted)] != omitted:
                safe_diff = False
                break
            repeat_start_i = char_to_token[repeat_start]
            repeat_end_i = char_to_token[repeat_start + len(omitted) - 1]
            reconciled_rows.append({
                "start_i": repeat_start_i,
                "end_i": repeat_end_i,
                "type": "exact_repeat",
                "confidence": 0.99,
                "reason": f"DeepSeek segmented_text 合并了相邻精确重复“{omitted}”",
                "source": "segmented_text_implicit_repeat",
            })
        if safe_diff and reconciled_rows:
            deletions_raw = reconciled_rows
            deletions = []
            for row in reconciled_rows:
                span = tokens[row["start_i"] : row["end_i"] + 1]
                deletions.append({
                    "token_ids": [str(token.get("id") or "") for token in span],
                    "type": str(row.get("type") or "redundant"),
                    "confidence": float(row.get("confidence", 0)),
                    "reason": str(row.get("reason") or "")[:300],
                    "source_indices": [row["start_i"], row["end_i"]],
                    "source": str(row.get("source") or "segmented_text_reconciled"),
                })
            deleted_indices = {
                index
                for row in reconciled_rows
                for index in range(row["start_i"], row["end_i"] + 1)
            }
            post_delete_pieces = ["" if index in deleted_indices else piece for index, piece in enumerate(corrected_pieces)]
            post_delete_normalized_pieces = [normalize_segment_text(piece) for piece in post_delete_pieces]
        if safe_diff and joined_model_text == "".join(post_delete_normalized_pieces):
            alignment_pieces = post_delete_pieces
            normalized_pieces = post_delete_normalized_pieces
            captions_exclude_deletions = True
        else:
            raise ValueError(
                "segmented_text 禁止增删词：规范化后长度 "
                f"{len(joined_model_text)}，完整原文 {len(full_normalized_text)}，"
                f"删除后原文 {len(''.join(post_delete_normalized_pieces))}；差异 {'；'.join(diff_summary[:4])}"
            )
    captions_raw: list[dict[str, Any]] = []
    token_cursor = 0
    for part_index, (part, normalized_part) in enumerate(zip(parts, normalized_parts), start=1):
        start_i = token_cursor
        materialized = ""
        while token_cursor < len(tokens) and len(materialized) < len(normalized_part):
            materialized += normalized_pieces[token_cursor]
            token_cursor += 1
        if materialized != normalized_part:
            raise ValueError(f"segmented_text 第 {part_index} 段断在 token 内部或文字不一致")
        while token_cursor < len(tokens) and normalized_pieces[token_cursor] == "":
            token_cursor += 1
        end_i = token_cursor - 1
        if end_i < start_i:
            raise ValueError(f"segmented_text 第 {part_index} 段没有 token")
        if part_index < len(parts) and not hard_boundary_allowed(end_i):
            raise ValueError(f"segmented_text 第 {part_index} 段使用了非法词中或承接字边界")
        canonical_part = "".join(alignment_pieces[start_i : end_i + 1])
        captions_raw.append({"start_i": start_i, "end_i": end_i, "display_text": canonical_part, "confidence": 1.0})
    if token_cursor != len(tokens):
        raise ValueError("segmented_text 没有覆盖全部 token")
    semantic_breaks = [
        {"after_i": row["end_i"], "confidence": 1.0, "reason": "DeepSeek 完整文本断句"}
        for row in captions_raw[:-1]
    ]
    expected_cursor = 0
    captions: list[dict[str, Any]] = []
    context = build_layout_context(style, int(width), int(height)) if style is not None and width and height else None
    overflows: list[str] = []
    normalized_display_texts = 0
    for caption_index, row in enumerate(captions_raw, start=1):
        if row["start_i"] != expected_cursor:
            raise ValueError(f"captions[{caption_index}] 没有从索引 {expected_cursor} 无缝开始")
        expected_cursor = row["end_i"] + 1
        expected_text = "".join(alignment_pieces[row["start_i"] : row["end_i"] + 1])
        display_text = str(row.get("display_text") or "").strip()
        normalize = lambda value: re.sub(r"[\s，。！？!?；;：:,]", "", str(value or "")).casefold()
        model_display_text = display_text
        if not display_text:
            display_text = expected_text
        elif normalize(display_text) != normalize(expected_text):
            # Indices are the source of truth. Never allow model-added or
            # model-omitted words into the rendered subtitle text.
            normalized_display_texts += 1
            display_text = expected_text
        measured = measure_text(display_text, context) if context is not None else 0.0
        if context is not None and measured > context.hard_width + 0.5:
            overflows.append(f"captions[{caption_index}] {measured:.1f}px>{context.hard_width:.1f}px 文本={display_text}")
        span = tokens[row["start_i"] : row["end_i"] + 1]
        captions.append({
            "token_ids": [str(token.get("id") or "") for token in span],
            "text": display_text,
            "display_text": display_text,
            "model_display_text": model_display_text if model_display_text != display_text else None,
            "source_indices": [row["start_i"], row["end_i"]],
            "width_px": round(measured, 1) if context is not None else None,
        })
    if expected_cursor != len(tokens):
        raise ValueError(f"captions 必须覆盖到最后一个索引 {last_index}")
    if overflows:
        raise ValueError("字幕真实像素超宽：" + "；".join(overflows[:8]))
    validation = {
        "valid": True,
        "errors": [],
        "checked_tokens": len(tokens),
        "caption_coverage": 1.0,
        "pixel_overflows": 0,
        "normalized_display_texts": normalized_display_texts,
        "captions_exclude_deletions": captions_exclude_deletions,
        "layout_capacity": layout,
    }
    return {
        "corrections": corrections,
        "deletion_candidates": deletions,
        "delete_ranges": deletions,
        "repeat_candidates": [item for item in deletions if item["type"] in {"stutter", "false_start", "exact_repeat", "semantic_repeat"}],
        "captions": captions,
        "semantic_breaks": semantic_breaks,
        "segmented_text": segmented_text,
        "final_sentences": captions,
        "break_hints": [],
        "allowed_breaks": [],
        "forbidden_breaks": [],
        "protected_spans": [],
        "layout_capacity": layout,
        "layout_decision": {"status": "ai", "source": "holistic_transcript", "chunks": [{"status": "ai", "source": "holistic_transcript", "sentences": captions}]},
        "validation": validation,
        "warnings": ([f"本地按 token 重建了 {normalized_display_texts} 条 display_text"] if normalized_display_texts else []),
    }


def _caption_ends_from_semantic_breaks(
    tokens: list[dict[str, Any]],
    corrected_pieces: list[str],
    semantic_breaks: list[dict[str, Any]],
    context: Any,
) -> list[int]:
    """Choose only among boundaries explicitly approved by the holistic model."""
    count = len(tokens)
    confidence_by_end = {
        int(item["after_i"]): float(item.get("confidence", 0))
        for item in semantic_breaks
    }
    for index, token in enumerate(tokens[:-1]):
        if token.get("utterance_break_after"):
            confidence_by_end[index] = max(confidence_by_end.get(index, 0), 0.82)
    confidence_by_end[count - 1] = 1.0
    candidates = sorted(confidence_by_end)
    best = [math.inf] * (count + 1)
    previous = [-1] * (count + 1)
    best[0] = 0.0
    for start in range(count):
        if math.isinf(best[start]):
            continue
        for end in candidates:
            if end < start:
                continue
            text = "".join(corrected_pieces[start : end + 1])
            measured = measure_text(text, context)
            if measured > context.hard_width + 0.5:
                break
            ratio = measured / max(1.0, context.comfort_width)
            length = end - start + 1
            cost = (ratio - 0.82) ** 2 * 8 + (1.0 - confidence_by_end[end]) * 3
            if length <= 2 and end != count - 1:
                cost += 6
            next_position = end + 1
            if best[start] + cost < best[next_position]:
                best[next_position] = best[start] + cost
                previous[next_position] = start
    if previous[count] < 0:
        ordered = [-1, *candidates]
        gaps: list[str] = []
        for left, right in zip(ordered, ordered[1:]):
            start = left + 1
            text = "".join(corrected_pieces[start : right + 1])
            measured = measure_text(text, context)
            if measured > context.hard_width + 0.5:
                gaps.append(f"{start}-{right}:{measured:.1f}px>{context.hard_width:.1f}px")
        detail = "，".join(gaps[:8]) or "无可达路径"
        raise ValueError("DeepSeek semantic_breaks 不足，缺少安全语义边界：" + detail)
    ends: list[int] = []
    cursor = count
    while cursor > 0:
        start = previous[cursor]
        if start < 0:
            raise ValueError("semantic_breaks 回溯失败")
        ends.append(cursor - 1)
        cursor = start
    ends.reverse()
    return ends


def decide_line_layout(
    tokens: list[dict[str, Any]],
    constraints: dict[str, Any],
    *,
    base_url: str,
    model: str,
    api_key: str,
    timeout: float = 60.0,
    previous: dict[str, Any] | None = None,
    validation_errors: list[str] | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    if not base_url or not model or not api_key or not tokens:
        return {"status": "skipped", "reason": "not_configured", "sentences": []}
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    user_payload: dict[str, Any] = {"tokens": tokens, "constraints": constraints}
    if previous is not None:
        user_payload["previous_output"] = previous
        user_payload["validation_errors"] = validation_errors or []
        user_payload["instruction"] = "上一次结果未通过系统校验，请逐项修正后返回完整 JSON。"
    cache_key = _cache_key("layout-semantic-v2", model, user_payload)
    cached = _read_cache(cache_dir, cache_key)
    if cached is not None:
        result = {**cached, "cached": True, "usage": _empty_usage(), "latency_ms": 0, "attempt_count": 0, "retry_errors": []}
        result["decision_trace"] = _decision_trace("subtitle_layout", tokens, result, endpoint, model, constraints)
        return result
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 512,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": COMPACT_LAYOUT_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
    }
    last_error = ""
    retry_errors: list[str] = []
    for _ in range(1):
        started = time.perf_counter()
        try:
            request = urllib.request.Request(
                endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            parsed = _parse_json_content(body["choices"][0]["message"]["content"])
            usage = _normalize_usage(body.get("usage"))
            trace_base = {
                "raw_response": body["choices"][0]["message"]["content"],
                "latency_ms": round((time.perf_counter() - started) * 1000),
                "attempt_count": 1,
                "retry_errors": retry_errors,
            }
            option_ids = parsed.get("option_ids")
            if isinstance(option_ids, list):
                result = {"status": "ok", "option_ids": [str(option_id) for option_id in option_ids if str(option_id)], "usage": usage, **trace_base}
                result["decision_trace"] = _decision_trace("subtitle_layout", tokens, result, endpoint, model, constraints)
                _write_cache(cache_dir, cache_key, result)
                return result
            line_ends = parsed.get("line_ends")
            if isinstance(line_ends, list):
                result = {
                    "status": "ok",
                    "line_ends": [int(value) for value in line_ends],
                    "usage": usage,
                    **trace_base,
                }
                result["decision_trace"] = _decision_trace("subtitle_layout", tokens, result, endpoint, model, constraints)
                _write_cache(cache_dir, cache_key, result)
                return result
            sentences = _clean_final_sentences(parsed.get("sentences"))
            result = {"status": "ok", "sentences": sentences, "usage": usage, **trace_base}
            result["decision_trace"] = _decision_trace("subtitle_layout", tokens, result, endpoint, model, constraints)
            _write_cache(cache_dir, cache_key, result)
            return result
        except (
            KeyError, IndexError, TypeError, ValueError, RuntimeError, json.JSONDecodeError,
            urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError,
        ) as exc:
            last_error = exc.__class__.__name__
            retry_errors.append(last_error)
    failed = {"status": "failed", "reason": last_error or "invalid_response", "sentences": []}
    failed["attempt_count"] = 1
    failed["retry_errors"] = retry_errors
    failed["decision_trace"] = _decision_trace("subtitle_layout", tokens, failed, endpoint, model, constraints)
    return failed


def review_line_layout(
    tokens: list[dict[str, Any]],
    sentences: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    api_key: str,
    timeout: float = 60.0,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Independently reject physically valid but linguistically broken line layouts."""
    if not base_url or not model or not api_key or not tokens or not sentences:
        return {"status": "skipped", "approved": False, "issues": ["语义复核未配置"]}
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    review_input = {
        "source_text": "".join(str(token.get("text") or "") for token in tokens),
        "lines": [
            {"line": index, "text": str(item.get("text") or "")}
            for index, item in enumerate(sentences, start=1)
        ],
    }
    cache_key = _cache_key("layout-review-v1", model, review_input)
    cached = _read_cache(cache_dir, cache_key)
    if cached is not None:
        return {**cached, "cached": True, "usage": _empty_usage(), "latency_ms": 0}
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 384,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": LAYOUT_REVIEW_PROMPT},
            {"role": "user", "content": json.dumps(review_input, ensure_ascii=False)},
        ],
    }
    started = time.perf_counter()
    try:
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        parsed = _parse_json_content(body["choices"][0]["message"]["content"])
        approved = parsed.get("approved") is True
        issues = [str(value) for value in parsed.get("issues", []) if str(value)] if isinstance(parsed.get("issues"), list) else []
        result = {
            "status": "ok",
            "approved": approved,
            "issues": issues if issues or approved else ["复核未给出拒绝原因"],
            "usage": _normalize_usage(body.get("usage")),
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "raw_response": body["choices"][0]["message"]["content"],
        }
        _write_cache(cache_dir, cache_key, result)
        return result
    except (
        KeyError, IndexError, TypeError, ValueError, RuntimeError, json.JSONDecodeError,
        urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError,
    ) as exc:
        return {"status": "failed", "approved": False, "issues": [exc.__class__.__name__], "usage": _empty_usage()}


def _analysis_chunks(
    tokens: list[dict[str, Any]], limit: int = 80, overlap: int = 24
) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    start = 0
    while start < len(tokens):
        hard_end = min(len(tokens), start + limit)
        end = hard_end
        if hard_end < len(tokens):
            search_start = min(hard_end - 1, start + max(1, limit // 2))
            candidates = [index for index in range(search_start, hard_end) if float(tokens[index].get("pause_after", 0)) >= 0.25]
            if candidates:
                end = candidates[-1] + 1
        chunks.append(tokens[start:end])
        if end >= len(tokens):
            break
        start = max(start + 1, end - max(0, min(overlap, limit // 2)))
    return chunks


def _run_analysis_stage(
    stage: str,
    tokens: list[dict[str, Any]],
    *,
    endpoint: str,
    model: str,
    api_key: str,
    timeout: float,
    cache_dir: str | Path | None,
    candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    indexed_tokens = [{**token, "i": index} for index, token in enumerate(tokens)]
    stage_input: dict[str, Any] = {"tokens": indexed_tokens}
    if candidates is not None:
        stage_input["candidates"] = candidates
    cache_kind = "analysis-semantic-index-ranges-v1" if stage == "semantic_spans" else f"analysis-{stage}"
    cache_key = _cache_key(cache_kind, model, stage_input)
    cached = _read_cache(cache_dir, cache_key)
    if cached is not None:
        return {
            **cached,
            "cached": True,
            "usage": _empty_usage(),
            "latency_ms": 0,
            "attempt_count": 0,
            "retry_errors": [],
        }
    result = _request_analysis_stage(
        stage,
        stage_input,
        endpoint=endpoint,
        model=model,
        api_key=api_key,
        timeout=timeout,
    )
    if result.get("status") == "ok":
        _write_cache(cache_dir, cache_key, result)
    return result


def _request_analysis_stage(
    stage: str,
    stage_input: dict[str, Any],
    *,
    endpoint: str,
    model: str,
    api_key: str,
    timeout: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 6144 if stage == "semantic_spans" else 1536,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": STAGE_PROMPTS[stage]},
            {"role": "user", "content": json.dumps(stage_input, ensure_ascii=False)},
        ],
    }
    retry_errors: list[str] = []
    last_error = ""
    started = time.perf_counter()
    base_messages = list(payload["messages"])
    for attempt in range(1, 3):
        started = time.perf_counter()
        raw_response = None
        try:
            request = urllib.request.Request(
                endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            raw_response = body["choices"][0]["message"]["content"]
            parsed = _parse_json_content(raw_response)
            result = _sanitize_stage_result(stage, parsed, stage_input)
            result.update(
                {
                    "status": "ok",
                    "usage": _normalize_usage(body.get("usage")),
                    "raw_response": raw_response,
                    "latency_ms": round((time.perf_counter() - started) * 1000),
                    "attempt_count": attempt,
                    "retry_errors": retry_errors,
                }
            )
            return result
        except (
            KeyError, IndexError, TypeError, ValueError, RuntimeError, json.JSONDecodeError,
            urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError,
        ) as exc:
            last_error = f"{exc.__class__.__name__}: {str(exc)[:160]}"
            retry_errors.append(last_error)
            if isinstance(exc, ValueError) and raw_response:
                payload["messages"] = [
                    *base_messages,
                    {"role": "assistant", "content": str(raw_response)},
                    {
                        "role": "user",
                        "content": "上次 JSON 未通过严格校验：" + str(exc)[:800]
                        + "。请只修正这些错误并重新返回完整 JSON；span 必须按 i 连续，不能跳 token。",
                    },
                ]
    return {
        "status": "failed",
        "reason": last_error or "invalid_response",
        "usage": _empty_usage(),
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "attempt_count": 2,
        "retry_errors": retry_errors,
    }


def _sanitize_stage_result(
    stage: str, parsed: dict[str, Any], stage_input: dict[str, Any]
) -> dict[str, Any]:
    tokens = stage_input["tokens"]
    if stage == "deletion_verification":
        candidates = stage_input.get("candidates") or []
        raw_reviews = parsed.get("verified_deletions")
        if not isinstance(raw_reviews, list) or len(raw_reviews) != len(candidates):
            raise ValueError("independent review must cover every candidate exactly once")
        reviews: list[dict[str, Any]] = []
        seen: set[int] = set()
        for item in raw_reviews:
            if not isinstance(item, dict):
                raise ValueError("invalid review item")
            index = int(item.get("candidate_index", -1))
            if index < 0 or index >= len(candidates) or index in seen:
                raise ValueError("invalid or duplicate candidate_index")
            seen.add(index)
            confidence = float(item.get("confidence", 0))
            if not 0 <= confidence <= 1:
                raise ValueError("review confidence out of range")
            reviews.append(
                {
                    "candidate_index": index,
                    "approved": item.get("approved") is True,
                    "confidence": confidence,
                    "reason": str(item.get("reason") or ""),
                }
            )
        return {"verified_deletions": sorted(reviews, key=lambda item: item["candidate_index"])}
    if stage == "semantic_spans" and "sentence_ends" in parsed:
        parsed = _materialize_semantic_ranges(parsed, tokens)
    sanitized = _sanitize_analysis(parsed)
    keys = {
        "correction": ("corrections",),
        "deletion_candidates": ("delete_ranges", "repeat_candidates"),
        "semantic_spans": (
            "break_hints", "allowed_breaks", "forbidden_breaks", "protected_spans", "final_sentences"
        ),
    }[stage]
    result = {key: sanitized.get(key, []) for key in keys}
    if stage == "semantic_spans":
        token_text = {str(token.get("id") or ""): str(token.get("text") or "") for token in tokens}
        for key in ("forbidden_breaks", "protected_spans", "final_sentences"):
            for item in result.get(key, []):
                canonical = "".join(token_text.get(str(token_id), "") for token_id in item.get("token_ids", []))
                if canonical and canonical != str(item.get("text") or ""):
                    item["model_text"] = str(item.get("text") or "")
                    item["text"] = canonical
                    item["text_normalized_from_token_ids"] = True
    validation = _analysis_validation(tokens, result, require_coverage=stage == "semantic_spans")
    if not validation["valid"]:
        raise ValueError("; ".join(validation["errors"][:6]))
    if stage == "semantic_spans" and not result.get("final_sentences"):
        raise ValueError("semantic stage returned no final_sentences")
    result["validation"] = validation
    return result


def _materialize_semantic_ranges(parsed: dict[str, Any], tokens: list[dict[str, Any]]) -> dict[str, Any]:
    if not tokens:
        raise ValueError("semantic stage has no tokens")
    last_index = len(tokens) - 1
    raw_ends = parsed.get("sentence_ends")
    if not isinstance(raw_ends, list) or not raw_ends:
        raise ValueError("sentence_ends 必须是非空整数数组")
    try:
        ends = [int(value) for value in raw_ends]
    except (TypeError, ValueError) as exc:
        raise ValueError("sentence_ends 只能包含整数") from exc
    if ends != sorted(set(ends)) or ends[-1] != last_index or any(value < 0 or value > last_index for value in ends):
        raise ValueError(f"sentence_ends 必须严格递增且最后一个值为 {last_index}")

    def materialize_ranges(key: str) -> list[dict[str, Any]]:
        values = parsed.get(key) or []
        if not isinstance(values, list):
            raise ValueError(f"{key} 必须是数组")
        result: list[dict[str, Any]] = []
        for index, item in enumerate(values, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"{key}[{index}] 必须是对象")
            try:
                start_i = int(item.get("start_i"))
                end_i = int(item.get("end_i"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key}[{index}] start_i/end_i 必须是整数") from exc
            if start_i < 0 or end_i < start_i or end_i > last_index:
                raise ValueError(f"{key}[{index}] 索引越界或顺序错误")
            if end_i - start_i + 1 > 8:
                raise ValueError(f"{key}[{index}] 超过 8 个 token")
            span = tokens[start_i : end_i + 1]
            result.append(
                {
                    "token_ids": [str(token.get("id") or "") for token in span],
                    "text": "".join(str(token.get("text") or "") for token in span),
                    "confidence": float(item.get("confidence", 0)),
                    "reason": str(item.get("reason") or ""),
                    "source_indices": [start_i, end_i],
                }
            )
        return result

    final_sentences: list[dict[str, Any]] = []
    start = 0
    for end in ends:
        span = tokens[start : end + 1]
        final_sentences.append(
            {
                "token_ids": [str(token.get("id") or "") for token in span],
                "text": "".join(str(token.get("text") or "") for token in span),
                "source_indices": [start, end],
            }
        )
        start = end + 1
    return {
        "forbidden_breaks": materialize_ranges("forbidden_ranges"),
        "protected_spans": materialize_ranges("protected_ranges"),
        "final_sentences": final_sentences,
    }


def _combine_stage_results(stage_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    candidates = [dict(item) for item in stage_results["deletion_candidates"].get("delete_ranges", [])]
    reviews = {
        int(item["candidate_index"]): item
        for item in stage_results["deletion_verification"].get("verified_deletions", [])
    }
    verified: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        review = reviews.get(index, {})
        candidate["independent_review"] = review
        if (
            float(candidate.get("confidence", 0)) >= 0.75
            and review.get("approved") is True
            and float(review.get("confidence", 0)) >= 0.90
        ):
            verified.append(candidate)
    semantic = stage_results["semantic_spans"]
    return {
        "status": "ok",
        "corrections": stage_results["correction"].get("corrections", []),
        "deletion_candidates": candidates,
        "delete_ranges": verified,
        "repeat_candidates": stage_results["deletion_candidates"].get("repeat_candidates", []),
        "break_hints": semantic.get("break_hints", []),
        "allowed_breaks": semantic.get("allowed_breaks", []),
        "forbidden_breaks": semantic.get("forbidden_breaks", []),
        "protected_spans": semantic.get("protected_spans", []),
        "final_sentences": semantic.get("final_sentences", []),
        "usage": _sum_usage(stage_results.values()),
    }


def _request_analysis(
    tokens: list[dict[str, Any]], *, endpoint: str, model: str, api_key: str, timeout: float
) -> dict[str, Any]:
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({"tokens": tokens}, ensure_ascii=False)},
        ],
    }
    last_error = ""
    retry_errors: list[str] = []
    for attempt in range(1, 3):
        started = time.perf_counter()
        try:
            request = urllib.request.Request(
                endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            result = _sanitize_analysis(_parse_json_content(body["choices"][0]["message"]["content"]))
            validation = _analysis_validation(tokens, result, require_coverage=bool(result.get("final_sentences")))
            if not validation["valid"]:
                raise ValueError("; ".join(validation["errors"][:6]))
            result["validation"] = validation
            result["usage"] = _normalize_usage(body.get("usage"))
            result["raw_response"] = body["choices"][0]["message"]["content"]
            result["latency_ms"] = round((time.perf_counter() - started) * 1000)
            result["attempt_count"] = attempt
            result["retry_errors"] = retry_errors
            return result
        except (
            KeyError, IndexError, TypeError, ValueError, RuntimeError, json.JSONDecodeError,
            urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError,
        ) as exc:
            last_error = exc.__class__.__name__
            retry_errors.append(last_error)
    failed = _empty_analysis(last_error or "invalid_response")
    failed["latency_ms"] = round((time.perf_counter() - started) * 1000)
    failed["attempt_count"] = 2
    failed["retry_errors"] = retry_errors
    return failed


def _decision_trace(
    task_type: str,
    tokens: list[dict[str, Any]],
    result: dict[str, Any],
    endpoint: str,
    model: str,
    constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    token_ids = [str(token.get("id") or "") for token in tokens if token.get("id")]
    input_text = "".join(str(token.get("text") or "") for token in tokens)
    decision = {
        key: result.get(key)
        for key in (*_analysis_list_keys(), "option_ids", "sentences")
        if key in result
    }
    return {
        "task_type": task_type,
        "provider": urlsplit(endpoint).netloc,
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "input": {
            "first_token_id": token_ids[0] if token_ids else None,
            "last_token_id": token_ids[-1] if token_ids else None,
            "token_count": len(token_ids),
            "text_sha256": hashlib.sha256(input_text.encode("utf-8")).hexdigest(),
        },
        "constraints": constraints or None,
        "raw_response": result.get("raw_response"),
        "decision": decision,
        "status": result.get("status"),
        "error_type": result.get("reason"),
        "attempt_count": int(result.get("attempt_count") or 0),
        "retry_errors": result.get("retry_errors") or [],
        "latency_ms": int(result.get("latency_ms") or 0),
        "usage": result.get("usage") or _empty_usage(),
        "cache_hit": bool(result.get("cached")),
    }


def _cache_key(kind: str, model: str, payload: dict[str, Any]) -> str:
    serialized = json.dumps(
        {"version": PROMPT_VERSION, "kind": kind, "model": model, "payload": payload},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _read_cache(cache_dir: str | Path | None, key: str) -> dict[str, Any] | None:
    if not cache_dir:
        return None
    path = Path(cache_dir) / f"{key}.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) and value.get("status") == "ok" else None


def _write_cache(cache_dir: str | Path | None, key: str, value: dict[str, Any]) -> None:
    if not cache_dir:
        return
    path = Path(cache_dir) / f"{key}.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        return


def _empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _normalize_usage(value: Any) -> dict[str, int]:
    data = value if isinstance(value, dict) else {}
    return {
        "prompt_tokens": max(0, int(data.get("prompt_tokens") or 0)),
        "completion_tokens": max(0, int(data.get("completion_tokens") or 0)),
        "total_tokens": max(0, int(data.get("total_tokens") or 0)),
    }


def _sum_usage(results: list[dict[str, Any]]) -> dict[str, int]:
    return {
        key: sum(int(result.get("usage", {}).get(key, 0)) for result in results)
        for key in _empty_usage()
    }


def _analysis_list_keys() -> tuple[str, ...]:
    return (
        "corrections", "break_hints", "allowed_breaks", "forbidden_breaks", "protected_spans",
        "repeat_candidates", "deletion_candidates", "delete_ranges", "final_sentences",
    )


def _dedupe_analysis_items(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, dict):
            continue
        signature = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if signature in seen:
            continue
        seen.add(signature)
        result.append(item)
    return result


def _merge_final_sentences(
    tokens: list[dict[str, Any]], sentences: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    token_ids = [str(token.get("id") or "") for token in tokens]
    positions = {token_id: index for index, token_id in enumerate(token_ids)}
    token_by_id = {str(token.get("id") or ""): token for token in tokens}
    candidates = []
    for sentence in sentences:
        ids = [str(value) for value in sentence.get("token_ids", []) if str(value) in positions]
        if ids:
            candidates.append((positions[ids[0]], ids))
    candidates.sort(key=lambda item: item[0])
    result: list[dict[str, Any]] = []
    cursor = 0
    for _, ids in candidates:
        remaining = [token_id for token_id in ids if positions[token_id] >= cursor]
        if not remaining or positions[remaining[0]] != cursor:
            continue
        expected = token_ids[cursor : cursor + len(remaining)]
        if remaining != expected:
            continue
        result.append(
            {
                "token_ids": remaining,
                "text": "".join(str(token_by_id[token_id].get("text") or "") for token_id in remaining),
            }
        )
        cursor += len(remaining)
        if cursor >= len(token_ids):
            break
    if cursor < len(token_ids):
        remaining = token_ids[cursor:]
        result.append(
            {
                "token_ids": remaining,
                "text": "".join(str(token_by_id[token_id].get("text") or "") for token_id in remaining),
                "source": "coverage_fallback",
            }
        )
    return result


def _analysis_validation(
    tokens: list[dict[str, Any]], analysis: dict[str, Any], *, require_coverage: bool
) -> dict[str, Any]:
    token_ids = [str(token.get("id") or "") for token in tokens]
    token_by_id = {str(token.get("id") or ""): token for token in tokens}
    positions = {token_id: index for index, token_id in enumerate(token_ids)}
    errors: list[str] = []

    def validate_span(item: dict[str, Any], label: str, compare_text: bool = False) -> list[str]:
        ids = [str(value) for value in item.get("token_ids", []) if str(value)]
        if not ids or any(token_id not in positions for token_id in ids):
            errors.append(f"{label} 包含不存在的 token")
            return []
        indexes = [positions[token_id] for token_id in ids]
        if indexes != list(range(indexes[0], indexes[0] + len(indexes))):
            expected = token_ids[min(indexes) : max(indexes) + 1]
            missing = [token_id for token_id in expected if token_id not in ids]
            errors.append(
                f"{label} token 不连续，缺少中间 token: {','.join(missing[:8])}；"
                f"应使用连续序列 {','.join(expected[:12])} 或拆成多个连续 span"
            )
        if compare_text:
            joined = "".join(str(token_by_id[token_id].get("text") or "") for token_id in ids)
            normalize = lambda value: re.sub(r"[\s，。！？!?；;：:,]", "", str(value or "")).casefold()
            if normalize(joined) != normalize(item.get("text")):
                errors.append(f"{label} text 与 token_ids 不一致")
        return ids

    for key in ("corrections", "deletion_candidates", "delete_ranges", "repeat_candidates"):
        for index, item in enumerate(analysis.get(key, []), start=1):
            validate_span(item, f"{key}[{index}]")
    for key in ("forbidden_breaks", "protected_spans", "final_sentences"):
        for index, item in enumerate(analysis.get(key, []), start=1):
            ids = validate_span(item, f"{key}[{index}]", compare_text=True)
            if key != "final_sentences" and len(ids) > 8:
                errors.append(f"{key}[{index}] 超过 8 个 token，不能把完整句子标为不可拆词组")
    final_ids = [
        token_id
        for sentence in analysis.get("final_sentences", [])
        for token_id in sentence.get("token_ids", [])
    ]
    if require_coverage and final_ids != token_ids:
        errors.append("final_sentences 必须完整且按顺序覆盖输入 token")
    for index, sentence in enumerate(analysis.get("final_sentences", [])[:-1], start=1):
        ids = [str(value) for value in sentence.get("token_ids", []) if str(value) in positions]
        if not ids:
            continue
        next_position = positions[ids[-1]] + 1
        if next_position < len(tokens):
            next_text = str(tokens[next_position].get("text") or "").strip()
            if next_text[:1] in {"的", "了", "系", "品", "角"}:
                errors.append(f"final_sentences[{index}] 断点会让下一句以承接字“{next_text[:1]}”开头")
    return {"valid": not errors, "errors": errors, "checked_tokens": len(token_ids)}


def _inject_lexical_protection(tokens: list[dict[str, Any]], analysis: dict[str, Any]) -> None:
    pieces = [str(token.get("text") or "") for token in tokens]
    text = "".join(pieces)
    char_to_token = [index for index, piece in enumerate(pieces) for _ in piece]
    existing = {
        tuple(str(token_id) for token_id in item.get("token_ids", []))
        for item in analysis.get("forbidden_breaks", [])
    }
    for term in DEFAULT_PROTECTED_TERMS:
        start = 0
        while True:
            found = text.casefold().find(term.casefold(), start)
            if found < 0:
                break
            char_end = found + len(term) - 1
            if char_end >= len(char_to_token):
                break
            first_token = char_to_token[found]
            last_token = char_to_token[char_end]
            span_ids = [str(token.get("id") or "") for token in tokens[first_token : last_token + 1]]
            if span_ids and tuple(span_ids) not in existing:
                protected = {
                    "token_ids": span_ids,
                    "text": term,
                    "confidence": 1.0,
                    "reason": "本地业务词组保护",
                    "source": "lexicon",
                }
                analysis.setdefault("forbidden_breaks", []).append(protected)
                existing.add(tuple(span_ids))
            start = found + len(term)


def apply_high_confidence_corrections(
    tokens: list[dict[str, Any]], analysis: dict[str, Any], threshold: float = 0.92
) -> list[dict[str, Any]]:
    token_by_id = {str(token.get("id")): token for token in tokens}
    direct_ai_execution = (
        str(analysis.get("pipeline_version") or "") == MARKDOWN_PROTOCOL_VERSION
    )
    for correction in analysis.get("corrections", []):
        confidence = correction.get("confidence")
        if not direct_ai_execution and float(confidence or 0) < threshold:
            continue
        ids = [str(item) for item in correction.get("token_ids", []) if str(item) in token_by_id]
        replacement = str(correction.get("replacement") or "")
        if not ids or not replacement:
            continue
        first = token_by_id[ids[0]]
        first["original_text"] = str(first.get("original_text") or first.get("text") or "")
        first["text"] = replacement
        first["edited"] = True
        first["correction_reason"] = str(correction.get("reason") or "")
        first["correction_confidence"] = (
            None if direct_ai_execution else float(confidence or 0)
        )
        first["correction_source"] = (
            "ai_decision_plus_deterministic_compiler"
            if direct_ai_execution
            else "confidence_threshold"
        )
        for token_id in ids[1:]:
            token_by_id[token_id]["text"] = ""
            token_by_id[token_id]["edited"] = True
    return tokens


def _parse_json_content(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    text = str(content or "").strip()
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("missing JSON object")
    parsed = loads_json(match.group(0), source="LLM analysis response")
    if not isinstance(parsed, dict):
        raise ValueError("LLM analysis response must be a JSON object")
    return parsed


def _sanitize_analysis(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "ok",
        "corrections": _clean_operations(data.get("corrections"), require_replacement=True),
        "break_hints": _clean_break_hints(data.get("break_hints")),
        "allowed_breaks": _clean_break_hints(data.get("allowed_breaks")),
        "forbidden_breaks": _clean_forbidden_breaks(data.get("forbidden_breaks")),
        "protected_spans": _clean_protected_spans(data.get("protected_spans")),
        "repeat_candidates": _clean_operations(data.get("repeat_candidates"), require_replacement=False),
        "delete_ranges": _clean_delete_ranges(data.get("delete_ranges")),
        "final_sentences": _clean_final_sentences(data.get("final_sentences")),
    }


def _clean_delete_ranges(value: Any) -> list[dict[str, Any]]:
    allowed = {"stutter", "false_start", "exact_repeat", "semantic_repeat", "filler", "redundant"}
    result = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("token_ids"), list):
            continue
        token_ids = [str(token_id) for token_id in item["token_ids"] if str(token_id)]
        if not token_ids:
            continue
        kind = str(item.get("type") or "redundant")
        result.append(
            {
                "token_ids": token_ids,
                "type": kind if kind in allowed else "redundant",
                "confidence": max(0.0, min(1.0, float(item.get("confidence", 0)))),
                "reason": str(item.get("reason") or "")[:300],
            }
        )
    return result


def _clean_final_sentences(value: Any) -> list[dict[str, Any]]:
    result = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("token_ids"), list):
            continue
        token_ids = [str(token_id) for token_id in item["token_ids"] if str(token_id)]
        text = str(item.get("text") or "")[:1000]
        if token_ids and text:
            result.append({"token_ids": token_ids, "text": text})
    return result


def _clean_protected_spans(value: Any) -> list[dict[str, Any]]:
    result = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("token_ids"), list):
            continue
        token_ids = [str(token_id) for token_id in item["token_ids"] if str(token_id)]
        text = str(item.get("text") or "")[:300]
        if len(token_ids) < 2 or not text:
            continue
        result.append(
            {
                "token_ids": token_ids,
                "text": text,
                "confidence": max(0.0, min(1.0, float(item.get("confidence", 0)))),
                "reason": str(item.get("reason") or "")[:300],
            }
        )
    return result


def _clean_operations(value: Any, require_replacement: bool) -> list[dict[str, Any]]:
    result = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("token_ids"), list):
            continue
        cleaned = {
            "token_ids": [str(token_id) for token_id in item["token_ids"]],
            "confidence": max(0.0, min(1.0, float(item.get("confidence", 0)))),
            "reason": str(item.get("reason") or "")[:300],
        }
        if require_replacement:
            cleaned["replacement"] = str(item.get("replacement") or "")[:300]
            if not cleaned["replacement"]:
                continue
        result.append(cleaned)
    return result


def _clean_break_hints(value: Any) -> list[dict[str, Any]]:
    result = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict) or not item.get("after_token_id"):
            continue
        result.append(
            {
                "after_token_id": str(item["after_token_id"]),
                "confidence": max(0.0, min(1.0, float(item.get("confidence", 0)))),
                "reason": str(item.get("reason") or "")[:300],
            }
        )
    return result


def _clean_forbidden_breaks(value: Any) -> list[dict[str, Any]]:
    result = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict):
            continue
        confidence = max(0.0, min(1.0, float(item.get("confidence", 0))))
        reason = str(item.get("reason") or "")[:300]
        token_ids = [str(token_id) for token_id in item.get("token_ids", []) if str(token_id)]
        text = str(item.get("text") or "")[:300]
        if len(token_ids) >= 2 and text:
            result.append({"token_ids": token_ids, "text": text, "confidence": confidence, "reason": reason})
        elif item.get("after_token_id"):
            result.append(
                {
                    "after_token_id": str(item["after_token_id"]),
                    "confidence": confidence,
                    "reason": reason,
                }
            )
    return result


def _empty_analysis(reason: str) -> dict[str, Any]:
    return {"status": "skipped", "reason": reason, "corrections": [], "break_hints": [], "allowed_breaks": [], "forbidden_breaks": [], "protected_spans": [], "repeat_candidates": [], "delete_ranges": [], "final_sentences": []}
