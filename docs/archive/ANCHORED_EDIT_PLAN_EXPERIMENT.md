# Anchored edit-plan experiment

> 历史方案，不代表当前生产链路。仅用于追溯实验结论。

Branch: `codex/immutable-asr-edit-compiler`

## Objective

Test a production architecture where ASR tokens and timestamps are immutable, DeepSeek returns only semantic edit instructions, and local code acts as a deterministic compiler and quality gate. The compiler never rewrites source text or invents caption boundaries.

## Protocol

- Corrections: `start_token_id`, `end_token_id`, exact `source_text`, replacement, confidence and reason.
- Deletions: `start_token_id`, `end_token_id`, exact `source_text`, type, confidence and reason.
- Captions: final `caption_ends` token IDs.
- Local validation: unique/existing/continuous IDs, exact source text, operation ordering and overlap, retained-token coverage, correction containment, protected boundaries and real-font pixel width.
- Local behavior on over-width captions: reject with a concrete error; do not add or move a semantic boundary.

## Real sample

Job `20260719-002933-976dcf / 001`, 385 ASR tokens, 1920×1080, Microsoft YaHei 43px, hard subtitle width 740.5px, DeepSeek V4 Pro.

### Iteration 1

- Full dual-context output and high reasoning effort.
- Two calls both exhausted the 12,288 completion-token limit before returning a final plan.
- Result: structurally safer but unusable for the target latency.

### Iteration 2

- Compact token tape, caption-end IDs only, medium reasoning effort.
- Latency: 152.8s + 154.4s.
- Model returned complete plans, but hand-written context strings disagreed with raw or post-deletion adjacency.
- Result: contexts added protocol ambiguity without adding reliable identity beyond unique token IDs plus exact source text.

### Iteration 3

- Minimal protocol: unique token span IDs plus exact source text for edits; final token IDs for captions.
- Online latency: 144.7s + 91.9s. The first response was structurally valid except for harmless array ordering; the second exposed an overly broad ASCII-boundary validator.
- After generic normalization (sort operations by token position and allow identical adjacent ASCII role hand-off), the first response compiled offline in one pass:
  - 34 captions;
  - 4 deletion ranges;
  - 100% retained-token coverage;
  - maximum caption width 692.5px under a 740.5px hard limit;
  - zero locally invented caption boundaries.

## Remaining blocking quality findings

The structurally valid first response was not publish-ready:

- merged `你的工厂你的服务告诉AI` instead of the intended semantic split;
- isolated `询盘` as a standalone caption;
- kept both `每天几十个精准进线` and `每天几十个精准客资进来`;
- did not remove every false-start/rephrased phrase identified by the existing reviewed result.

The second response also proposed deleting the more complete `每天几十个精准客资进来` while retaining the shorter earlier version. This proves that deterministic compilation prevents data corruption but cannot by itself guarantee semantic edit quality.

## Decision

Do not replace the stable production pipeline yet. The experiment validates the immutable-source/compiler boundary, but automatic publishing still needs:

1. an independent, compact deletion review that rejects removal of the more complete restatement;
2. a caption semantic review that catches subject/predicate merges and isolated correction tails without moving boundaries locally;
3. a faster default inference path, with V4 Pro reasoning reserved for focused repair;
4. shadow evaluation across the fixed 10-video release set before production takeover.

The experiment remains isolated on its branch and writes real-test output only to `anchored_edit_plan_experiment.json`; it does not mutate existing jobs, editor projects or rendered videos.
