from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


_INVALID_ACTION_FEEDBACK = (
    "My previous action is invalid. "
    "If I want to search, I should put the query between <search> and </search>. "
    "If I want to give the final answer, I should put the answer between "
    "<answer> and </answer>. Let me try again."
)

_CONTROL_TAG = re.compile(
    r"</?(?:think|step|reasoning|search|context|information|conclusion|answer|"
    r"attempt|environment_feedback)\b[^>]*>", re.I
)

_CONTEXT = re.compile(r"<(context|information)>(.*?)</\1>", re.S | re.I)

_FEEDBACK = re.compile(r"<environment_feedback>.*?</environment_feedback>", re.S | re.I)


def escape_observation_body(text: str) -> str:
    return _CONTROL_TAG.sub(lambda m: m.group().replace('<', '&lt;').replace('>', '&gt;'), text)


def parser_view(text: str) -> str:
    text = text.replace(_INVALID_ACTION_FEEDBACK, "[Invalid action feedback]")
    text = _FEEDBACK.sub("[Invalid action feedback]", text)
    return _CONTEXT.sub(
        lambda m: f"<{m.group(1)}>{escape_observation_body(m.group(2))}</{m.group(1)}>", text
    )


SEARCH_RE = re.compile(
    r"<search>(.*?)(?:</search>|(?=<context>|<information>|<answer>|<step>|</think>|$))",
    re.I | re.S,
)
STEP_RE = re.compile(r"<step>(.*?)</step>", re.I | re.S)
REASONING_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.I | re.S)
CONTEXT_RE = re.compile(r"<context>(.*?)</context>", re.I | re.S)
INFORMATION_RE = re.compile(r"<information>(.*?)</information>", re.I | re.S)
CONCLUSION_RE = re.compile(r"<conclusion>(.*?)</conclusion>", re.I | re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.I | re.S)
_FORMAT_TAG = re.compile(
    r"</?(?:think|step|reasoning|search|context|information|conclusion|answer|attempt|environment_feedback)\b[^<>]*>",
    re.I,
)


_FORMAT_STRUCTURE = re.compile(
    r"<think>(?:<step><reasoning></reasoning>(?:(?-i:<search></search>)<context></context>)?"
    r"<conclusion></conclusion></step>)+</think>(?-i:<answer></answer>)", re.I,
)


@dataclass
class HiPRAGStep:
    step_index: int
    step_type: str
    reasoning: str
    conclusion: str
    history_before: str
    step_text: str
    step_text_counterfactual_no_search: str
    trajectory_before: str
    trajectory_after: str
    search_query: str = ""
    raw_information: str = ""
    evidence_source: str = "none"


def parse_rollout(text: str) -> dict[str, Any]:
    text = parser_view(text)
    lower = text.lower()
    errors: list[str] = []

    if "<information>" in lower:
        errors.append("assistant_generated_information")
    if "<attempt>" in lower or "</attempt>" in lower:
        errors.append("generated_attempt")

    answer_match = list(ANSWER_RE.finditer(text))
    final_answer = answer_match[-1].group(1).strip() if answer_match else ""
    steps = _parse_step_blocks(text, errors)
    if not steps and "<step>" not in lower:
        steps = _parse_search_windows(text, errors)

    if not answer_match:
        errors.append("missing_answer")
    else:
        last_think_end = lower.rfind("</think>")
        if last_think_end >= 0 and answer_match[-1].start() < last_think_end:
            errors.append("answer_inside_think")
        if last_think_end < 0:
            errors.append("missing_think_close")

    if "<think>" not in lower:
        errors.append("missing_think_open")
    if "<step>" not in lower:
        errors.append("missing_step")

    context_count = len(list(CONTEXT_RE.finditer(text)))
    search_step_count = sum(1 for step in steps if step.step_type == "search")
    if context_count > search_step_count:
        errors.append("unmatched_context")

    if not errors and final_answer:
        tags = "".join(match.group() for match in _FORMAT_TAG.finditer(text))
        if not _FORMAT_STRUCTURE.fullmatch(tags):
            errors.append("malformed_trajectory_structure")
        elif any(not s.reasoning or not s.conclusion or
                 (s.step_type == "search" and (not s.search_query or not s.raw_information)) for s in steps):
            errors.append("empty_required_field")

    return {
        "format_ok": not errors and bool(final_answer),
        "errors": errors,
        "steps": steps,
        "final_answer": final_answer,
        "search_step_count": search_step_count,
        "no_search_step_count": sum(1 for step in steps if step.step_type == "no_search"),
    }


def _parse_step_blocks(text: str, errors: list[str]) -> list[HiPRAGStep]:
    parsed_steps: list[HiPRAGStep] = []
    step_matches = list(STEP_RE.finditer(text))
    for step_number, step_match in enumerate(step_matches, start=1):
        body = step_match.group(1)
        body_offset = step_match.start(1)
        body_lower = body.lower()
        reasoning_match = REASONING_RE.search(body)
        conclusion_match = CONCLUSION_RE.search(body)
        search_matches = list(SEARCH_RE.finditer(body))

        if reasoning_match is None:
            errors.append(f"step_{step_number}_missing_reasoning")
        if conclusion_match is None:
            errors.append(f"step_{step_number}_missing_conclusion")

        reasoning = reasoning_match.group(1).strip() if reasoning_match else ""
        conclusion = conclusion_match.group(1).strip() if conclusion_match else ""
        history_before = text[: step_match.start()].strip()
        step_text = text[step_match.start() : step_match.end()].strip()
        trajectory_after = text[: step_match.end()].strip()

        if not search_matches:
            if "<context>" in body_lower:
                errors.append(f"step_{step_number}_context_without_search")
            parsed_steps.append(
                HiPRAGStep(
                    step_index=len(parsed_steps) + 1,
                    step_type="no_search",
                    reasoning=reasoning,
                    conclusion=conclusion,
                    history_before=history_before,
                    step_text=step_text,
                    step_text_counterfactual_no_search=step_text,
                    trajectory_before=history_before,
                    trajectory_after=trajectory_after,
                )
            )
            continue

        if len(search_matches) > 1:
            errors.append(f"step_{step_number}_multiple_search")
        sm = search_matches[0]

        if not (body.startswith("<search>", sm.start()) and body.endswith("</search>", sm.start(), sm.end())):
            errors.append(f"step_{step_number}_unexecutable_search_tag")
        cm = _first_before(CONTEXT_RE, body, sm.end(), len(body))
        if cm is None:
            cm = _first_before(INFORMATION_RE, body, sm.end(), len(body))
        if cm is None:
            errors.append(f"step_{step_number}_missing_context")
            raw_information = ""
            evidence_source = "missing"
        else:
            raw_information = cm.group(1).strip()
            evidence_source = "conclusion" if conclusion_match else "missing"

        if reasoning_match is not None and reasoning_match.start() > sm.start():
            errors.append(f"step_{step_number}_reasoning_after_search")
        if cm is not None and cm.start() < sm.end():
            errors.append(f"step_{step_number}_context_before_search")
        if conclusion_match is not None and cm is not None and conclusion_match.start() < cm.end():
            errors.append(f"step_{step_number}_conclusion_before_context")

        cf_no_search_step = _build_search_probe_step(
            reasoning=reasoning,
            query=sm.group(1).strip(),
            context="",
        )
        parsed_steps.append(
            HiPRAGStep(
                step_index=len(parsed_steps) + 1,
                step_type="search",
                reasoning=reasoning,
                conclusion=conclusion,
                history_before=history_before,
                step_text=step_text,
                step_text_counterfactual_no_search=cf_no_search_step,
                trajectory_before=text[: body_offset + sm.start()].strip(),
                trajectory_after=trajectory_after,
                search_query=sm.group(1).strip(),
                raw_information=raw_information,
                evidence_source=evidence_source,
            )
        )
    return parsed_steps


def _parse_search_windows(text: str, errors: list[str]) -> list[HiPRAGStep]:
    steps: list[HiPRAGStep] = []
    pos = 0
    while True:
        sm = SEARCH_RE.search(text, pos)
        if not sm:
            break
        next_search = SEARCH_RE.search(text, sm.end())
        next_answer = ANSWER_RE.search(text, sm.end())
        limit_candidates = [m.start() for m in (next_search, next_answer) if m]
        limit = min(limit_candidates) if limit_candidates else len(text)
        cm = _first_before(CONTEXT_RE, text, sm.end(), limit)
        if cm is None:
            cm = _first_before(INFORMATION_RE, text, sm.end(), limit)
        conclusion_match = _first_before(CONCLUSION_RE, text, cm.end() if cm else sm.end(), limit)
        if cm is None:
            errors.append("missing_context")
            pos = sm.end()
            continue
        if conclusion_match is None:
            errors.append("missing_conclusion")
            conclusion = ""
            step_end = cm.end()
            evidence_source = "missing"
        else:
            conclusion = conclusion_match.group(1).strip()
            step_end = conclusion_match.end()
            evidence_source = "conclusion"

        steps.append(
            HiPRAGStep(
                step_index=len(steps) + 1,
                step_type="search",
                reasoning="",
                conclusion=conclusion,
                history_before=text[: sm.start()].strip(),
                step_text=text[sm.start() : step_end].strip(),
                step_text_counterfactual_no_search="",
                trajectory_before=text[: sm.start()].strip(),
                trajectory_after=text[:step_end].strip(),
                search_query=sm.group(1).strip(),
                raw_information=cm.group(1).strip(),
                evidence_source=evidence_source,
            )
        )
        pos = step_end
    return steps


def _first_before(pattern: re.Pattern[str], text: str, start: int, limit: int) -> re.Match[str] | None:
    match = pattern.search(text, start)
    if match is None or match.start() >= limit:
        return None
    return match


def _build_step_text(*, reasoning: str, conclusion: str) -> str:
    return (
        "<step>\n"
        f"<reasoning>{reasoning}</reasoning>\n"
        f"<conclusion>{conclusion}</conclusion>\n"
        "</step>"
    )


def _build_search_probe_step(*, reasoning: str, query: str, context: str) -> str:
    return (
        "<step>\n"
        f"<reasoning>{reasoning}</reasoning>\n"
        f"<search>{query}</search>\n"
        f"<context>{context}</context>\n"
        "<conclusion>\n"
        "</conclusion>\n"
        "</step>"
    )


def _compose_trajectory(history: str, step_text: str) -> str:
    if history:
        return f"{history}\n{step_text}".strip()
    return step_text.strip()


def _format_history(history: str) -> str:
    history = history.strip()
    return history if history else "[No previous steps]"


def _build_search_blank_conclusion_step(step: HiPRAGStep, *, context: str) -> str:
    query = step.search_query.strip() or "[Missing search query]"
    return _build_search_probe_step(
        reasoning=step.reasoning,
        query=query,
        context=context,
    )


def _build_no_search_blank_conclusion_step(step: HiPRAGStep) -> str:
    return (
        "<step>\n"
        f"<reasoning>{step.reasoning}</reasoning>\n"
        "<conclusion>\n"
        "</conclusion>\n"
        "</step>"
    )


def build_search_factual_context(question: str, step: HiPRAGStep) -> str:
    return _build_matched_search_probe_context(
        question,
        step,
        context=step.raw_information.strip(),
    )


def build_search_counterfactual_no_search_context(question: str, step: HiPRAGStep) -> str:
    return _build_matched_search_probe_context(question, step, context="")


def _build_matched_search_probe_context(
    question: str,
    step: HiPRAGStep,
    *,
    context: str,
) -> str:
    return (
        f"Original question:\n{question}\n\n"
        "Local search intent for this step:\n"
        f"{step.search_query.strip() or '[Missing search query]'}\n\n"
        f"Trajectory before this step:\n{_format_history(step.history_before)}\n\n"
        "Current search step with a blank conclusion:\n"
        f"{_build_search_blank_conclusion_step(step, context=context)}\n\n"
        "Generate only the content that should go inside the blank <conclusion> tag "
        "for the current step. Use only the information present in the supplied "
        "trajectory and current step; do not invent evidence.\n"
        "Conclusion:"
    )


def build_no_search_reliability_context(question: str, step: HiPRAGStep) -> str:
    return (
        f"Original question:\n{question}\n\n"
        f"Trajectory before this no-search step:\n{_format_history(step.history_before)}\n\n"
        "Current no-search step with blank conclusion:\n"
        f"{_build_no_search_blank_conclusion_step(step)}\n\n"
        "Generate only the content that should go inside the blank <conclusion> tag "
        "for the current step. Use the previous trajectory and current reasoning; "
        "do not invent new retrieved evidence.\n"
        "Conclusion:"
    )


LocalSearchStep = HiPRAGStep
build_after_context = build_search_factual_context
build_pre_context = build_search_counterfactual_no_search_context
