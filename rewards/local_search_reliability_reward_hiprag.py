from __future__ import annotations

from dataclasses import dataclass
import math
import os
import re
import string
from statistics import mean, pstdev
from typing import Any, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from utils.generated_path_scorer import GeneratedPathScorer
from utils.parse_rollout_hiprag import (
    HiPRAGStep,
    build_no_search_reliability_context,
    build_search_counterfactual_no_search_context,
    build_search_factual_context,
    parse_rollout,
)


class CalibrationCurve(Protocol):
    def reliability(self, nll: float) -> float: ...


def normalize_answer(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()

def cem(prediction: str, gold_answers: list[str]) -> bool:
    pred = normalize_answer(prediction)
    if not pred:
        return False
    return any(g and g in pred for g in (normalize_answer(x) for x in gold_answers))


@dataclass
class RewardConfig:
    no_search_reliability_baseline: float
    lambda_format: float = 0.2
    lambda_process: float = 0.2
    local_probe_k: int = 1
    max_new_tokens: int = 96
    temperature: float = 0.7
    top_p: float = 0.95
    stop_sequences: tuple[str, ...] = (
        "\n</conclusion>",
        "</conclusion>",
        "\n</step>",
        "</step>",
        "\n<step>",
        "<step>",
        "\n<answer>",
        "<answer>",
        "\nQuestion:",
        "Question:",
        "\nAnswer:",
        "Answer:",
    )

    process_gate: bool = False

    def __post_init__(self):
        if type(self.process_gate) is not bool:
            raise ValueError('process_gate must be boolean')
        if not math.isfinite(self.no_search_reliability_baseline) or not 0 <= self.no_search_reliability_baseline <= 1:
            raise ValueError("ReliSearch requires a finite calibration-derived baseline in [0,1]")
        if self.lambda_format != 0.2 or self.lambda_process != 0.2:
            raise ValueError("ReliSearch reward protocol fixes lambda_format=lambda_process=0.2")
        if not isinstance(self.local_probe_k, int) or self.local_probe_k < 1:
            raise ValueError("local_probe_k must be a positive integer")


class LocalSearchReliabilityReward:
    def __init__(self, scorer: GeneratedPathScorer, curve: CalibrationCurve, config: RewardConfig):
        self.scorer = scorer
        self.curve = curve
        self.config = config

    def score_rollout(
        self,
        *,
        question: str,
        rollout_text: str,
        gold_answers: list[str],
        question_id: str,
        dataset_name: str,
        parsed_rollout: dict[str, Any] | None = None,
        executed_search_count: int | None = None,
    ) -> dict[str, Any]:
        return self.score_rollouts_batch(
            [
                {
                    "question": question,
                    "rollout_text": rollout_text,
                    "gold_answers": gold_answers,
                    "question_id": question_id,
                    "dataset_name": dataset_name,
                    "executed_search_count": executed_search_count,
                }
            ],
            parsed_rollouts=[parsed_rollout] if parsed_rollout is not None else None,
        )[0]

    def score_rollouts_batch(
        self, rollout_items: list[dict[str, Any]], *, parsed_rollouts: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        if parsed_rollouts is not None and len(parsed_rollouts) != len(rollout_items):
            raise ValueError("ReliSearch parsed rollout cardinality mismatch")
        prepared: list[dict[str, Any]] = []
        score_jobs: list[dict[str, Any]] = []

        for rollout_index, item in enumerate(rollout_items):
            question = str(item["question"])
            parsed = (parse_rollout(str(item["rollout_text"])) if parsed_rollouts is None
                      else parsed_rollouts[rollout_index])
            gold_answers = list(item.get("gold_answers") or [])
            final_answer = str(parsed.get("final_answer", ""))
            answer_correct = cem(final_answer, gold_answers)
            format_ok = bool(parsed.get("format_ok"))
            skip_probes = self.config.process_gate and not (answer_correct and format_ok)
            local_steps: list[dict[str, Any]] = []
            errors_by_step = {}
            for error in parsed.get("errors", []):
                parts = error.split("_", 2)
                if len(parts) == 3 and parts[0] == "step" and parts[1].isdigit():
                    errors_by_step.setdefault(int(parts[1]), []).append(error)

            for step in parsed.get("steps", []):
                if skip_probes:
                    local_steps.append({"step_index": step.step_index, "step_type": step.step_type,
                                        "valid": False, "skipped_by_gate": True})
                    continue
                step_index = len(local_steps)
                step_type = getattr(step, "step_type", "search")
                step_result = {
                    "step_index": step.step_index,
                    "step_type": step_type,

                    "conclusion": getattr(step, "conclusion", ""),
                    "search_query": getattr(step, "search_query", ""),

                    "evidence": getattr(step, "conclusion", ""),
                    "evidence_source": getattr(step, "evidence_source", "none"),
                }
                try:
                    local_errors = errors_by_step.get(step.step_index, [])
                    if step_type == "search" and item.get("executed_search_count") == 0:
                        local_errors.append("no_executed_search_in_trajectory")
                    if (local_errors or not step.reasoning.strip() or not step.conclusion.strip()
                            or (step_type == "search" and
                                (not step.search_query.strip() or not step.raw_information.strip()))):
                        step_result.update(
                            {
                                "valid": False,
                                "error": "invalid_local_step:" + ",".join(local_errors or ["empty_required_field"]),
                                "process_score": 0.0,
                                "search_gain": 0.0,
                                "raw_search_gain": 0.0,
                            }
                        )
                    elif step_type == "search" and getattr(step, "evidence_source", "missing") != "conclusion":
                        step_result.update(
                            {
                                "valid": False,
                                "error": f"invalid_search_step_source:{getattr(step, 'evidence_source', 'missing')}",
                                "process_score": 0.0,
                                "search_gain": 0.0,
                                "raw_search_gain": 0.0,
                            }
                        )
                    else:
                        score_jobs.append(
                            {
                                "rollout_index": rollout_index,
                                "step_index": step_index,
                                "question": question,
                                "step": step,
                            }
                        )
                except Exception as exc:
                    step_result.update({"valid": False, "error": str(exc), "process_score": 0.0})
                local_steps.append(step_result)

            prepared.append(
                {
                    "item": item,
                    "parsed": parsed,
                    "final_answer": final_answer,
                    "answer_correct": answer_correct,
                    "format_ok": format_ok,
                    "process_pruned_by_gate": skip_probes,
                    "local_steps": local_steps,
                }
            )

        if score_jobs:
            scored_jobs = self._score_jobs_batch(score_jobs)
            if len(scored_jobs) != len(score_jobs):
                raise RuntimeError("ReliSearch scorer returned an incomplete batch")
            for job, scored in zip(score_jobs, scored_jobs):
                prepared[int(job["rollout_index"])]["local_steps"][int(job["step_index"])].update(scored)

        return [self._finalize_rollout_result(state) for state in prepared]

    def _finalize_rollout_result(self, state: dict[str, Any]) -> dict[str, Any]:
        item = state["item"]
        parsed = state["parsed"]
        gold_answers = list(item.get("gold_answers") or [])
        local_steps = state["local_steps"]
        answer_correct = bool(state["answer_correct"])
        format_ok = bool(state["format_ok"])
        valid_steps = [s for s in local_steps if s.get("valid", False)]
        process_scores = [float(s["process_score"]) for s in valid_steps]
        if not all(math.isfinite(x) for x in process_scores):
            raise ValueError("ReliSearch cannot aggregate a non-finite step score")
        search_steps = [s for s in valid_steps if s.get("step_type") == "search"]
        no_search_steps = [s for s in valid_steps if s.get("step_type") == "no_search"]
        search_advantages = [float(s.get("search_advantage", 0.0)) for s in search_steps]
        no_search_reliabilities = [
            float(s.get("reasoning_reliability", 0.0)) for s in no_search_steps
        ]
        no_search_reliabilities_abs = [
            float(s.get("raw_reasoning_reliability", s.get("rel_no_search", 0.0))) for s in no_search_steps
        ]

        r_search_advantage_raw = mean(search_advantages) if search_advantages else 0.0
        r_reasoning_reliability_raw = mean(no_search_reliabilities) if no_search_reliabilities else 0.0
        r_reasoning_reliability_abs = mean(no_search_reliabilities_abs) if no_search_reliabilities_abs else 0.0
        r_process_raw = mean(process_scores) if process_scores else 0.0

        process_search_weight = len(search_steps) / len(valid_steps) if valid_steps else 0.0
        r_answer = 1.0 if answer_correct else 0.0
        r_format = 1.0 if format_ok else 0.0
        gate = float(answer_correct and format_ok) if self.config.process_gate else 1.0
        r_process_applied = gate * r_process_raw
        r_total = (
            (1.0 - self.config.lambda_format) * r_answer
            + self.config.lambda_format * r_format
            + self.config.lambda_process * r_process_applied
        )

        return {
            "question_id": str(item.get("question_id", "")),
            "dataset_name": str(item.get("dataset_name", "")),
            "question": str(item.get("question", "")),
            "sample_answer": gold_answers[0] if gold_answers else "",
            "gold_answers": gold_answers,
            "final_answer": str(state["final_answer"]),
            "answer_correct": answer_correct,
            "format_ok": format_ok,
            "completed_with_answer": bool(str(state["final_answer"]).strip()),
            "format_errors": parsed.get("errors", []),
            "gate": gate,
            "process_gate_enabled": self.config.process_gate,
            "search_count": int(parsed.get("search_step_count", 0)),
            "scored_search_count": len(search_steps),
            "no_search_count": int(parsed.get("no_search_step_count", 0)),
            "step_count": len(local_steps),
            "local_steps": local_steps,
            "evidence_source_evidence_count": len(search_steps),
            "evidence_source_missing_count": sum(1 for s in local_steps if s.get("evidence_source") == "missing"),
            "evidence_source_conclusion_fallback_count": len(search_steps),
            "evidence_source_evidence_rate": len(search_steps) / len(local_steps) if local_steps else 0.0,
            "positive_search_gain": 1.0 if r_search_advantage_raw > 0 else 0.0,
            "positive_process_score": 1.0 if r_process_raw > 0 else 0.0,
            "lambda_format": self.config.lambda_format,
            "lambda_process": self.config.lambda_process,
            "process_search_weight": process_search_weight,
            "process_aggregation": "equal_valid_step_mean",
            "valid_step_count": len(valid_steps),
            "no_search_reliability_baseline": self.config.no_search_reliability_baseline,
            "step_score_clipping_enabled": False,
            "prune_process_when_gate_off": self.config.process_gate,
            "process_pruned_by_gate": bool(state.get("process_pruned_by_gate", False)),
            "local_probe_k": self.config.local_probe_k,
            "R_answer": r_answer,
            "R_format": r_format,
            "R_process_raw": r_process_raw,
            "R_process_applied": r_process_applied,

            "R_process_gated": r_process_applied,
            "R_search_advantage_raw": r_search_advantage_raw,
            "R_reasoning_reliability_raw": r_reasoning_reliability_raw,
            "R_reasoning_reliability_abs": r_reasoning_reliability_abs,

            "R_search_gain_raw": r_process_raw,
            "R_search_gain_gated": r_process_applied,
            "R_total": r_total,
        }

    def _score_step(self, question: str, step: HiPRAGStep) -> dict[str, Any]:
        if step.step_type == "search":
            prompts = [
                build_search_factual_context(question, step),
                build_search_counterfactual_no_search_context(question, step),
            ]
            scores = []
            for prompt in prompts:
                bucket = []
                for _ in range(max(1, self.config.local_probe_k)):
                    bucket.append(
                        self.scorer.generate_and_score(
                            prompt,
                            self.config.max_new_tokens,
                            self.config.temperature,
                            self.config.top_p,
                            list(self.config.stop_sequences),
                        )
                    )
                scores.append(bucket)
            return self._summarize_search_step(scores[0], scores[1])

        prompt = build_no_search_reliability_context(question, step)
        scores = []
        for _ in range(max(1, self.config.local_probe_k)):
            scores.append(
                self.scorer.generate_and_score(
                    prompt,
                    self.config.max_new_tokens,
                    self.config.temperature,
                    self.config.top_p,
                    list(self.config.stop_sequences),
                )
            )
        return self._summarize_no_search_step(scores)

    def _score_jobs_batch(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not hasattr(self.scorer, "generate_and_score_batch") or len(jobs) == 1:
            return [self._score_step(str(job["question"]), job["step"]) for job in jobs]

        batch_size = int(os.environ.get("RELISEARCH_PROBE_BATCH_SIZE", "16"))
        if batch_size <= 0:
            batch_size = 16

        buckets: list[dict[str, list[Any]]] = [
            {"search_factual": [], "search_cf": [], "no_search": []}
            for _ in jobs
        ]
        stop_sequences = list(self.config.stop_sequences)

        prompts: list[str] = []
        prompt_meta: list[tuple[int, str]] = []
        for i, job in enumerate(jobs):
            question = str(job["question"])
            step = job["step"]
            if step.step_type == "search":
                prompts.append(build_search_factual_context(question, step))
                prompt_meta.append((i, "search_factual"))
                prompts.append(build_search_counterfactual_no_search_context(question, step))
                prompt_meta.append((i, "search_cf"))
            else:
                prompts.append(build_no_search_reliability_context(question, step))
                prompt_meta.append((i, "no_search"))

        if hasattr(self.scorer, "generate_and_score_token_ids"):
            batch_inputs = self.scorer.encode_prompts(prompts)
            del prompts
            prompt_lengths = [len(ids) for ids in batch_inputs]
            score_batch = self.scorer.generate_and_score_token_ids
        else:
            batch_inputs = prompts
            tokenizer = getattr(self.scorer, "tokenizer", None)
            prompt_lengths = [
                len(tokenizer(prompt, add_special_tokens=True)["input_ids"]) if tokenizer is not None else len(prompt)
                for prompt in prompts
            ]
            score_batch = self.scorer.generate_and_score_batch
        sorted_indices = sorted(range(len(batch_inputs)), key=prompt_lengths.__getitem__)

        session = (os.environ.get("RELISEARCH_PROBE_SESSION") == "1"
                   and hasattr(self.scorer, "score_token_batch_group"))
        batches = [sorted_indices[i:i + batch_size] for i in range(0, len(sorted_indices), batch_size)]
        group_size = 8 if session else 1
        options = (self.config.max_new_tokens, self.config.temperature, self.config.top_p, stop_sequences)
        for _ in range(max(1, self.config.local_probe_k)):
            for start in range(0, len(batches), group_size):
                group = batches[start:start + group_size]
                inputs = [[batch_inputs[i] for i in indices] for indices in group]
                scores = (self.scorer.score_token_batch_group(inputs, *options) if session
                          else [score_batch(inputs[0], *options)])
                if len(scores) != len(group):
                    raise RuntimeError("ReliSearch probe group cardinality mismatch")
                for indices, score_chunk in zip(group, scores):
                    if len(score_chunk) != len(indices):
                        raise RuntimeError("ReliSearch probe batch cardinality mismatch")
                    for i, score in zip(indices, score_chunk):
                        job_index, kind = prompt_meta[i]
                        buckets[job_index][kind].append(score)

        out = []
        for job, bucket in zip(jobs, buckets):
            step = job["step"]
            if step.step_type == "search":
                out.append(self._summarize_search_step(bucket["search_factual"], bucket["search_cf"]))
            else:
                out.append(self._summarize_no_search_step(bucket["no_search"]))
        return out

    def _probe_reliabilities(self, scores: list[Any]) -> tuple[float, list[float]] | None:
        if len(scores) != self.config.local_probe_k:
            raise ValueError("ReliSearch requires exactly K probe results per condition")
        has_empty_conclusion = False
        for score in scores:
            if (score.token_count == 0 and score.text == "" and score.token_logprobs == []
                    and math.isnan(float(score.avg_nll))):
                has_empty_conclusion = True
            elif score.token_count <= 0 or not math.isfinite(float(score.avg_nll)):
                raise ValueError("ReliSearch probe returned invalid generated uncertainty")
        if has_empty_conclusion:
            return None
        uncertainties = [float(x.avg_nll) for x in scores]
        values = [self.curve.reliability(u) for u in uncertainties]

        reliability = values[0] if len(values) == 1 else self.curve.reliability(mean(uncertainties))
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in [reliability, *values]):
            raise ValueError("ReliSearch calibration returned invalid reliability")
        return reliability, values

    def _summarize_search_step(self, factual_scores: list[Any], cf_scores: list[Any]) -> dict[str, Any]:
        u_factual = [x.avg_nll for x in factual_scores]
        u_cf = [x.avg_nll for x in cf_scores]
        factual = self._probe_reliabilities(factual_scores)
        counterfactual = self._probe_reliabilities(cf_scores)
        if factual is None or counterfactual is None:
            return dict(valid=False, error="empty_generated_conclusion", process_score=0.0)
        rel_factual, rel_factual_samples = factual
        rel_cf, rel_cf_samples = counterfactual
        raw_advantage = rel_factual - rel_cf
        return {
            "valid": True,
            "step_type": "search",
            "generated_path_factual": factual_scores[0].text,
            "generated_path_counterfactual_no_search": cf_scores[0].text,
            "U_factual": mean(u_factual),
            "U_counterfactual": mean(u_cf),
            "rel_factual": rel_factual,
            "rel_counterfactual": rel_cf,
            "search_advantage": raw_advantage,
            "raw_search_advantage": raw_advantage,
            "process_score": raw_advantage,

            "generated_path_pre": cf_scores[0].text,
            "generated_path_after": factual_scores[0].text,
            "U_pre": mean(u_cf),
            "U_after": mean(u_factual),
            "rel_pre": rel_cf,
            "rel_after": rel_factual,
            "search_gain": raw_advantage,
            "raw_search_gain": raw_advantage,
            "U_pre_samples": u_cf,
            "U_after_samples": u_factual,
            "rel_pre_samples": rel_cf_samples,
            "rel_after_samples": rel_factual_samples,
            "mean_U_pre": mean(u_cf),
            "mean_U_after": mean(u_factual),
            "std_U_pre": pstdev(u_cf) if len(u_cf) > 1 else 0.0,
            "std_U_after": pstdev(u_factual) if len(u_factual) > 1 else 0.0,
        }

    def _summarize_no_search_step(self, scores: list[Any]) -> dict[str, Any]:
        u_samples = [x.avg_nll for x in scores]
        result = self._probe_reliabilities(scores)
        if result is None:
            return dict(valid=False, error="empty_generated_conclusion", process_score=0.0)
        rel, rel_samples = result
        raw_centered = rel - float(self.config.no_search_reliability_baseline)
        return {
            "valid": True,
            "step_type": "no_search",
            "generated_path_no_search": scores[0].text,
            "U_no_search": mean(u_samples),
            "rel_no_search": rel,
            "raw_reasoning_reliability": rel,
            "raw_reasoning_reliability_centered": raw_centered,
            "reasoning_reliability": raw_centered,
            "process_score": raw_centered,
            "no_search_reliability_baseline": self.config.no_search_reliability_baseline,
            "search_advantage": 0.0,
            "raw_search_advantage": 0.0,

            "generated_path_pre": "",
            "generated_path_after": scores[0].text,
            "U_pre": 0.0,
            "U_after": mean(u_samples),
            "rel_pre": 0.0,
            "rel_after": rel,
            "search_gain": raw_centered,
            "raw_search_gain": raw_centered,
            "U_pre_samples": [],
            "U_after_samples": u_samples,
            "rel_pre_samples": [],
            "rel_after_samples": rel_samples,
            "mean_U_pre": 0.0,
            "mean_U_after": mean(u_samples),
            "std_U_pre": 0.0,
            "std_U_after": pstdev(u_samples) if len(u_samples) > 1 else 0.0,
        }
