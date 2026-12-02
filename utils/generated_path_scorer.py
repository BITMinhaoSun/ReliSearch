from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


def truncate_token_scores_at_stop(
    token_ids: list[int],
    token_logprobs: list[float],
    tokenizer: Any,
    stop_sequences: Sequence[str] | None,
) -> tuple[list[int], list[float]]:
    if len(token_ids) != len(token_logprobs):
        raise ValueError("token IDs and log probabilities must have equal lengths")
    stops = [s for s in (stop_sequences or ()) if s]
    if not token_ids or not stops:
        return token_ids, token_logprobs

    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    stop_start = min((i for s in stops if (i := text.find(s)) >= 0), default=-1)
    if stop_start < 0:
        return token_ids, token_logprobs

    decoder = getattr(getattr(tokenizer, "backend_tokenizer", None), "decoder", None)
    if (type(decoder).__name__ == "ByteLevel"
            and getattr(tokenizer, "clean_up_tokenization_spaces", True) is False
            and text[stop_start].isascii()):
        through_stop_start = text[:stop_start + 1]
        lo, hi = 1, len(token_ids)
        while lo < hi:
            mid = (lo + hi) // 2
            prefix = tokenizer.decode(token_ids[:mid], skip_special_tokens=True)
            if prefix.startswith(through_stop_start):
                hi = mid
            else:
                lo = mid + 1
        keep = lo - 1
    else:
        content = text[:stop_start]
        keep = len(token_ids) - 1
        while keep:
            prefix = tokenizer.decode(token_ids[:keep], skip_special_tokens=True)
            if content.startswith(prefix):
                break
            keep -= 1
    return token_ids[:keep], token_logprobs[:keep]


@dataclass
class GeneratedPathScore:
    text: str
    avg_nll: float
    token_count: int
    token_logprobs: list[float]


class GeneratedPathScorer:
    def __init__(self, model_path: str, bf16: bool = True, device_map: str = "auto"):
        global torch
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if bf16 and torch.cuda.is_available() else torch.float32,
            device_map=device_map,
            trust_remote_code=True,
        )
        self.model.eval()

    def generate_and_score(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop_sequences: list[str] | None = None,
    ) -> GeneratedPathScore:
        return self.generate_and_score_batch(
            [prompt],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_sequences=stop_sequences,
        )[0]

    def generate_and_score_batch(
        self,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop_sequences: list[str] | None = None,
    ) -> list[GeneratedPathScore]:
        if not prompts:
            return []
        unique_prompts: list[str] = []
        prompt_to_unique: dict[str, int] = {}
        scatter: list[int] = []
        for prompt in prompts:
            unique_index = prompt_to_unique.get(prompt) if temperature <= 0 else None
            if unique_index is None:
                unique_index = len(unique_prompts)
                prompt_to_unique[prompt] = unique_index
                unique_prompts.append(prompt)
            scatter.append(unique_index)

        prompt_lengths = [
            len(self.tokenizer(prompt, add_special_tokens=True)["input_ids"])
            for prompt in unique_prompts
        ]
        sorted_indices = sorted(range(len(unique_prompts)), key=lambda i: prompt_lengths[i])
        unique_results: list[GeneratedPathScore | None] = [None] * len(unique_prompts)

        for start in range(0, len(sorted_indices), max(1, len(sorted_indices))):
            chunk_indices = sorted_indices[start : start + max(1, len(sorted_indices))]
            chunk_prompts = [unique_prompts[i] for i in chunk_indices]
            chunk_scores = self._generate_and_score_prompt_chunk(
                chunk_prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                stop_sequences=stop_sequences,
            )
            for prompt_index, score in zip(chunk_indices, chunk_scores):
                unique_results[prompt_index] = score

        return [unique_results[i] for i in scatter]

    def _generate_and_score_prompt_chunk(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop_sequences: list[str] | None,
    ) -> list[GeneratedPathScore]:
        old_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        self.tokenizer.padding_side = old_padding_side
        do_sample = temperature > 0
        self.model.eval()
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
        prompt_len = inputs["input_ids"].shape[1]
        transitions = self.model.compute_transition_scores(
            out.sequences,
            out.scores,
            normalize_logits=True,
        )
        results = []
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        for row_idx, seq in enumerate(out.sequences):
            gen_ids = seq[prompt_len:]
            ids = gen_ids.tolist()
            end = next((i for i, token in enumerate(ids) if token in eos_ids), len(ids))
            transition = transitions[row_idx][:end].detach().float().cpu().tolist()
            kept, token_logprobs = truncate_token_scores_at_stop(
                ids[:end], transition, self.tokenizer, stop_sequences
            )
            text = self.tokenizer.decode(kept, skip_special_tokens=True)
            avg_nll = -sum(token_logprobs) / len(token_logprobs) if token_logprobs else float("nan")
            results.append(
                GeneratedPathScore(
                    text=text.strip(),
                    avg_nll=float(avg_nll),
                    token_count=len(token_logprobs),
                    token_logprobs=token_logprobs,
                )
            )
        return results
