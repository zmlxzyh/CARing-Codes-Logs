# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Metrics related to the PPO trainer.
"""

from collections import Counter, defaultdict
from functools import partial
from typing import Any, Callable

import numpy as np
import torch

from verl import DataProto
from verl.utils.import_utils import deprecated


@deprecated("verl.utils.metric.reduce_metrics")
def reduce_metrics(metrics: dict[str, list[Any]]) -> dict[str, Any]:
    """
    Reduces a dictionary of metric lists by computing the mean of each list.

    Args:
        metrics: A dictionary mapping metric names to lists of metric values.

    Returns:
        A dictionary with the same keys but with each list replaced by its mean value.

    Example:
        >>> metrics = {"loss": [1.0, 2.0, 3.0], "accuracy": [0.8, 0.9, 0.7]}
        >>> reduce_metrics(metrics)
        {"loss": 2.0, "accuracy": 0.8}
    """
    from verl.utils.metric import reduce_metrics

    return reduce_metrics(metrics)


def compute_rollout_group_metrics(
    group_ids: list[Any] | np.ndarray,
    answer_sids: list[Any] | np.ndarray,
    exact_matches: list[Any] | np.ndarray,
    *,
    diversity_bonuses: list[Any] | np.ndarray | None = None,
    ground_truth_sid_counts: list[Any] | np.ndarray | None = None,
    rollout_prefix: str = "rollout",
    reward_prefix: str = "reward",
) -> dict[str, float]:
    """Aggregate empirical SID diversity and ground-truth coverage by rollout group.

    SID entropy is computed from the empirical distribution of successfully
    parsed final-answer SIDs. Invalid answers are excluded from that distribution
    and remain visible through ``sid_parse_rate``. Group-normalized entropy uses
    the full rollout group size as its maximum support, so it is comparable across
    groups with the same configured rollout count. Global entropy pools parsed
    answers across the whole training batch and therefore exposes cross-prompt
    popularity collapse that group-only metrics cannot detect.
    """
    group_ids = list(group_ids)
    answer_sids = [
        "" if answer_sid is None else str(answer_sid).strip()
        for answer_sid in answer_sids
    ]
    exact_matches = [float(value) for value in exact_matches]
    if not (len(group_ids) == len(answer_sids) == len(exact_matches)):
        raise ValueError("rollout metric inputs must have equal lengths")
    if diversity_bonuses is not None:
        diversity_bonuses = [float(value) for value in diversity_bonuses]
        if len(diversity_bonuses) != len(group_ids):
            raise ValueError("diversity_bonuses must match the rollout count")
    if ground_truth_sid_counts is not None:
        ground_truth_sid_counts = [int(value) for value in ground_truth_sid_counts]
        if len(ground_truth_sid_counts) != len(group_ids):
            raise ValueError("ground_truth_sid_counts must match the rollout count")
        if any(value <= 0 for value in ground_truth_sid_counts):
            raise ValueError("ground_truth_sid_counts must contain only positive values")
    if not group_ids:
        return {}
    if any(value not in {0.0, 1.0} for value in exact_matches):
        raise ValueError("exact_matches must contain only binary values")

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        grouped_indices[str(group_id)].append(index)

    unique_counts: list[float] = []
    unique_ratios: list[float] = []
    dominant_shares: list[float] = []
    all_same_groups: list[float] = []
    exact_hit_counts: list[float] = []
    unique_exact_sid_counts: list[float] = []
    sid_entropies: list[float] = []
    normalized_sid_entropies: list[float] = []
    effective_sid_counts: list[float] = []
    gt_union_coverages: list[float] = []
    gt_union_hit_total = 0
    ground_truth_sid_total = 0
    parsed_count = 0

    global_answer_counts = Counter(answer_sid for answer_sid in answer_sids if answer_sid)
    global_parsed_count = sum(global_answer_counts.values())
    if global_parsed_count:
        global_probabilities = (
            np.asarray(list(global_answer_counts.values()), dtype=float)
            / global_parsed_count
        )
        global_sid_entropy = float(
            -np.sum(global_probabilities * np.log(global_probabilities))
        )
        global_sid_effective_count = float(np.exp(global_sid_entropy))
        global_sid_top1_share = max(global_answer_counts.values()) / global_parsed_count
    else:
        global_sid_entropy = 0.0
        global_sid_effective_count = 0.0
        global_sid_top1_share = 0.0

    for indices in grouped_indices.values():
        parsed_answers = [answer_sids[index] for index in indices if answer_sids[index]]
        parsed_count += len(parsed_answers)
        answer_counts = Counter(parsed_answers)
        unique_count = len(answer_counts)
        dominant_count = max(answer_counts.values(), default=0)
        group_size = len(indices)
        correct_answers = {
            answer_sids[index]
            for index in indices
            if exact_matches[index] == 1.0 and answer_sids[index]
        }

        if parsed_answers:
            probabilities = np.asarray(list(answer_counts.values()), dtype=float) / len(parsed_answers)
            sid_entropy = float(-np.sum(probabilities * np.log(probabilities)))
            effective_sid_count = float(np.exp(sid_entropy))
        else:
            sid_entropy = 0.0
            effective_sid_count = 0.0
        max_group_entropy = float(np.log(group_size)) if group_size > 1 else 0.0
        normalized_sid_entropy = sid_entropy / max_group_entropy if max_group_entropy > 0 else 0.0

        unique_counts.append(float(unique_count))
        unique_ratios.append(unique_count / group_size)
        dominant_shares.append(dominant_count / group_size)
        all_same_groups.append(float(len(parsed_answers) == group_size and unique_count == 1))
        exact_hit_counts.append(sum(exact_matches[index] for index in indices))
        unique_exact_sid_counts.append(float(len(correct_answers)))
        sid_entropies.append(sid_entropy)
        normalized_sid_entropies.append(normalized_sid_entropy)
        effective_sid_counts.append(effective_sid_count)

        if ground_truth_sid_counts is not None:
            group_ground_truth_counts = {ground_truth_sid_counts[index] for index in indices}
            if len(group_ground_truth_counts) != 1:
                raise ValueError("ground_truth_sid_counts must be constant within each rollout group")
            ground_truth_sid_count = group_ground_truth_counts.pop()
            unique_exact_sid_count = len(correct_answers)
            if unique_exact_sid_count > ground_truth_sid_count:
                raise ValueError("unique exact SID count cannot exceed the ground-truth SID count")
            gt_union_coverages.append(unique_exact_sid_count / ground_truth_sid_count)
            gt_union_hit_total += unique_exact_sid_count
            ground_truth_sid_total += ground_truth_sid_count

    metrics = {
        f"{rollout_prefix}/sid_unique_count/mean": float(np.mean(unique_counts)),
        f"{rollout_prefix}/sid_unique_count/min": float(np.min(unique_counts)),
        f"{rollout_prefix}/sid_unique_count/max": float(np.max(unique_counts)),
        f"{rollout_prefix}/sid_unique_ratio/mean": float(np.mean(unique_ratios)),
        f"{rollout_prefix}/sid_entropy_group/mean": float(np.mean(sid_entropies)),
        f"{rollout_prefix}/sid_entropy_group_normalized/mean": float(np.mean(normalized_sid_entropies)),
        f"{rollout_prefix}/sid_effective_count_group/mean": float(np.mean(effective_sid_counts)),
        f"{rollout_prefix}/sid_entropy_global": global_sid_entropy,
        f"{rollout_prefix}/sid_effective_count_global": global_sid_effective_count,
        f"{rollout_prefix}/sid_top1_share_global": global_sid_top1_share,
        f"{rollout_prefix}/sid_dominant_share/mean": float(np.mean(dominant_shares)),
        f"{rollout_prefix}/sid_dominant_share/max": float(np.max(dominant_shares)),
        f"{rollout_prefix}/sid_all_same_group_rate": float(np.mean(all_same_groups)),
        f"{rollout_prefix}/sid_parse_rate": parsed_count / len(answer_sids),
        f"{reward_prefix}/exact_match/mean": float(np.mean(exact_matches)),
        f"{reward_prefix}/exact_match_hits_per_group/mean": float(np.mean(exact_hit_counts)),
        f"{reward_prefix}/exact_match_hits_per_group/min": float(np.min(exact_hit_counts)),
        f"{reward_prefix}/exact_match_hits_per_group/max": float(np.max(exact_hit_counts)),
        f"{reward_prefix}/unique_exact_sids_per_group/mean": float(np.mean(unique_exact_sid_counts)),
        f"{reward_prefix}/unique_exact_sids_per_group/min": float(np.min(unique_exact_sid_counts)),
        f"{reward_prefix}/unique_exact_sids_per_group/max": float(np.max(unique_exact_sid_counts)),
    }

    if ground_truth_sid_counts is not None:
        metrics.update(
            {
                f"{reward_prefix}/gt_union_coverage/mean": float(np.mean(gt_union_coverages)),
                f"{reward_prefix}/gt_union_coverage/min": float(np.min(gt_union_coverages)),
                f"{reward_prefix}/gt_union_coverage/max": float(np.max(gt_union_coverages)),
                f"{reward_prefix}/gt_union_coverage/micro": (
                    gt_union_hit_total / ground_truth_sid_total
                ),
            }
        )

    if diversity_bonuses is not None:
        bonuses = np.asarray(diversity_bonuses, dtype=float)
        hit_bonuses = bonuses[np.asarray(exact_matches, dtype=float) == 1.0]
        # A hit-conditioned mean of 0 indicates a group with no exact-match hit,
        # since a positive beta makes every hit carry a strictly positive bonus.
        metrics[f"{reward_prefix}/diversity_bonus/mean"] = float(np.mean(bonuses))
        metrics[f"{reward_prefix}/diversity_bonus/max"] = float(np.max(bonuses))
        metrics[f"{reward_prefix}/diversity_bonus/mean_given_hit"] = (
            float(np.mean(hit_bonuses)) if hit_bonuses.size else 0.0
        )

    return metrics


def _compute_response_info(batch: DataProto) -> dict[str, Any]:
    """
    Computes information about prompts and responses from a batch.

    This is an internal helper function that extracts masks and lengths for prompts and responses.

    Args:
        batch: A DataProto object containing batch data with responses and attention masks.

    Returns:
        A dictionary containing:
            - response_mask: Attention mask for the response tokens
            - prompt_length: Tensor of prompt lengths for each item in the batch
            - response_length: Tensor of response lengths for each item in the batch
    """
    response_length = batch.batch["responses"].shape[-1]

    prompt_mask = batch.batch["attention_mask"][:, :-response_length]
    response_mask = batch.batch["attention_mask"][:, -response_length:]

    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()  # (batch_size,)

    return dict(
        response_mask=response_mask,
        prompt_length=prompt_length,
        response_length=response_length,
    )


def compute_data_metrics(batch: DataProto, use_critic: bool = True) -> dict[str, Any]:
    """
    Computes various metrics from a batch of data for PPO training.

    This function calculates metrics related to scores, rewards, advantages, returns, values,
    and sequence lengths from a batch of data. It provides statistical information (mean, max, min)
    for each metric category.

    Args:
        batch: A DataProto object containing batch data with token-level scores, rewards, advantages, etc.
        use_critic: Whether to include critic-specific metrics. Defaults to True.

    Returns:
        A dictionary of metrics including:
            - critic/score/mean, max, min: Statistics about sequence scores
            - critic/rewards/mean, max, min: Statistics about sequence rewards
            - critic/advantages/mean, max, min: Statistics about advantages
            - critic/returns/mean, max, min: Statistics about returns
            - critic/values/mean, max, min: Statistics about critic values (if use_critic=True)
            - critic/vf_explained_var: Explained variance of the value function (if use_critic=True)
            - response_length/mean, max, min, clip_ratio: Statistics about response lengths
            - prompt_length/mean, max, min, clip_ratio: Statistics about prompt lengths
            - num_turns/mean, max, min: Statistics about the number of multi-turn conversations
    """
    sequence_score = batch.batch["token_level_scores"].sum(-1)
    sequence_reward = batch.batch["token_level_rewards"].sum(-1)

    advantages = batch.batch["advantages"]
    returns = batch.batch["returns"]

    max_response_length = batch.batch["responses"].shape[-1]

    prompt_mask = batch.batch["attention_mask"][:, :-max_response_length].bool()
    response_mask = batch.batch["response_mask"].bool()

    max_prompt_length = prompt_mask.size(-1)

    response_info = _compute_response_info(batch)
    prompt_length = response_info["prompt_length"]
    response_length = response_info["response_length"]

    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)

    if use_critic:
        values = batch.batch["values"]
        valid_values = torch.masked_select(values, response_mask)
        return_diff_var = torch.var(valid_returns - valid_values)
        return_var = torch.var(valid_returns)

    metrics = {
        # score
        "critic/score/mean": torch.mean(sequence_score).detach().item(),
        "critic/score/max": torch.max(sequence_score).detach().item(),
        "critic/score/min": torch.min(sequence_score).detach().item(),
        # reward
        "critic/rewards/mean": torch.mean(sequence_reward).detach().item(),
        "critic/rewards/max": torch.max(sequence_reward).detach().item(),
        "critic/rewards/min": torch.min(sequence_reward).detach().item(),
        # adv
        "critic/advantages/mean": torch.mean(valid_adv).detach().item(),
        "critic/advantages/max": torch.max(valid_adv).detach().item(),
        "critic/advantages/min": torch.min(valid_adv).detach().item(),
        # returns
        "critic/returns/mean": torch.mean(valid_returns).detach().item(),
        "critic/returns/max": torch.max(valid_returns).detach().item(),
        "critic/returns/min": torch.min(valid_returns).detach().item(),
        **(
            {
                # values
                "critic/values/mean": torch.mean(valid_values).detach().item(),
                "critic/values/max": torch.max(valid_values).detach().item(),
                "critic/values/min": torch.min(valid_values).detach().item(),
                # vf explained var
                "critic/vf_explained_var": (1.0 - return_diff_var / (return_var + 1e-5)).detach().item(),
            }
            if use_critic
            else {}
        ),
        # response length
        "response_length/mean": torch.mean(response_length).detach().item(),
        "response_length/max": torch.max(response_length).detach().item(),
        "response_length/min": torch.min(response_length).detach().item(),
        "response_length/clip_ratio": torch.mean(torch.eq(response_length, max_response_length).float())
        .detach()
        .item(),
        # prompt length
        "prompt_length/mean": torch.mean(prompt_length).detach().item(),
        "prompt_length/max": torch.max(prompt_length).detach().item(),
        "prompt_length/min": torch.min(prompt_length).detach().item(),
        "prompt_length/clip_ratio": torch.mean(torch.eq(prompt_length, max_prompt_length).float()).detach().item(),
    }

    # multi-turn conversation
    if "__num_turns__" in batch.non_tensor_batch:
        num_turns = batch.non_tensor_batch["__num_turns__"]
        metrics["num_turns/min"] = num_turns.min()
        metrics["num_turns/max"] = num_turns.max()
        metrics["num_turns/mean"] = num_turns.mean()

    return metrics


def compute_timing_metrics(batch: DataProto, timing_raw: dict[str, float]) -> dict[str, Any]:
    """
    Computes timing metrics for different processing stages in PPO training.

    This function calculates both raw timing metrics (in seconds) and per-token timing metrics
    (in milliseconds) for various processing stages like generation, reference computation,
    value computation, advantage computation, and model updates.

    Args:
        batch: A DataProto object containing batch data with responses and attention masks.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.

    Returns:
        A dictionary containing:
            - timing_s/{name}: Raw timing in seconds for each stage
            - timing_per_token_ms/{name}: Per-token timing in milliseconds for each stage

    Note:
        Different stages use different token counts for normalization:
        - "gen" uses only response tokens
        - Other stages ("ref", "values", "adv", "update_critic", "update_actor") use all tokens
          (prompt + response)
    """
    response_info = _compute_response_info(batch)
    num_prompt_tokens = torch.sum(response_info["prompt_length"]).item()
    num_response_tokens = torch.sum(response_info["response_length"]).item()
    num_overall_tokens = num_prompt_tokens + num_response_tokens

    num_tokens_of_section = {
        "gen": num_response_tokens,
        **{name: num_overall_tokens for name in ["ref", "values", "adv", "update_critic", "update_actor"]},
    }

    return {
        **{f"timing_s/{name}": value for name, value in timing_raw.items()},
        **{
            f"timing_per_token_ms/{name}": timing_raw[name] * 1000 / num_tokens_of_section[name]
            for name in set(num_tokens_of_section.keys()) & set(timing_raw.keys())
        },
    }


def compute_throughout_metrics(batch: DataProto, timing_raw: dict[str, float], n_gpus: int) -> dict[str, Any]:
    """
    Computes throughput metrics for PPO training.

    This function calculates performance metrics related to token processing speed,
    including the total number of tokens processed, time per step, and throughput
    (tokens per second per GPU).

    Args:
        batch: A DataProto object containing batch data with meta information about token counts.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.
                   Must contain a "step" key with the total step time.
        n_gpus: Number of GPUs used for training.

    Returns:
        A dictionary containing:
            - perf/total_num_tokens: Total number of tokens processed in the batch
            - perf/time_per_step: Time taken for the step in seconds
            - perf/throughput: Tokens processed per second per GPU

    Note:
        The throughput is calculated as total_tokens / (time * n_gpus) to normalize
        across different GPU counts.
    """
    total_num_tokens = sum(batch.meta_info["global_token_num"])
    time = timing_raw["step"]
    # estimated_flops, promised_flops = flops_function.estimate_flops(num_tokens, time)
    # f'Actual TFLOPs/s/GPU​': estimated_flops/(n_gpus),
    # f'Theoretical TFLOPs/s/GPU​': promised_flops,
    return {
        "perf/total_num_tokens": total_num_tokens,
        "perf/time_per_step": time,
        "perf/throughput": total_num_tokens / (time * n_gpus),
    }


def bootstrap_metric(
    data: list[Any],
    subset_size: int,
    reduce_fns: list[Callable[[np.ndarray], float]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> list[tuple[float, float]]:
    """
    Performs bootstrap resampling to estimate statistics of metrics.

    This function uses bootstrap resampling to estimate the mean and standard deviation
    of metrics computed by the provided reduction functions on random subsets of the data.

    Args:
        data: List of data points to bootstrap from.
        subset_size: Size of each bootstrap sample.
        reduce_fns: List of functions that compute a metric from a subset of data.
        n_bootstrap: Number of bootstrap iterations. Defaults to 1000.
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        A list of tuples, where each tuple contains (mean, std) for a metric
        corresponding to each reduction function in reduce_fns.

    Example:
        >>> data = [1, 2, 3, 4, 5]
        >>> reduce_fns = [np.mean, np.max]
        >>> bootstrap_metric(data, 3, reduce_fns)
        [(3.0, 0.5), (4.5, 0.3)]  # Example values
    """
    np.random.seed(seed)

    bootstrap_metric_lsts = [[] for _ in range(len(reduce_fns))]
    for _ in range(n_bootstrap):
        bootstrap_idxs = np.random.choice(len(data), size=subset_size, replace=True)
        bootstrap_data = [data[i] for i in bootstrap_idxs]
        for i, reduce_fn in enumerate(reduce_fns):
            bootstrap_metric_lsts[i].append(reduce_fn(bootstrap_data))
    return [(np.mean(lst), np.std(lst)) for lst in bootstrap_metric_lsts]


def calc_maj_val(data: list[dict[str, Any]], vote_key: str, val_key: str) -> float:
    """
    Calculate a value based on majority voting.

    This function identifies the most common value for a specified vote key
    in the data, then returns the corresponding value for that majority vote.

    Args:
        data: List of dictionaries, where each dictionary contains both vote_key and val_key.
        vote_key: The key in each dictionary used for voting/counting.
        val_key: The key in each dictionary whose value will be returned for the majority vote.

    Returns:
        The value associated with the most common vote.

    Example:
        >>> data = [
        ...     {"pred": "A", "val": 0.9},
        ...     {"pred": "B", "val": 0.8},
        ...     {"pred": "A", "val": 0.7}
        ... ]
        >>> calc_maj_val(data, vote_key="pred", val_key="val")
        0.9  # Returns the first "val" for the majority vote "A"
    """
    vote2vals = defaultdict(list)
    for d in data:
        vote2vals[d[vote_key]].append(d[val_key])

    vote2cnt = {k: len(v) for k, v in vote2vals.items()}
    maj_vote = max(vote2cnt, key=vote2cnt.get)

    maj_val = vote2vals[maj_vote][0]

    return maj_val


def process_validation_metrics(
    data_sources: list[str], sample_inputs: list[str], infos_dict: dict[str, list[Any]], seed: int = 42
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Process validation metrics into a structured format with statistical analysis.

    This function organizes validation metrics by data source and prompt, then computes
    various statistical measures including means, standard deviations, best/worst values,
    and majority voting results. It also performs bootstrap sampling to estimate statistics
    for different sample sizes.

    Args:
        data_sources: List of data source identifiers for each sample.
        sample_inputs: List of input prompts corresponding to each sample.
        infos_dict: Dictionary mapping variable names to lists of values for each sample.
        seed: Random seed for bootstrap sampling. Defaults to 42.

    Returns:
        A nested dictionary with the structure:
        {
            data_source: {
                variable_name: {
                    metric_name: value
                }
            }
        }

        Where metric_name includes:
        - "mean@N": Mean value across N samples
        - "std@N": Standard deviation across N samples
        - "best@N/mean": Mean of the best values in bootstrap samples of size N
        - "best@N/std": Standard deviation of the best values in bootstrap samples
        - "worst@N/mean": Mean of the worst values in bootstrap samples
        - "worst@N/std": Standard deviation of the worst values in bootstrap samples
        - "maj@N/mean": Mean of majority voting results in bootstrap samples (if "pred" exists)
        - "maj@N/std": Standard deviation of majority voting results (if "pred" exists)

    Example:
        >>> data_sources = ["source1", "source1", "source2"]
        >>> sample_inputs = ["prompt1", "prompt1", "prompt2"]
        >>> infos_dict = {"score": [0.8, 0.9, 0.7], "pred": ["A", "A", "B"]}
        >>> result = process_validation_metrics(data_sources, sample_inputs, infos_dict)
        >>> # result will contain statistics for each data source and variable
    """
    # Group metrics by data source, prompt and variable
    data_src2prompt2var2vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sample_idx, data_source in enumerate(data_sources):
        prompt = sample_inputs[sample_idx]
        var2vals = data_src2prompt2var2vals[data_source][prompt]
        for var_name, var_vals in infos_dict.items():
            var2vals[var_name].append(var_vals[sample_idx])

    # Calculate metrics for each group
    data_src2prompt2var2metric = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for data_source, prompt2var2vals in data_src2prompt2var2vals.items():
        for prompt, var2vals in prompt2var2vals.items():
            for var_name, var_vals in var2vals.items():
                if isinstance(var_vals[0], str):
                    continue

                metric = {}
                n_resps = len(var_vals)
                metric[f"mean@{n_resps}"] = np.mean(var_vals)

                if n_resps > 1:
                    metric[f"std@{n_resps}"] = np.std(var_vals)

                    ns = []
                    n = 2
                    while n < n_resps:
                        ns.append(n)
                        n *= 2
                    ns.append(n_resps)

                    for n in ns:
                        [(bon_mean, bon_std), (won_mean, won_std)] = bootstrap_metric(
                            data=var_vals, subset_size=n, reduce_fns=[np.max, np.min], seed=seed
                        )
                        metric[f"best@{n}/mean"], metric[f"best@{n}/std"] = bon_mean, bon_std
                        metric[f"worst@{n}/mean"], metric[f"worst@{n}/std"] = won_mean, won_std
                        if var2vals.get("pred", None) is not None:
                            vote_data = [
                                {"val": val, "pred": pred} for val, pred in zip(var_vals, var2vals["pred"], strict=True)
                            ]
                            [(maj_n_mean, maj_n_std)] = bootstrap_metric(
                                data=vote_data,
                                subset_size=n,
                                reduce_fns=[partial(calc_maj_val, vote_key="pred", val_key="val")],
                                seed=seed,
                            )
                            metric[f"maj@{n}/mean"], metric[f"maj@{n}/std"] = maj_n_mean, maj_n_std

                data_src2prompt2var2metric[data_source][prompt][var_name] = metric

    # Aggregate metrics across prompts
    data_src2var2metric2prompt_vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for data_source, prompt2var2metric in data_src2prompt2var2metric.items():
        for prompt, var2metric in prompt2var2metric.items():
            for var_name, metric in var2metric.items():
                for metric_name, metric_val in metric.items():
                    data_src2var2metric2prompt_vals[data_source][var_name][metric_name].append(metric_val)

    data_src2var2metric2val = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for data_source, var2metric2prompt_vals in data_src2var2metric2prompt_vals.items():
        for var_name, metric2prompt_vals in var2metric2prompt_vals.items():
            for metric_name, prompt_vals in metric2prompt_vals.items():
                data_src2var2metric2val[data_source][var_name][metric_name] = np.mean(prompt_vals)

    return data_src2var2metric2val