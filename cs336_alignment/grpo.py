"""GRPO building blocks for CS336 assignment 5."""

from __future__ import annotations

from typing import Callable, Literal

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizerBase


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    all_full = []
    all_response_mask = []
    for prompt, output in zip(prompt_strs, output_strs):
        prompt_tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        output_tokens = tokenizer(output, add_special_tokens=False)["input_ids"]
        all_full.append(torch.tensor(prompt_tokens + output_tokens))
        mask = [False] * (len(prompt_tokens) - 1) + [True] * len(output_tokens)
        all_response_mask.append(torch.tensor(mask, dtype=torch.bool))

    padded = pad_sequence(all_full, batch_first=True, padding_value=tokenizer.pad_token_id)

    return {
        "input_ids": padded[:, :-1],
        "labels": padded[:, 1:],
        "response_mask": pad_sequence(all_response_mask, batch_first=True, padding_value=False),
    }


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> dict[str, torch.Tensor]:
    logits = model(input_ids).logits
    all_log_probs = F.log_softmax(logits, dim=-1)
    label_log_probs = torch.gather(all_log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():  # only logged, so do not keep memory for its gradient
        token_entropy = -torch.sum(torch.exp(all_log_probs) * all_log_probs, dim=-1)
    if return_token_entropy:
        return {
                "log_probs": label_log_probs,
                "token_entropy": token_entropy
                }
    else:
        return {
                "log_probs": label_log_probs
                }


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    rewards = []
    format_rewards = []
    for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
        reward = reward_fn(response, ground_truth)
        rewards.append(reward["reward"])
        format_rewards.append(reward["format_reward"])

    metadata = {
        "mean_reward": sum(rewards) / len(rewards),
        "mean_format_reward": sum(format_rewards) / len(format_rewards),
    }
    return torch.tensor(rewards), metadata


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    grouped = raw_rewards.reshape(-1, group_size)
    group_mean = grouped.mean(dim=-1, keepdim=True)
    group_std = grouped.std(dim=-1, keepdim=True)

    advantages = grouped
    if baseline == "mean":
        advantages = advantages - group_mean

    if advantage_normalizer == "std":
        advantages = advantages / (group_std + advantage_eps)
    elif advantage_normalizer == "mean":
        advantages = advantages / (group_mean + advantage_eps)

    return advantages.reshape(-1), {"mean": group_mean.mean().item(), "std": group_std.mean().item()}


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if importance_reweighting_method == "none":
        advantages = raw_rewards_or_advantages.reshape(-1, 1)
        loss = -advantages * policy_log_probs
        return loss, {}

    elif importance_reweighting_method in ("noclip", "grpo"):
        advantages = raw_rewards_or_advantages.reshape(-1, 1)
        ratio = torch.exp(policy_log_probs - old_log_probs)
        objective = advantages * ratio
        info = {}
        if importance_reweighting_method == "grpo":
            objective = torch.minimum(objective, advantages * ratio.clamp(1 - cliprange, 1 + cliprange))
            clipped = (ratio.detach() - 1).abs() > cliprange
            info["clip_fraction"] = (clipped if response_mask is None else clipped[response_mask.bool()]).float().mean()
        return -objective, info

    elif importance_reweighting_method == "gspo":
        advantages = raw_rewards_or_advantages.reshape(-1, 1)
        log_ratio = (policy_log_probs - old_log_probs) * response_mask
        token_count = response_mask.sum(dim=-1, keepdim=True).clamp(min=1)
        ratio = torch.exp(log_ratio.sum(dim=-1, keepdim=True) / token_count)  # one per sequence
        objective = torch.minimum(advantages * ratio, advantages * ratio.clamp(1 - cliprange, 1 + cliprange))
        clip_fraction = ((ratio.detach() - 1).abs() > cliprange).float().mean()
        return -objective * torch.ones_like(policy_log_probs), {"clip_fraction": clip_fraction}

    raise NotImplementedError


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    masked_loss = per_token_policy_gradient_loss * mask
    if loss_normalization == "constant":
        return masked_loss.sum() / normalization_constant
    else:
        row_sum_loss = masked_loss.sum(dim=-1)
        return (row_sum_loss / mask.sum(dim=-1).clamp(min=1)).mean(dim=-1)


def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    data = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    raw_rewards, reward_info = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
    advantages, group_info = compute_group_normalized_rewards(raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer)
    device = next(model.parameters()).device
    batch_size = len(data["input_ids"])
    microbatch_size = max(1, batch_size // gradient_accumulation_steps)
    total_loss = 0.0
    total_entropy = 0.0
    loss_info = {}

    optimizer.zero_grad()

    for start in range(0, batch_size, microbatch_size):
        piece = slice(start, start + microbatch_size)
        input_ids = data["input_ids"][piece].to(device)
        labels = data["labels"][piece].to(device)
        mask = data["response_mask"][piece].to(device)
        adv = advantages[piece].to(device)
        out = get_response_log_probs(model, input_ids, labels, return_token_entropy=True)
        per_token, piece_info = compute_policy_gradient_loss(
            adv, out["log_probs"], importance_reweighting_method,
            old_log_probs=None if old_log_probs is None else old_log_probs[piece].to(device),
            response_mask=mask,
            cliprange=cliprange,
        )
        loss = aggregate_loss_across_microbatch(per_token, mask, loss_normalization, normalization_constant)
        if loss_normalization == "sequence":
            loss = loss * (len(input_ids) / batch_size)
        loss.backward()
        total_loss += loss.detach()
        entropy = aggregate_loss_across_microbatch(out["token_entropy"].detach(), mask)
        total_entropy += entropy.item() * (len(input_ids) / batch_size)
        for key, value in piece_info.items():
            loss_info[key] = loss_info.get(key, 0.0) + value.item() * (len(input_ids) / batch_size)

    grad_norm = None
    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    optimizer.zero_grad()

    return total_loss, {
        **reward_info,
        **loss_info,
        "group_reward_std": group_info["std"],
        "grad_norm": grad_norm,
        "token_entropy": total_entropy,
    }
