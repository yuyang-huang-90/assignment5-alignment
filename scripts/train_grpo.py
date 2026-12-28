import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

from cs336_alignment import grpo
from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.vllm_utils import VLLMServer

base = Path(__file__).resolve().parent.parent
train_path = base / "data" / "gsm8k" / "train.jsonl"
test_path = base / "data" / "gsm8k" / "test.jsonl"

prompt_path = base / "cs336_alignment" / "prompts" / "r1_zero_three_shot_gsm8k.prompt"

MODEL_ID = "google/gemma-3-1b-it"

STEPS = 200
PROMPTS_PER_STEP = 32
GROUP_SIZE = 8
MICROBATCHES = 64
LEARNING_RATE = 1e-5
MAX_GRAD_NORM = 1.0
EVAL_EVERY = 10
EVAL_EXAMPLES = 1024
LOG_ROLLOUTS_EVERY = 40
VLLM_MEMORY_FRACTION = 0.35  # the rest of the GPU is for training
OUTPUT_NAME = "grpo"

# --local: a few small steps with a small model, only to check that the loop works
if "--local" in sys.argv:
    MODEL_ID = "google/gemma-3-270m-it"
    STEPS, PROMPTS_PER_STEP, MICROBATCHES = 3, 4, 32
    EVAL_EVERY, EVAL_EXAMPLES = 2, 32
    VLLM_MEMORY_FRACTION = 0.25
    OUTPUT_NAME = "grpo_local"


def generate_responses(server, prompts, params):
    """Return one response string (without the prompt) for each prompt."""
    # vLLM adds <bos> itself, so remove the one in the prompt text
    prompts = [p.removeprefix("<bos>") for p in prompts]
    return [c.text for c in server.generate_completions(prompts, params)]


def evaluate(server, prompts, ground_truths, params, output_path):
    """Grade one response per prompt, save the records and return the accuracy."""
    responses = generate_responses(server, prompts, params)
    rewards = [r1_zero_reward_fn(r, t) for r, t in zip(responses, ground_truths)]

    counts = {"format1_answer1": 0, "format1_answer0": 0, "format0_answer0": 0}
    for reward in rewards:
        if reward["format_reward"] == 0:
            counts["format0_answer0"] += 1
        elif reward["answer_reward"] == 0:
            counts["format1_answer0"] += 1
        else:
            counts["format1_answer1"] += 1
    accuracy = counts["format1_answer1"] / len(rewards)
    print(f"=== EVAL {output_path.stem}: accuracy {accuracy:.1%} ===", counts)

    with open(output_path, "w") as f:
        for prompt, response, truth, reward in zip(prompts, responses, ground_truths, rewards):
            record = {"prompt": prompt, "completion": response, "ground_truth": truth, **reward}
            f.write(json.dumps(record) + "\n")

    return accuracy


def print_step(records):
    """Print the newest step on one line, with averages over the last 10 steps."""
    r = records[-1]
    recent = records[-10:]
    avg_reward = sum(x["mean_reward"] for x in recent) / len(recent)
    avg_loss = sum(x["loss"] for x in recent) / len(recent)
    print(
        f"=== STEP {r['step']:>3}/{STEPS} | reward {r['mean_reward']:6.1%} (avg {avg_reward:6.1%})"
        f" | loss {r['loss']:+.4f} (avg {avg_loss:+.4f}) | format {r['mean_format_reward']:6.1%}"
        f" | grad {r['grad_norm']:6.2f} | entropy {r['token_entropy']:.3f}"
        f" | {r['mean_response_tokens']:.0f} tokens | {r['seconds']:.1f}s"
    )


def main():
    torch.manual_seed(0)

    # Load the train and eval sets, one dict per line (eval: part of test.jsonl)
    with open(train_path, "r") as f:
        train_examples = [json.loads(line) for line in f]
    with open(test_path, "r") as f:
        eval_examples = [json.loads(line) for line in f][:EVAL_EXAMPLES]

    # Ground truth: the final answer after ####
    train_ground_truths = [t["answer"].split("####")[-1].strip() for t in train_examples]
    eval_ground_truths = [t["answer"].split("####")[-1].strip() for t in eval_examples]

    # Fill the template with every question
    template = prompt_path.read_text()
    train_prompts = [template.format(question=t["question"]) for t in train_examples]
    eval_prompts = [template.format(question=t["question"]) for t in eval_examples]

    params = {
        "temperature": 1.0,
        "top_p": 1.0, "top_k": 0,  # override Gemma's defaults
        "max_tokens": 512,
        "stop": ["</answer>"],
        "include_stop_str_in_output": True,
        "n": 1,
        "seed": None,  # a fixed seed would repeat one answer for repeated prompts
    }

    output_dir = base / "outputs" / OUTPUT_NAME
    if OUTPUT_NAME == "grpo_local" and output_dir.exists():
        shutil.rmtree(output_dir)  # the local check always starts from step 0
    output_dir.mkdir(parents=True, exist_ok=True)

    # Start vLLM first: it needs its share of GPU memory to be free
    server = VLLMServer(
        model_id=MODEL_ID, gpu=0,
        gpu_memory_utilization=VLLM_MEMORY_FRACTION,
        weight_transfer_backend="ipc",
    )
    server.start()

    model, tokenizer = get_model_and_tokenizer(MODEL_ID, "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.0)

    # grpo.py tokenizes without special tokens, so put <bos> in the prompt text.
    train_prompts = [tokenizer.bos_token + p for p in train_prompts]
    eval_prompts = [tokenizer.bos_token + p for p in eval_prompts]

    # Resume from the last checkpoint, if there is one
    checkpoint_path = output_dir / "checkpoint.pt"
    start_step = 0
    best_accuracy = 0.0
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng_state"])
        start_step = checkpoint["step"]
        best_accuracy = checkpoint["best_accuracy"]
        print("resumed from step", start_step)

    # vLLM keeps its own copy of the weights: send ours, then again after every step
    server.init_weight_sync("cuda")
    server.sync_policy_weights(model)

    records = []
    # Step 0 scores the base model before any training
    for step in range(start_step, STEPS + 1):
        if step % EVAL_EVERY == 0:
            accuracy = evaluate(server, eval_prompts, eval_ground_truths, params, output_dir / f"step_{step}.jsonl")
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                model.save_pretrained(output_dir / "best")
                tokenizer.save_pretrained(output_dir / "best")
            print(f"=== BEST so far: {best_accuracy:.1%} ===")

        if step == STEPS:
            break

        step_start = time.time()

        # Pick random training questions, and repeat each one GROUP_SIZE times in a row
        picked = torch.randperm(len(train_prompts))[:PROMPTS_PER_STEP].tolist()
        repeated_prompts = [train_prompts[i] for i in picked for _ in range(GROUP_SIZE)]
        repeated_ground_truths = [train_ground_truths[i] for i in picked for _ in range(GROUP_SIZE)]

        # Generate one response per repeated prompt, with the current weights
        rollout_responses = generate_responses(server, repeated_prompts, params)

        # Update the model on those responses, then give vLLM the new weights
        loss, info = grpo.grpo_train_step(
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            gradient_accumulation_steps=MICROBATCHES,
            max_grad_norm=MAX_GRAD_NORM,
            reward_fn=r1_zero_reward_fn,
            repeated_prompts=repeated_prompts,
            rollout_responses=rollout_responses,
            repeated_ground_truths=repeated_ground_truths,
            group_size=GROUP_SIZE,
        )
        server.sync_policy_weights(model)

        # Log one JSON line per step
        lengths = [len(tokenizer(r, add_special_tokens=False)["input_ids"]) for r in rollout_responses]
        record = {
            "step": step + 1,  # count from 1: the last step is STEPS
            "loss": loss.item(),
            "grad_norm": info["grad_norm"].item(),
            "token_entropy": info["token_entropy"],
            "mean_reward": info["mean_reward"],
            "mean_format_reward": info["mean_format_reward"],
            "group_reward_std": info["group_reward_std"],  # 0 would mean nothing to learn from
            "mean_response_tokens": sum(lengths) / len(lengths),
            "seconds": time.time() - step_start,
        }
        records.append(record)
        print_step(records)
        with open(output_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")

        # Save the training rollouts now and then, to read them
        if step % LOG_ROLLOUTS_EVERY == 0:
            with open(output_dir / f"rollouts_{step}.jsonl", "w") as f:
                for prompt, response, truth in zip(repeated_prompts, rollout_responses, repeated_ground_truths):
                    f.write(json.dumps({"prompt": prompt, "completion": response, "ground_truth": truth}) + "\n")

        # Save a checkpoint: write to a temporary file first, so that stopping
        # in the middle of a save does not destroy the previous one
        if (step + 1) % EVAL_EVERY == 0 or step + 1 == STEPS:
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng_state": torch.get_rng_state(),
                "step": step + 1,
                "best_accuracy": best_accuracy,
            }
            torch.save(checkpoint, output_dir / "checkpoint.tmp")
            os.replace(output_dir / "checkpoint.tmp", checkpoint_path)


if __name__ == "__main__":
    main()
