import json
from pathlib import Path

from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from cs336_alignment.vllm_utils import VLLMServer

base = Path(__file__).resolve().parent.parent
data_path = base / "data" / "gsm8k" / "test.jsonl"

prompt_path = base / "cs336_alignment" / "prompts"

MODEL_ID = "google/gemma-3-1b-it"

# Per prompt file: how to grade it, and where generation stops (handout 3.4).
PROMPTS = {
    "question_only.prompt": {"reward_fn": question_only_reward_fn, "stop": None},
    "r1_zero.prompt": {"reward_fn": r1_zero_reward_fn, "stop": ["</answer>"]},
    "r1_zero_three_shot_gsm8k.prompt": {"reward_fn": r1_zero_reward_fn, "stop": ["</answer>"]},
}

def main():
    # Load the test set, one dict per line
    with open(data_path, "r") as f:
        tests = [json.loads(line) for line in f]

    # Ground truth: the final answer after ####
    ground_truths = [t["answer"].split("####")[-1].strip() for t in tests]

    # Fill each template with every question: {prompt name: list of prompts}
    filled_prompts = {}
    for name in PROMPTS:
        template = (prompt_path / name).read_text()
        filled_prompts[name] = [template.format(question=t["question"]) for t in tests]

    # Start the vLLM server; it is stopped automatically when the script exits.
    server = VLLMServer(model_id=MODEL_ID, gpu=0)
    server.start()

    sampling_params = {}
    for name, config in PROMPTS.items():
        params = {
            "temperature": 1.0,
            "top_p": 1.0, "top_k": 0,  # override Gemma's defaults
            "max_tokens": 512,
            "n": 1,
            "seed": 0,
        }
        if config["stop"] is not None:
            params["stop"] = config["stop"]
            params["include_stop_str_in_output"] = True
        sampling_params[name] = params

    # Generate completions for the full test set
    completions = {}
    for name in PROMPTS:
        completions[name] = server.generate_completions(
                filled_prompts[name],
                sampling_params[name]
                )

    # Grade and count the three outcome categories per prompt
    rewards = {}
    for name, config in PROMPTS.items():
        counts = {"format1_answer1": 0, "format1_answer0": 0, "format0_answer0": 0}
        rewards[name] = []
        for completion, truth in zip(completions[name], ground_truths):
            reward = config["reward_fn"](completion.text, truth)
            rewards[name].append(reward)

            if reward["format_reward"] == 0:
                counts["format0_answer0"] += 1
            elif reward["answer_reward"] == 0:
                counts["format1_answer0"] += 1
            else:
                counts["format1_answer1"] += 1
        print(name, counts)

    # Save prompts, completions and rewards, one .jsonl file per prompt
    output_dir = base / "outputs" / MODEL_ID.split("/")[-1]
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, config in PROMPTS.items():
        with open(output_dir / f"{Path(name).stem}.jsonl", "w") as f:
            for prompt, completion, truth, reward in zip(
                    filled_prompts[name], completions[name], ground_truths, rewards[name]
                    ):
                record = {"prompt": prompt, "completion": completion.text, "ground_truth": truth, **reward}
                f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
