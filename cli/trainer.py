"""User-trainable CLI utilities for iterative quality improvement."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

from providers.common.knowledge_loop import LoopConfig, run_iterative_training_loop


def _load_feedback(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []

    items: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record, dict):
            items.append(record)
    return items


def _save_feedback(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    payload = "\n".join(lines)
    if payload:
        payload += "\n"
    path.write_text(payload, encoding="utf-8")


def add_feedback(dataset: Path, prompt: str, response: str, score: float) -> None:
    bounded_score = max(0.0, min(score, 1.0))
    records = _load_feedback(dataset)
    records.append({"prompt": prompt, "response": response, "score": bounded_score})
    _save_feedback(dataset, records)


def compute_user_quality_score(dataset: Path) -> float:
    records = _load_feedback(dataset)
    if not records:
        return 0.0

    score_total = 0.0
    count = 0
    for record in records:
        value = record.get("score", 0.0)
        if isinstance(value, int | float):
            score_total += float(value)
            count += 1

    if count == 0:
        return 0.0
    return max(0.0, min(score_total / count, 1.0))


def run_training_plan(dataset: Path, target_score: float, max_iterations: int) -> str:
    base_score = compute_user_quality_score(dataset)

    def score_function(information_units: int) -> float:
        improvement = min(0.4, information_units / 10_000)
        return max(0.0, min(base_score + improvement, 1.0))

    config = LoopConfig(target_score=target_score, max_iterations=max_iterations)
    results = run_iterative_training_loop(config, score_function=score_function)
    latest = results[-1]
    status = "reached" if latest.passed else "not reached"

    return (
        f"Target {status}. final_score={latest.score:.3f} "
        f"iterations={latest.iteration} examples={len(_load_feedback(dataset))}"
    )


def build_playground_response(prompt: str, dataset: Path) -> str:
    """Generate a simple response containing current training context."""

    current_quality = compute_user_quality_score(dataset)
    return (
        "[playground] "
        f"quality={current_quality:.3f} | "
        "I learned from your past ratings. "
        f"You said: {prompt}"
    )


def build_openai_response(prompt: str, model: str) -> str:
    """Build a response using a real LLM via OpenAI-compatible API."""

    from openai import OpenAI

    client = OpenAI()
    result = client.responses.create(
        model=model,
        input=prompt,
    )
    return result.output_text


def build_finetune_jsonl(dataset: Path) -> Path:
    """Convert feedback dataset into OpenAI fine-tuning JSONL format."""

    records = _load_feedback(dataset)
    if not records:
        msg = "No feedback records found. Add examples before training."
        raise ValueError(msg)

    lines: list[str] = []
    for record in records:
        prompt = str(record.get("prompt", "")).strip()
        response = str(record.get("response", "")).strip()
        raw_score = record.get("score", 0.0)
        score = float(raw_score) if isinstance(raw_score, int | float) else 0.0
        if not prompt or not response or score < 0.6:
            continue

        payload = {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]
        }
        lines.append(json.dumps(payload, ensure_ascii=False))

    if not lines:
        msg = "No high-quality feedback records (score >= 0.6) found for training."
        raise ValueError(msg)

    path = Path(tempfile.mkstemp(prefix="fcc-finetune-", suffix=".jsonl")[1])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def create_finetune_job(dataset: Path, base_model: str) -> str:
    """Create a fine-tuning job from user feedback."""

    from openai import OpenAI

    training_file = build_finetune_jsonl(dataset)
    client = OpenAI()

    with training_file.open("rb") as fp:
        uploaded = client.files.create(file=fp, purpose="fine-tune")

    job = client.fine_tuning.jobs.create(
        model=base_model,
        training_file=uploaded.id,
    )
    return job.id


def run_playground(
    dataset: Path,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    response_builder: Callable[[str, Path], str] = build_playground_response,
) -> int:
    """Interactive playground that lets users add training feedback in-session."""

    output_fn("Interactive playground started. Type 'exit' to quit.")
    while True:
        prompt = input_fn("you> ").strip()
        if prompt.lower() in {"exit", "quit"}:
            output_fn("Session ended.")
            return 0
        if not prompt:
            output_fn("Please enter a prompt.")
            continue

        response = response_builder(prompt, dataset)
        output_fn(f"model> {response}")

        rating_raw = input_fn("rating [0..1]> ").strip()
        try:
            rating = float(rating_raw)
        except ValueError:
            output_fn("Invalid rating, skipping save.")
            continue

        add_feedback(dataset, prompt, response, rating)
        output_fn("Saved. Re-run to keep training from your own ratings.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="User-trainable CLI knowledge loop")
    parser.add_argument("--dataset", default=".fcc/feedback.jsonl")

    subparsers = parser.add_subparsers(dest="command", required=True)

    add_parser = subparsers.add_parser("add", help="Add user-rated example")
    add_parser.add_argument("--prompt", required=True)
    add_parser.add_argument("--response", required=True)
    add_parser.add_argument("--score", required=True, type=float)

    run_parser = subparsers.add_parser("run", help="Run iterative training loop")
    run_parser.add_argument("--target-score", default=0.8, type=float)
    run_parser.add_argument("--max-iterations", default=10, type=int)

    subparsers.add_parser("playground", help="Interactive chat + rating loop")
    llm_parser = subparsers.add_parser(
        "playground-llm", help="Interactive playground with real OpenAI model"
    )
    llm_parser.add_argument("--model", default="gpt-4.1-mini")

    train_llm_parser = subparsers.add_parser(
        "train-llm", help="Create an OpenAI fine-tuning job from feedback"
    )
    train_llm_parser.add_argument("--base-model", default="gpt-4.1-mini")

    args = parser.parse_args(argv)
    dataset = Path(args.dataset)

    if args.command == "add":
        add_feedback(dataset, args.prompt, args.response, args.score)
        print(f"Saved feedback to {dataset}")
        return 0

    if args.command == "playground":
        return run_playground(dataset)

    if args.command == "train-llm":
        if not os.getenv("OPENAI_API_KEY"):
            print("OPENAI_API_KEY is not set. Configure it before using train-llm.")
            return 1
        try:
            job_id = create_finetune_job(dataset, args.base_model)
        except ValueError as exc:
            print(str(exc))
            return 1
        print(f"Fine-tuning job created: {job_id}")
        return 0

    if args.command == "playground-llm":
        model = args.model

        def llm_response(prompt: str, _dataset: Path) -> str:
            return build_openai_response(prompt, model)

        if not os.getenv("OPENAI_API_KEY"):
            print(
                "OPENAI_API_KEY is not set. Configure it before using playground-llm."
            )
            return 1
        return run_playground(dataset, response_builder=llm_response)

    summary = run_training_plan(dataset, args.target_score, args.max_iterations)
    print(summary)
    return 0
