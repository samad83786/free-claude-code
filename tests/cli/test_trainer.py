from pathlib import Path

from cli import trainer
from cli.trainer import (
    add_feedback,
    build_finetune_jsonl,
    compute_user_quality_score,
    run_playground,
    run_training_plan,
)


def test_add_feedback_and_score(tmp_path: Path) -> None:
    dataset = tmp_path / "feedback.jsonl"

    add_feedback(dataset, "p1", "r1", 0.2)
    add_feedback(dataset, "p2", "r2", 0.8)

    score = compute_user_quality_score(dataset)

    assert score == 0.5


def test_feedback_score_is_bounded(tmp_path: Path) -> None:
    dataset = tmp_path / "feedback.jsonl"

    add_feedback(dataset, "p1", "r1", 3.0)
    add_feedback(dataset, "p2", "r2", -2.0)

    score = compute_user_quality_score(dataset)

    assert score == 0.5


def test_build_finetune_jsonl_filters_low_score(tmp_path: Path) -> None:
    dataset = tmp_path / "feedback.jsonl"
    add_feedback(dataset, "useful", "answer", 0.9)
    add_feedback(dataset, "bad", "ignore", 0.2)

    output_path = build_finetune_jsonl(dataset)
    content = output_path.read_text(encoding="utf-8")

    assert "useful" in content
    assert "bad" not in content


def test_run_training_plan_reports_status(tmp_path: Path) -> None:
    dataset = tmp_path / "feedback.jsonl"
    add_feedback(dataset, "prompt", "response", 0.7)

    summary = run_training_plan(dataset, target_score=0.9, max_iterations=5)

    assert "final_score=" in summary
    assert "iterations=" in summary
    assert "examples=1" in summary


def test_playground_saves_rating_and_exits(tmp_path: Path) -> None:
    dataset = tmp_path / "feedback.jsonl"
    answers = iter(["hello", "0.9", "exit"])
    outputs: list[str] = []

    def fake_input(_prompt: str) -> str:
        return next(answers)

    def fake_output(message: str) -> None:
        outputs.append(message)

    code = run_playground(dataset, input_fn=fake_input, output_fn=fake_output)

    assert code == 0
    assert any(message.startswith("model>") for message in outputs)
    assert compute_user_quality_score(dataset) == 0.9


def test_playground_llm_requires_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    code = trainer.main(
        [
            "--dataset",
            str(tmp_path / "feedback.jsonl"),
            "playground-llm",
            "--model",
            "gpt-4.1-mini",
        ]
    )

    assert code == 1


def test_train_llm_requires_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    code = trainer.main(["--dataset", str(tmp_path / "feedback.jsonl"), "train-llm"])

    assert code == 1
