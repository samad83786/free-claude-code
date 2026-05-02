from providers.common.knowledge_loop import (
    LoopConfig,
    run_iterative_training_loop,
    summarize_outcome,
)


def test_iterative_loop_stops_when_target_reached() -> None:
    config = LoopConfig(target_score=0.5, max_iterations=20)

    results = run_iterative_training_loop(config)

    assert results
    assert results[-1].passed is True
    assert results[-1].score >= config.target_score
    assert len(results) < config.max_iterations


def test_iterative_loop_respects_max_iterations_when_unreachable() -> None:
    config = LoopConfig(target_score=1.0, max_iterations=3)

    results = run_iterative_training_loop(config)

    assert len(results) == 3
    assert results[-1].passed is False


def test_summary_messages_for_pass_and_fail() -> None:
    pass_results = run_iterative_training_loop(
        LoopConfig(target_score=0.2, max_iterations=2)
    )
    fail_results = run_iterative_training_loop(
        LoopConfig(target_score=1.0, max_iterations=2)
    )

    pass_summary = summarize_outcome(pass_results)
    fail_summary = summarize_outcome(fail_results)

    assert pass_summary.startswith("Target reached")
    assert fail_summary.startswith("Target not reached")
