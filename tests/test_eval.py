import math

from waeq.eval import token_speeds


def test_the_rate_is_taken_over_the_tokens_after_the_first():
    # The first token takes 2 s for the prompt; the next four take 0.5 s each: 2 a second.
    speeds = token_speeds([2.0, 2.5, 3.0, 3.5, 4.0], started=0.0)
    assert speeds == {
        "tokens": 5,
        "first_token_sec": 2.0,
        "steady_tokens_per_sec": 2.0,
        "median_token_ms": 500.0,
    }


def test_a_lone_token_has_a_latency_and_no_rate():
    speeds = token_speeds([1.5], started=1.0)
    assert speeds["tokens"] == 1
    assert speeds["first_token_sec"] == 0.5
    assert math.isnan(speeds["steady_tokens_per_sec"])
    assert math.isnan(speeds["median_token_ms"])


def test_no_token_has_no_latency():
    speeds = token_speeds([], started=0.0)
    assert speeds["tokens"] == 0
    assert math.isnan(speeds["first_token_sec"])
