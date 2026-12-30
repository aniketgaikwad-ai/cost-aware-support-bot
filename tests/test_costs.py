from app.costs import CostEntry, estimate_tokens, summarize


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 41) == 11


def test_cost_computation():
    entry = CostEntry.compute(
        route="small", model="m", input_tokens=1000, output_tokens=500,
        input_price_per_1k=0.001, output_price_per_1k=0.002,
        usage_source="provider",
    )
    assert entry.cost_usd == 0.002  # 0.001 + 0.001


def test_summary_comparison_uses_logged_tokens():
    entries = [
        CostEntry.compute(
            route="cache", model="faq-cache", input_tokens=100, output_tokens=50,
            input_price_per_1k=0, output_price_per_1k=0, usage_source="estimated",
        ),
        CostEntry.compute(
            route="small", model="s", input_tokens=100, output_tokens=50,
            input_price_per_1k=0.001, output_price_per_1k=0.002,
            usage_source="provider",
        ),
    ]
    summary = summarize(entries, large_in=0.01, large_out=0.02)
    # actual: 0 + (0.0001 + 0.0001) = 0.0002
    assert summary["total_cost_usd"] == 0.0002
    # always-large: 2 * (0.001 + 0.001) = 0.004
    assert summary["comparison"]["always_large_model_cost_usd"] == 0.004
    assert summary["comparison"]["estimated_savings_pct"] == 95.0
    assert summary["by_route"]["cache"]["messages"] == 1
    assert summary["by_route"]["small"]["messages"] == 1


def test_empty_summary():
    summary = summarize([], large_in=0.01, large_out=0.02)
    assert summary["messages"] == 0
    assert summary["comparison"]["estimated_savings_pct"] == 0.0
