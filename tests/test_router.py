from app.router import complexity_score, decide, is_sensitive

KW = dict(
    min_similarity=0.25,
    faq_cache_similarity=0.82,
    complexity_threshold=0.45,
    low_confidence=0.45,
)


def test_simple_confident_question_goes_small():
    d = decide("How long is the trial?", top_similarity=0.9, faq_similarity=0.1, **KW)
    assert d.route == "small"


def test_faq_match_goes_cache():
    d = decide("How do I reset my password?", top_similarity=0.9, faq_similarity=0.95, **KW)
    assert d.route == "cache"


def test_complex_question_goes_large():
    msg = (
        "Why do my webhook deliveries fail with a signature error after I "
        "rotate the secret, and how do I troubleshoot the integration step by step?"
    )
    d = decide(msg, top_similarity=0.9, faq_similarity=0.1, **KW)
    assert d.route == "large"
    assert d.complexity >= 0.45


def test_low_confidence_goes_large():
    d = decide("Tell me about seats", top_similarity=0.30, faq_similarity=0.1, **KW)
    assert d.route == "large"


def test_uncovered_question_escalates():
    d = decide("Do you sell office chairs?", top_similarity=0.05, faq_similarity=0.1, **KW)
    assert d.route == "handoff"


def test_sensitive_case_escalates_even_with_good_match():
    d = decide(
        "I want to talk to a human agent about a chargeback",
        top_similarity=0.95, faq_similarity=0.95, **KW,
    )
    assert d.route == "handoff"
    assert is_sensitive("my account was hacked")


def test_complexity_score_bounds():
    assert 0.0 <= complexity_score("Hi") <= 1.0
    assert complexity_score("why why why error webhook api " * 10) <= 1.0
