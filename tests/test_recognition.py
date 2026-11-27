from rbi.recognize import score


def test_malformed_answers_are_not_silently_dropped_or_substring_matched():
    result = score(
        [
            {"prediction": "pickup", "target": "pickup"},
            {"prediction": "not pickup", "target": "pickup"},
            {"prediction": "", "target": "throw"},
        ]
    )
    assert result == {"count": 3, "correct": 1, "accuracy": 1 / 3}
