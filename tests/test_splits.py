import csv

from rbi.common import ROOT


def ids(name):
    return {
        row["video_id"] if "video_id" in row else row["id"] + "_rgb"
        for row in csv.DictReader((ROOT / "configs/splits" / name).open())
    }


def test_ntu525_has_no_training_video_overlap():
    train = ids("ntu-train14k.csv")
    test = ids("ntu-johansson-test-525.csv")
    assert len(train) == 14082
    assert len(test) == 525
    assert not train & test


def test_novel_action_protocol_uses_7k():
    train = ids("ntu-train7k.csv")
    test = ids("ntu-johansson-test_novel_actions-250.csv")

    def actions(names):
        return {n.split("A")[-1][:3] for n in names}

    assert not actions(train) & actions(test)


def test_combined_evaluation_preserves_ntu_labels_and_utd_samples():
    from collections import Counter

    folder = ROOT / "configs/splits"
    with (folder / "johanssonbench-eval.csv").open() as f:
        combined = list(csv.DictReader(f))
    assert Counter(row["split"] for row in combined) == {
        "val_525": 525,
        "val_novel_actions_250": 250,
        "val_861": 861,
    }
    assert len({row["id"] for row in combined}) == 1636
    assert all(row["id"] == row["sample_uid"].replace("/", "__") for row in combined)
    for split, filename in [
        ("val_525", "ntu-johansson-test-525.csv"),
        ("val_novel_actions_250", "ntu-johansson-test_novel_actions-250.csv"),
    ]:
        with (folder / filename).open() as f:
            original = list(csv.DictReader(f))
        actual = [
            (row["sample_uid"].split("/")[-1], row["action"], row["action_id"], row["dataset"])
            for row in combined
            if row["split"] == split
        ]
        assert actual == [(r["id"], r["action"], r["action_id"], r["dataset"]) for r in original]
