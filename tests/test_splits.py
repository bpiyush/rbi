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
