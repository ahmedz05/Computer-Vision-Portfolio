import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from download_met_egyptian_exhibits import assign_object_splits


def test_met_object_split_is_reproducible_and_keeps_each_object_whole():
    records = [{"object_id": str(index), "query_images": ["q.jpg"]} for index in range(20)]
    first = assign_object_splits(records, seed=17)
    second = assign_object_splits(records, seed=17)

    assert [(r["object_id"], r["split"]) for r in first] == [
        (r["object_id"], r["split"]) for r in second
    ]
    assert {record["split"] for record in first} == {"train", "val", "test"}
    assert len({record["object_id"] for record in first}) == 20


def test_met_split_requires_enough_objects():
    with pytest.raises(ValueError, match="at least 6"):
        assign_object_splits([{"object_id": "1"}] * 5)
