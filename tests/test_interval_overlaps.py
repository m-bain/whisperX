import pytest

from whisperx.diarize import IntervalTree


@pytest.mark.parametrize(
    "start,end,expected",
    [
        (4.0, 5.0, [("outer", 1.0), ("second", 0.5)]),
        (5.0, 6.0, [("outer", 1.0), ("second", 1.0), ("third", 1.0)]),
        (10.0, 11.0, []),
        (12.0, 13.0, [("last", 1.0)]),
        (12.5, 12.5, []),
    ],
)
def test_overlaps_include_nested_turns_in_start_order(start, end, expected):
    tree = IntervalTree([
        (12.0, 13.0, "last"),
        (0.0, 10.0, "outer"),
        (1.0, 2.0, "first"),
        (4.5, 6.0, "second"),
        (5.0, 7.0, "third"),
    ])
    assert tree.query(start, end) == expected
