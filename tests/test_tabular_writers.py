from io import StringIO

from whisperx.utils import WriteAudacity, WriteTSV


def test_multiline_segments_stay_on_one_row():
    result = {
        "segments": [
            {"start": 0.25, "end": 1.5, "text": " one\r\ntwo\tthree\nfour\rfive ", "speaker": "A"},
            {"start": 1.5, "end": 2.0, "text": "normal  spacing"},
        ]
    }
    tsv = StringIO()
    WriteTSV(".").write_result(result, tsv, {})
    assert tsv.getvalue().splitlines() == [
        "start\tend\ttext",
        "250\t1500\tone two three four five",
        "1500\t2000\tnormal  spacing",
    ]

    labels = StringIO()
    WriteAudacity(".").write_result(result, labels, {})
    assert labels.getvalue().splitlines() == [
        "0.25\t1.5\t[[A]]one two three four five",
        "1.5\t2.0\tnormal  spacing",
    ]
