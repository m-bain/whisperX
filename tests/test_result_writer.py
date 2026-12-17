import pytest

from whisperx.utils import get_writer


@pytest.mark.parametrize("other", ["B/clip.wav", "A/clip.mp3"])
def test_writer_preserves_first_transcript_on_collision(tmp_path, other):
    writer = get_writer("txt", str(tmp_path))
    writer({"segments": [{"text": "first"}]}, "A/clip.wav", {})

    with pytest.raises(FileExistsError, match="clip.txt"):
        writer({"segments": [{"text": "second"}]}, other, {})

    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == "first\n"


def test_writer_can_update_same_input(tmp_path):
    writer = get_writer("txt", str(tmp_path))
    writer({"segments": [{"text": "first"}]}, "clip.wav", {})
    writer({"segments": [{"text": "updated"}]}, "./clip.wav", {})

    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == "updated\n"
