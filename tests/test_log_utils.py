import os
import subprocess
import sys
from pathlib import Path


def test_log_file_preserves_multilingual_text_in_c_locale(tmp_path):
    log_file = tmp_path / "alignment.log"
    message = 'Failed to align segment ("你好")'
    # Set the locale at interpreter startup and keep console encoding independent.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, whisperx\n"
                "whisperx.setup_logging(log_file=sys.argv[1])\n"
                f"whisperx.get_logger('whisperx.alignment').warning({message!a})"
            ),
            str(log_file),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=dict(
            os.environ,
            LC_ALL="C",
            PYTHONCOERCECLOCALE="0",
            PYTHONUTF8="0",
            PYTHONIOENCODING="utf-8",
        ),
        check=True,
        timeout=10,
    )
    assert message in log_file.read_text(encoding="utf-8")
