"""Real subprocess regressions for captured Modal CLI output; no mocks."""

import os
import sys

from mlflow_modal.deployment import _run_modal_cli


def test_captured_cli_preserves_unicode_in_both_streams():
    result = _run_modal_cli(
        [sys.executable, "-c", "import sys; print('\u2713 deployed'); print('\u03bb stderr', file=sys.stderr)"]
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "\u2713 deployed\n"
    assert result.stderr == "\u03bb stderr\n"


def test_cli_keeps_working_directory_exit_status_and_parent_environment(tmp_path):
    before = dict(os.environ)
    result = _run_modal_cli(
        [sys.executable, "-c", "import os, sys; print(os.getcwd()); sys.exit(7)"], cwd=str(tmp_path)
    )
    assert result.returncode == 7
    assert result.stdout.strip() == str(tmp_path)
    assert dict(os.environ) == before
