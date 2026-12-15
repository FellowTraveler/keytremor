from pathlib import Path
import subprocess
import sys

import pytest

from keytremor import cli


def test_help_lists_all_commands(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for name in cli.COMMANDS:
        assert name in out


def test_no_command_prints_help(capsys):
    assert cli.main([]) == 0
    assert "COMMAND" in capsys.readouterr().out


def test_module_entry_point():
    result = subprocess.run(
        [sys.executable, "-m", "keytremor.cli", "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0
    assert "shield" in result.stdout


def test_notice_only_on_capture_commands(capsys):
    from keytremor import notice

    notice.show("play")
    assert "DISCLAIMER.md" in capsys.readouterr().err
    notice.show("eval")
    assert capsys.readouterr().err == ""


def test_data_is_gitignored():
    # data/ may be a symlink to recordings kept elsewhere; git will not look through it
    paths = ["data/x/imu.bin"] if not Path("data").is_symlink() else ["data"]
    for p in paths:
        assert subprocess.run(["git", "check-ignore", "-q", p]).returncode == 0
