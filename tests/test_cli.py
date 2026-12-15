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
    result = subprocess.run(["git", "check-ignore", "-q", "data/x/imu.bin"])
    assert result.returncode == 0
