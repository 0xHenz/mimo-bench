"""Tests for the CLI module."""

import pytest
from unittest.mock import patch

from mimo_bench.cli import main


class TestCLI:
    def test_version(self, capsys):
        with pytest.raises(SystemExit) as exc_info:
            with patch("sys.argv", ["mimo-bench", "--version"]):
                main()
        assert exc_info.value.code == 0

    def test_no_command(self):
        with pytest.raises(SystemExit):
            with patch("sys.argv", ["mimo-bench"]):
                main()
