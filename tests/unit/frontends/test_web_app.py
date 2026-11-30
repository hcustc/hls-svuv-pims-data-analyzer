"""Run the static web client's behavior tests alongside the frontend pytest suite."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_web_app():
    node = shutil.which("node")
    if node is None:
        pytest.skip("static web client tests require Node.js")
    subprocess.run([node, "--test", Path(__file__).with_name("web_app.test.cjs")], check=True)
