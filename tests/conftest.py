import pytest


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path, monkeypatch):
    """Run every test from a temp directory, so anything a test writes by
    relative path (a database directory, a stray file) can't land in the repo."""
    monkeypatch.chdir(tmp_path)
