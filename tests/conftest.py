"""Optional verification of an existing release archive."""

from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--release-archive", metavar="DIRECTORY",
                     help="Verify every release directory under an existing output archive.")


def pytest_generate_tests(metafunc):
    if "archived_release" not in metafunc.fixturenames:
        return
    option = metafunc.config.getoption("--release-archive")
    if option is None:
        metafunc.parametrize("archived_release", [
            pytest.param(None, marks=pytest.mark.skip(reason="No release archive specified")),
        ])
        return
    root = Path(option)
    if not root.is_dir():
        raise pytest.UsageError("--release-archive must point to an existing directory.")
    folders = [root] if root.name == "releases" else root.rglob("releases")
    releases = sorted(
        release for folder in folders if folder.is_dir()
        for release in folder.iterdir() if release.is_dir()
    )
    if not releases:
        raise pytest.UsageError("No release directories found under --release-archive.")
    metafunc.parametrize("archived_release", releases, ids=[path.relative_to(root).as_posix() for path in releases])
