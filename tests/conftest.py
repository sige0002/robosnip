import shutil

import pytest
import requests

from robosnip.demo import fixture


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("recording")
    fixture(path)
    return path


@pytest.fixture()
def clone(tmp_path, dataset):
    return shutil.copytree(dataset, tmp_path / "copy")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("unit tests must not use the network")

    monkeypatch.setattr(requests.Session, "get", unexpected)
