import pytest, torch
from avmsbench.config import EnvConfig
from avmsbench.world import World


@pytest.fixture(scope="session")
def world():
    return World(EnvConfig(), "cuda" if torch.cuda.is_available() else "cpu")
