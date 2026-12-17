import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU (CI runs on CPU)")
def test_torch_cuda():
    assert torch.zeros(1, device="cuda").item() == 0.0
