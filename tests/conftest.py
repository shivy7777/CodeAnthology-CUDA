import pytest


def pytest_addoption(parser):
    parser.addoption("--require-cuda", action="store_true",
                     help="Fail instead of skipping when CUDA is unavailable")


@pytest.fixture(scope="session")
def cuda(request):
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA device detected")
        cp.asarray([1.0]).sum().item()
        cp.cuda.Stream.null.synchronize()
    except Exception as exc:
        message = f"Real CUDA execution unavailable: {exc}"
        if request.config.getoption("--require-cuda"):
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    return cp
