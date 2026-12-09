import numpy as np
import pytest
from aion.streamx.pico_container import quantize_scaled

@pytest.mark.parametrize("mode", ("row", "matrix", "group"))
@pytest.mark.parametrize("bits", (3, 4, 8))
def test_int_quantization_preserves_zero_rows_and_positive_scales(mode, bits):
    tiny = np.array([[0.0, 0.0, 0.0], [1e-10, -2e-10, 0.0]], dtype=np.float32)
    with np.errstate(all="raise"):
        q, scales = quantize_scaled(tiny, bits, mode=mode)
    assert np.isfinite(scales).all() and (scales > 0).all()
    assert not q.any()
