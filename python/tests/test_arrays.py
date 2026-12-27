"""numpy arrays whose data is not aligned or not contiguous are refused, not read."""
import numpy as np
import pytest

import cjc_locke


def misaligned():
    return np.frombuffer(b"\0" + np.arange(3.0).tobytes(), "u1")[1:].view("f8")


@pytest.mark.parametrize("column", [
    misaligned(),
    np.zeros(3, "u1,f8")["f1"],
    np.arange(6.0)[::2],
])
def test_refused(column):
    with pytest.raises(ValueError, match="not contiguous"):
        cjc_locke.validate({"c": column})


def test_a_copy_is_accepted():
    # numpy aligns what it allocates.
    assert cjc_locke.validate({"c": misaligned().copy()}).n_rows == 3
