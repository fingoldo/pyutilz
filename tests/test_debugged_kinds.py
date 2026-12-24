"""``debugged`` refuses the functions whose errors it cannot see."""

import pytest

from pyutilz.dev.logginglib import debugged


async def _coroutine():
    return 1


def _generator():
    yield 1


@pytest.mark.parametrize("func", [_coroutine, _generator])
def test_a_function_that_only_creates_an_object_when_called_is_refused(func):
    with pytest.raises(TypeError, match="debugged cannot wrap"):
        debugged()(func)
