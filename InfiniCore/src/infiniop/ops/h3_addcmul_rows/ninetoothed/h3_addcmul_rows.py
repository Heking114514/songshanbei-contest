"""NineToothed replacement for the enabled baseline row-strided addcmul.

One program covers 1024 adjacent columns of one row. Host metadata has
collapsed only genuinely consecutive leading dimensions; zero row strides
retain broadcasting. The BF16 output is stored before any following add.
"""
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


def arrangement(x, t1, t2, value, output):
    def rows(tensor):
        result = tensor.tile((1, 1024))
        result.dtype = result.dtype.squeeze(0)
        return result
    return rows(x), rows(t1), rows(t2), value, rows(output)


def application(x, t1, t2, value, output):
    output = x.to(ntl.float32) + value.to(ntl.float32) * t1.to(ntl.float32) * t2.to(ntl.float32)  # noqa: F841


def premake(dtype=None):
    x, t1, t2, output = (Tensor(2, dtype=dtype) for _ in range(4))
    value = Tensor(0, dtype=ninetoothed.float32)
    return arrangement, application, (x, t1, t2, value, output)
