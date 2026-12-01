from infinicore.lib import _infinicore
from infinicore.tensor import Tensor


def h3_modulation(x, branch, table, indices, mode):
    """Run the NineToothed H3 fused operator."""
    return Tensor(_infinicore.h3_modulation(x._underlying, branch._underlying, table._underlying, indices._underlying, mode))


def h3_modulation_(output, x, branch, table, indices, mode):
    _infinicore.h3_modulation_(output._underlying, x._underlying, branch._underlying, table._underlying, indices._underlying, mode)
    return output
