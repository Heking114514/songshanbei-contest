from infinicore.lib import _infinicore
from infinicore.tensor import Tensor


def h3_rms_modulation(x, branch, weight, table, indices, mode, epsilon, block_size=0):
    """Run the NineToothed H3 fused operator."""
    return tuple(Tensor(value) for value in _infinicore.h3_rms_modulation(x._underlying, branch._underlying, weight._underlying, table._underlying, indices._underlying, mode, epsilon, block_size))


def h3_rms_modulation_(output, residual, x, branch, weight, table, indices, mode, epsilon, block_size=0):
    _infinicore.h3_rms_modulation_(output._underlying, residual._underlying, x._underlying, branch._underlying, weight._underlying, table._underlying, indices._underlying, mode, epsilon, block_size)
    return output, residual
