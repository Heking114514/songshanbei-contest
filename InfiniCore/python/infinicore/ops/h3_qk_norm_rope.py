from infinicore.lib import _infinicore
from infinicore.tensor import Tensor


def h3_qk_norm_rope(q, k, q_weight, k_weight, cache, positions, q_epsilon, k_epsilon):
    """Run the NineToothed H3 fused operator."""
    return tuple(Tensor(value) for value in _infinicore.h3_qk_norm_rope(q._underlying, k._underlying, q_weight._underlying, k_weight._underlying, cache._underlying, positions._underlying, q_epsilon, k_epsilon))


def h3_qk_norm_rope_(q_out, k_out, q, k, q_weight, k_weight, cache, positions, q_epsilon, k_epsilon):
    _infinicore.h3_qk_norm_rope_(q_out._underlying, k_out._underlying, q._underlying, k._underlying, q_weight._underlying, k_weight._underlying, cache._underlying, positions._underlying, q_epsilon, k_epsilon)
    return q_out, k_out
