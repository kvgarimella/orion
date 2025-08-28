import math
import torch
import opt_einsum

from .module import Module, timer
from .linear import Linear

""" 
See https://github.com/baahl-nyu/einhops/tree/main for the original implementation.
"""

class Einsum(Module):
    def __init__(self, equation, mask_output=False):
        super().__init__()
        self.equation = equation
        self.mask_output = mask_output
        self.set_depth(1)

    def extra_repr(self):
        return super().extra_repr() + f", einsum({self.equation})"
    
    def _next_po2(self, x):
        return 2**math.ceil(math.log2(x))
    
    def _mult_depth(self, i_dims):
        return math.ceil(math.log2(len(i_dims)))
    
    def _validate_expression(self, shapes):
        if "..." in self.equation:
            raise ValueError("Ellipsis (...) is not supported in einsum expressions.")
        
        if "->" not in self.equation:
            raise ValueError("Equation must contain '->'.")
        
        _ = opt_einsum.contract(self.equation, *[torch.empty(shape) for shape in shapes])
    
    def _parse_dims(self, shapes):
        input_subs, o_dims, _ = opt_einsum.parser.parse_einsum_input((self.equation, *[torch.empty(shape) for shape in shapes]))
        i_dims = input_subs.strip().split(",")

        seen = set()
        r_dims = "".join(
            d for d in "".join(i_dims)
            if d not in o_dims and not (d in seen or seen.add(d))
        )
        return i_dims, o_dims, r_dims
    
    def compile(self):
        self._validate_expression(self.fhe_input_shape)
        i_dims, o_dims, r_dims = self._parse_dims(self.fhe_input_shape)
        broadcasted_dims = r_dims + o_dims

        self.set_depth(self.depth + self._mult_depth(i_dims))

        if self.mask_output:
            self.set_depth(self.depth + 1)

    @timer
    def forward(self, *args):
        if self.he_mode:
            return sum([arg_ for arg_ in args])
        return sum([arg_ for arg_ in args])
