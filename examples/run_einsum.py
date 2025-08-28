import time
import math
import torch
import orion
import orion.nn as on

orion.set_log_level('DEBUG')

class TensorContraction(on.Module):
    def __init__(self):
        super().__init__()
        self.contraction1 = on.Einsum("ijk,ijk->ijk")

    def forward(self, x, y): 
        return self.contraction1(x, y)

# Set seed for reproducibility
torch.manual_seed(42)

# Initialize the Orion scheme, model, and data
scheme = orion.init_scheme("../configs/lola.yml")
net = TensorContraction()

inp1 = torch.randn(2, 4, 8)
inp2 = torch.randn(2, 4, 8)

# Run cleartext inference
net.eval()
out_clear = net(inp1, inp2)


# Prepare for FHE inference. 
orion.fit(net, [inp1, inp2])
input_level = orion.compile(net)

# Encode and encrypt the input vector 
vec_ptxt = orion.encode(inp1, input_level)
vec_ctxt = orion.encrypt(vec_ptxt)
vec_ptxt2 = orion.encode(inp2, input_level)
vec_ctxt2 = orion.encrypt(vec_ptxt2)
net.he()  # Switch to FHE mode

# Run FHE inference
print("\nStarting FHE inference", flush=True)
start = time.time()
out_ctxt = net(vec_ctxt, vec_ctxt2)
end = time.time()

# Get the FHE results and decrypt + decode.
out_ptxt = out_ctxt.decrypt()
out_fhe = out_ptxt.decode()

# Compare the cleartext and FHE results.
print()
print('input1:', inp1)
print('input2:', inp2)
print('clear_out:', out_clear)
print('fhe_out:', out_fhe)
print('L2 norm:', torch.norm(out_clear - out_fhe))