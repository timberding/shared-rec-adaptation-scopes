"""Target-routed LoRA over a frozen SASRec, using the original Additive Time forward."""
import copy
import math

import torch
from torch import nn
from torch.nn.utils import parametrize


class LowRankWeight(nn.Module):
    def __init__(self, weight, rank, alpha):
        super().__init__()
        rows, cols = weight.shape
        self.down = nn.Parameter(weight.new_empty(rank, cols))
        self.up = nn.Parameter(weight.new_zeros(rows, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, weight):
        with torch.autocast(weight.device.type, enabled=False):
            return weight + (self.up @ self.down) * self.scale


def routed_model(additive, plan):
    # Only the target route sees the parametrizations. The deployed update contains
    # the factors and time projection; its reference weights come from the shared Base.
    encoder = copy.deepcopy(additive.base.encoder)
    additive.target.encoder = encoder
    for layer in encoder.transformer.layers:
        for module, key in ((layer.self_attn, "in_proj_weight"), (layer.self_attn.out_proj, "weight"),
                            (layer.linear1, "weight"), (layer.linear2, "weight")):
            delta = LowRankWeight(getattr(module, key), plan["rank"], plan["alpha"])
            parametrize.register_parametrization(module, key, delta)
    state = update_state(additive)
    assert len(state) == 20 and sum(p.numel() for p in state.values()) == plan["trainable_parameters"]
    assert all(not p.requires_grad for p in additive.base.parameters())
    return additive


def update_state(model):
    return {k:p.detach().cpu().clone() for k,p in model.named_parameters() if p.requires_grad}


def load_update(model, state):
    trainable = {k:p for k,p in model.named_parameters() if p.requires_grad}
    assert trainable.keys() == state.keys()
    with torch.no_grad():
        for k,p in trainable.items():
            assert state[k].shape == p.shape and torch.isfinite(state[k]).all()
            p.copy_(state[k])
