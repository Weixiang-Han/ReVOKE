"""UCRA LoRA components for ReVOKE.

This module implements the User-Conditioned Rank-Gated Adapter (UCRA).
It keeps LoRA parameters shared across users and binds user-specific service
access to revocable user state vectors. If a state is unavailable at inference
time, the UCRA gate is set to zero and the LoRA branch is disabled.

Compatibility aliases for the previous Keyed-LoRA names are provided at the end
of this file so existing training and evaluation scripts keep the same behavior.
"""

import json
import os
import inspect
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

try:
    from peft.tuners.lora import Linear as LoraLinear
except ImportError:
    try:
        from peft.tuners.lora.layer import Linear as LoraLinear
    except ImportError:
        LoraLinear = None


class UCRAStateStore:
    """External store for revocable UCRA user states."""

    def __init__(self, state_dim: int = 64, device: str = "cuda", key_dim: Optional[int] = None):
        if key_dim is not None:
            state_dim = key_dim
        self.state_dim = int(state_dim)
        self.key_dim = self.state_dim
        self.device = device
        self._states: Dict[str, torch.Tensor] = {}
        self._keys = self._states

    def generate_state(self, user_id: str) -> torch.Tensor:
        user_id = str(user_id)
        if user_id not in self._states:
            state = torch.randn(self.state_dim, device=self.device)
            state.requires_grad_(False)
            self._states[user_id] = state
        return self._states[user_id]

    def get_state(self, user_id: Optional[str]) -> Optional[torch.Tensor]:
        if user_id is None:
            return None
        return self._states.get(str(user_id), None)

    def delete_state(self, user_id: str) -> bool:
        user_id = str(user_id)
        existed = user_id in self._states
        self._states.pop(user_id, None)
        return existed

    def save_states(self, filepath: str) -> None:
        state_dict = {user_id: state.detach().cpu().tolist() for user_id, state in self._states.items()}
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(state_dict, f)
        print(f"[UCRA] Saved {len(state_dict)} user states to: {filepath}")

    def load_states(self, filepath: str) -> None:
        if not os.path.exists(filepath):
            print(f"[UCRA] State file not found: {filepath}")
            return
        with open(filepath, "r", encoding="utf-8") as f:
            state_dict = json.load(f)
        for user_id, values in state_dict.items():
            state = torch.tensor(values, device=self.device)
            state.requires_grad_(False)
            self._states[str(user_id)] = state
        print(f"[UCRA] Loaded {len(state_dict)} user states")

    def generate_key(self, user_id: str) -> torch.Tensor:
        return self.generate_state(user_id)

    def get_key(self, user_id: Optional[str]) -> Optional[torch.Tensor]:
        return self.get_state(user_id)

    def delete_key(self, user_id: str) -> bool:
        return self.delete_state(user_id)

    def save_keys(self, filepath: str) -> None:
        self.save_states(filepath)

    def load_keys(self, filepath: str) -> None:
        self.load_states(filepath)


class UCRAGateNetwork(nn.Module):
    """Shared mapping from UCRA user states to rank-gating vectors."""

    def __init__(self, state_dim: int, rank: int, device: str = "cuda", key_dim: Optional[int] = None):
        super().__init__()
        if key_dim is not None:
            state_dim = key_dim
        self.state_dim = int(state_dim)
        self.key_dim = self.state_dim
        self.rank = int(rank)
        self.device = device
        self.linear = nn.Linear(self.state_dim, self.rank, bias=True)
        nn.init.zeros_(self.linear.bias)
        nn.init.normal_(self.linear.weight, std=0.01)
        self.activation = nn.Sigmoid()
        self.act = self.activation
        self.register_buffer("scaling_factor", torch.ones(self.rank, dtype=torch.float32, device=device))
        self.to(device)
        for param in self.parameters():
            param.requires_grad = True

    def set_scaling_factor(self, scaling_vector: torch.Tensor) -> None:
        if scaling_vector.shape[0] != self.rank:
            raise ValueError(f"Scaling shape mismatch: expected {self.rank}, got {scaling_vector.shape[0]}")
        self.scaling_factor.copy_(scaling_vector.to(self.device).to(torch.float32))
        print(f"[UCRA] Loaded gate scaling vector with mean magnitude {self.scaling_factor.abs().mean():.4f}")

    def forward(self, user_state: torch.Tensor) -> torch.Tensor:
        gate = self.activation(self.linear(user_state))
        return gate / (self.scaling_factor + 1e-8)


class UCRAGatedLoraLinear(LoraLinear):
    """LoRA linear layer with UCRA rank-wise gating."""

    def __init__(self, base_layer, adapter_name, r, lora_alpha=16, lora_dropout=0.1, init_lora_weights=True, **kwargs):
        if 'config' in inspect.signature(LoraLinear.__init__).parameters:
            from peft import LoraConfig
            config = LoraConfig(r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                init_lora_weights=init_lora_weights)
            super().__init__(base_layer, adapter_name, config=config, r=r,
                             lora_alpha=lora_alpha, **kwargs)
        else:
            super().__init__(base_layer, adapter_name, r, lora_alpha=lora_alpha,
                             lora_dropout=lora_dropout, init_lora_weights=init_lora_weights, **kwargs)
        self.ucra_gate = None
        self.shared_gate = None
        self.current_user_state = None
        self.current_user_key = None

    def _current_state(self) -> Optional[torch.Tensor]:
        return self.current_user_state if self.current_user_state is not None else self.current_user_key

    def _gate_network(self):
        return self.ucra_gate if self.ucra_gate is not None else self.shared_gate

    def forward(self, x: torch.Tensor, *args, **kwargs):
        result = self.base_layer(x, *args, **kwargs)
        if self.disable_adapters:
            return result

        adapter_name = self.active_adapter[0] if isinstance(self.active_adapter, list) else self.active_adapter
        if adapter_name not in self.lora_A or adapter_name not in self.lora_B:
            return result

        lora_A = self.lora_A[adapter_name]
        lora_B = self.lora_B[adapter_name]
        dropout = self.lora_dropout[adapter_name] if adapter_name in self.lora_dropout else None
        scaling = self.scaling[adapter_name] if isinstance(self.scaling, dict) else self.scaling

        x_dropout = dropout(x) if dropout is not None else x
        lora_hidden = lora_A(x_dropout)

        gate_network = self._gate_network()
        if gate_network is not None:
            user_state = self._current_state()
            if user_state is not None:
                gate_input = user_state
                if hasattr(gate_network, "linear") and hasattr(gate_network.linear, "weight"):
                    gate_input = gate_input.to(device=gate_network.linear.weight.device, dtype=gate_network.linear.weight.dtype)
                gate = gate_network(gate_input).to(device=lora_hidden.device, dtype=lora_hidden.dtype)
                if gate.dim() == 1:
                    gate = gate.unsqueeze(0).expand(lora_hidden.shape[0], -1)
                elif gate.dim() == 2:
                    if gate.shape[0] == 1:
                        gate = gate.expand(lora_hidden.shape[0], -1)
                    elif gate.shape[0] != lora_hidden.shape[0]:
                        gate = gate[0:1].expand(lora_hidden.shape[0], -1)
            else:
                rank = lora_hidden.shape[-1]
                batch_size = lora_hidden.shape[0]
                if self.training:
                    gate = torch.ones(batch_size, rank, device=lora_hidden.device, dtype=lora_hidden.dtype) * 1e-6
                else:
                    gate = torch.zeros(batch_size, rank, device=lora_hidden.device, dtype=lora_hidden.dtype)

            if lora_hidden.dim() == 3:
                gate = gate.unsqueeze(1)
            elif lora_hidden.dim() > 3:
                view_shape = [gate.shape[0]] + [1] * (lora_hidden.dim() - 2) + [gate.shape[-1]]
                gate = gate.view(*view_shape)
            lora_hidden = lora_hidden * gate

        lora_output = lora_B(lora_hidden)
        return result + lora_output * scaling


def _infer_lora_rank(peft_model, default_rank: int = 8) -> int:
    if hasattr(peft_model, "peft_config") and "default" in peft_model.peft_config:
        return int(peft_model.peft_config["default"].r)
    for _, module in peft_model.named_modules():
        if isinstance(module, LoraLinear):
            rank = getattr(module, "r", default_rank)
            if isinstance(rank, dict):
                return int(next(iter(rank.values())))
            return int(rank)
    return int(default_rank)


def _infer_model_dtype(model) -> torch.dtype:
    for param in model.parameters():
        if param.dtype in (torch.bfloat16, torch.float16, torch.float32):
            return param.dtype
    return torch.float32


def inject_ucra_lora(peft_model, state_dim: int = 64, device: str = "cuda", key_dim: Optional[int] = None):
    """Replace PEFT LoRA linear layers with UCRA-gated LoRA layers."""
    if key_dim is not None:
        state_dim = key_dim
    if LoraLinear is None:
        raise ImportError("PEFT LoraLinear is unavailable. Please check the PEFT installation.")

    lora_rank = _infer_lora_rank(peft_model)
    model_dtype = _infer_model_dtype(peft_model)
    ucra_gate = UCRAGateNetwork(state_dim, lora_rank, device).to(dtype=model_dtype)
    peft_model.ucra_gate = ucra_gate
    peft_model.shared_gate = ucra_gate

    replaced_layers = 0
    for name, module in list(peft_model.named_modules()):
        if isinstance(module, LoraLinear) and not isinstance(module, UCRAGatedLoraLinear):
            target_device = next(module.parameters()).device
            adapter_name = "default"
            if hasattr(module, "active_adapter"):
                adapter_name = module.active_adapter[0] if isinstance(module.active_adapter, list) else module.active_adapter
                adapter_name = adapter_name or "default"

            alpha = getattr(module, "lora_alpha", 16)
            if isinstance(alpha, dict):
                alpha = alpha.get(adapter_name, 16)
            rank = getattr(module, "r", lora_rank)
            if isinstance(rank, dict):
                rank = rank.get(adapter_name, lora_rank)
            rank = int(rank if isinstance(rank, int) else lora_rank)

            dropout_p = 0.1
            if hasattr(module, "lora_dropout") and isinstance(module.lora_dropout, dict):
                dropout_layer = module.lora_dropout.get(adapter_name, None)
                dropout_p = getattr(dropout_layer, "p", dropout_p)

            new_layer = UCRAGatedLoraLinear(
                base_layer=module.base_layer,
                adapter_name=adapter_name,
                r=rank,
                lora_alpha=alpha,
                lora_dropout=dropout_p,
                init_lora_weights=False,
            )
            try:
                new_layer.load_state_dict(module.state_dict(), strict=False)
            except Exception as exc:
                print(f"[UCRA] Could not copy state for layer {name}: {exc}. Using current initialization.")
            new_layer.to(target_device)
            new_layer.ucra_gate = ucra_gate
            new_layer.shared_gate = ucra_gate

            parent_name = name.rsplit(".", 1)[0] if "." in name else ""
            child_name = name.rsplit(".", 1)[-1]
            parent = peft_model.get_submodule(parent_name) if parent_name else peft_model
            setattr(parent, child_name, new_layer)
            replaced_layers += 1

    print(f"[UCRA] Injected rank-gated LoRA into {replaced_layers} LoRA layers; state_dim={state_dim}, rank={lora_rank}.")
    return peft_model


def get_ucra_trainable_parameters(model, include_gate: bool = True):
    params = [param for name, param in model.named_parameters() if "lora" in name.lower() and param.requires_grad]
    gate = getattr(model, "ucra_gate", None) or getattr(model, "shared_gate", None)
    if include_gate and gate is not None:
        params.extend(list(gate.parameters()))
    return params


def set_global_ucra_state(model, user_state: Optional[torch.Tensor]) -> None:
    for module in model.modules():
        if isinstance(module, UCRAGatedLoraLinear):
            module.current_user_state = user_state
            module.current_user_key = user_state


def set_ucra_state(model, user_state: Optional[torch.Tensor], batch_size: int = 1) -> None:
    set_global_ucra_state(model, user_state)


def verify_ucra_revocation(model, base_model, inputs, state_store, user_id: str, atol: float = 1e-5) -> Tuple[bool, float]:
    model.eval()
    base_model.eval()
    user_state = state_store.generate_state(user_id)
    set_global_ucra_state(model, user_state)
    with torch.no_grad():
        _ = model(**inputs) if isinstance(inputs, dict) else model(*inputs)

    set_global_ucra_state(model, None)
    with torch.no_grad():
        output_no_state = model(**inputs) if isinstance(inputs, dict) else model(*inputs)
        output_base = base_model(**inputs) if isinstance(inputs, dict) else base_model(*inputs)

    if hasattr(output_no_state, "logits") and hasattr(output_base, "logits"):
        diff = output_no_state.logits - output_base.logits
        diff_norm = torch.norm(diff).item()
        return torch.allclose(output_no_state.logits, output_base.logits, atol=atol), diff_norm
    if hasattr(output_no_state, "loss") and hasattr(output_base, "loss"):
        diff_norm = abs(output_no_state.loss.item() - output_base.loss.item())
        return diff_norm < atol, diff_norm
    return False, float("inf")


UserKeyStore = UCRAStateStore
SharedGate = UCRAGateNetwork
KeyedLoraLinear = UCRAGatedLoraLinear
inject_keyed_lora = inject_ucra_lora
get_trainable_parameters = get_ucra_trainable_parameters
set_global_user_key = set_global_ucra_state
set_user_key = set_ucra_state
verify_unlearning = verify_ucra_revocation
