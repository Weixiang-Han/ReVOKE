"""Backward-compatible imports for the UCRA LoRA implementation."""

from ucra_lora import (  # noqa: F401
    KeyedLoraLinear,
    SharedGate,
    UCRAGateNetwork,
    UCRAGatedLoraLinear,
    UCRAStateStore,
    UserKeyStore,
    get_trainable_parameters,
    get_ucra_trainable_parameters,
    inject_keyed_lora,
    inject_ucra_lora,
    set_global_ucra_state,
    set_global_user_key,
    set_ucra_state,
    set_user_key,
    verify_ucra_revocation,
    verify_unlearning,
)
