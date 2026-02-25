from dataclasses import dataclass


@dataclass
class DeepSeekConfig:
    # Model architecture
    vocab_size: int = 50257
    block_size: int = 128
    n_layer: int = 3
    n_embd: int = 192
    n_head: int = 4

    # MLA configuration
    kv_lora_rank: int = 64
    q_lora_rank: int = 96
    rope_dim: int = 16

    # MoE configuration
    n_experts: int = 2
    n_experts_per_token: int = 2
    expert_intermediate_size: int = 256
    shared_expert_intermediate_size: int = 384
    use_shared_expert: bool = True

    # MTP configuration
    mtp_num_heads: int = 1

    # Training parameters
    dropout: float = 0.1
    bias: bool = True
    aux_loss_weight: float = 0.0
    mtp_loss_weight: float = 0.3
