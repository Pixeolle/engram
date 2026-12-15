import einx
import torch
from jaxtyping import Float
from torch import Tensor


def gated_delta_rule_2_recurrent(
    q: Float[Tensor, "batch head seq dim_k"],
    k: Float[Tensor, "batch head seq dim_k"],
    v: Float[Tensor, "batch head seq dim_v"],
    alpha: Float[Tensor, "batch head seq dim_k"],
    b: Float[Tensor, "batch head seq dim_k"],
    w: Float[Tensor, "batch head seq dim_v"],
    memory: Float[Tensor, "batch head dim_k dim_v"],
) -> tuple[Float[Tensor, "batch head seq dim_v"], Float[Tensor, "batch head dim_k dim_v"]]:
    context: list[Float[Tensor, "batch head dim_v"]] = []

    for q_t, k_t, v_t, alpha_t, b_t, w_t in zip(
        q.unbind(-2), k.unbind(-2), v.unbind(-2), alpha.unbind(-2), b.unbind(-2), w.unbind(-2), strict=True
    ):
        erase_key = b_t * k_t
        write_value = w_t * v_t

        forgotten_memory = einx.multiply(
            "batch head dim_k, batch head dim_k dim_v -> batch head dim_k dim_v", alpha_t, memory
        )
        recall_value = einx.dot(
            "batch head [dim_k] dim_v, batch head [dim_k] -> batch head dim_v", forgotten_memory, erase_key
        )

        memory = forgotten_memory + einx.multiply(
            "batch head dim_k, batch head dim_v -> batch head dim_k dim_v", k_t, write_value - recall_value
        )

        context.append(einx.dot("batch head [dim_k] dim_v, batch head [dim_k] -> batch head dim_v", memory, q_t))

    return torch.stack(context, dim=-2), memory
