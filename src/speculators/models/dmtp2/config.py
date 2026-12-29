from typing import Any, Literal

from pydantic import Field

from speculators import SpeculatorModelConfig
from speculators.models.dflash2.config import DFlash2SpeculatorConfig
from speculators.models.dmtp.config import DMTPSpeculatorConfig

__all__ = [
    "DMTP2SpeculatorConfig",
]


@SpeculatorModelConfig.register("dmtp2")
class DMTP2SpeculatorConfig(DMTPSpeculatorConfig, DFlash2SpeculatorConfig):
    """DFlash2 configuration plus the frozen-MTP first-token path (D-MTP).

    Inherits the local-convolution and candidate-selector fields from
    :class:`DFlash2SpeculatorConfig` and ``mtp_transformer_config`` (with its
    serializers) from :class:`DMTPSpeculatorConfig`.
    """

    speculators_model_type: Literal["dmtp2"] = "dmtp2"  # type: ignore[assignment]
    dmtp_token_only: bool = False
    mtp_prefix_rank: int | None = Field(
        default=None,
        ge=1,
        description="Use the hidden-only low-rank T1 residual.",
    )
    mtp_prefix_activation: Literal["silu", "none"] = "silu"
    # Pre-existing training checkpoints consume the last pre-norm state at i.
    # vLLM #71185 consumes the final normalized state with RoPE position i+1.
    mtp_input_mode: Literal["legacy", "vllm"] = "legacy"
    draft_context_window: int | None = Field(
        default=None,
        ge=1,
        description="Query-relative sliding window for every draft layer.",
    )
    architectures: list[str] = Field(
        default_factory=lambda: ["DMTP2DraftModel"],
        description="Model architectures that can load these weights",
    )
    # Redeclared: the D-MTP parent precedes DFlash2 in the MRO, which would
    # otherwise reset this to DFlash's False default.
    sliding_window_non_causal: bool = Field(
        default=True,
        description="Use bidirectional masking inside sliding-window draft blocks.",
    )

    def dual_anchor_contract(self) -> dict[str, Any]:
        """D-MTP contract plus the DFlash2 selector the engine must sample from."""
        contract = super().dual_anchor_contract()
        if self.dmtp_token_only:
            contract.pop("mtp_hidden_index_relative_to_T1")
            contract.update(
                dmtp_token_only=True,
                mtp_prefix_injection="token_only",
                mtp_t1_fusion=False,
                mtp_input_mode=self.mtp_input_mode,
                mtp_proposal_token_count=1,
                dflash_proposal_token_count=self.block_size - 2,
                inference_requires_t1_residual_adapter=False,
            )
        elif self.mtp_prefix_rank is not None:
            contract.update(
                mtp_prefix_injection="add_to_t1_input_embedding",
                mtp_t1_fusion=False,
                mtp_t1_residual=True,
                mtp_hidden_only=True,
                mtp_prefix_rank=self.mtp_prefix_rank,
                mtp_input_mode=self.mtp_input_mode,
                mtp_prefix_activation=self.mtp_prefix_activation,
                mtp_prefix_eps=self.transformer_layer_config.rms_norm_eps,
            )
            if self.mtp_prefix_activation == "none":
                contract.update(
                    mtp_t1_residual_type="low_rank_linear",
                    mtp_proposal_token_count=1,
                    dflash_proposal_token_count=self.block_size - 2,
                )
        contract.update(
            {
                "selector": True,
                "selector_top_k": self.selector_top_k,
                "selector_rank": self.selector_rank,
                "conv_kernel_size": self.conv_kernel_size,
                "conv_group_size": self.conv_group_size,
            }
        )
        return contract
