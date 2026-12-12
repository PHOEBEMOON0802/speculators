"""ThunderKV V1 exercises the actual DFlash-family training and checkpoint paths."""

import argparse
import json
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.model import SpeculatorModel
from speculators.models.dflash import DFlashDraftModel
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.train.cli import build_draft_model
from speculators.train.config import TrainConfig
from speculators.train.config.resolution import build_parser

RECIPES = ("dflash", "dflash2", "dspark", "dmtp", "dmtp2")


def decoder(depth):
    config = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=depth,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
    )
    config._attn_implementation = "eager"
    return config


def make_model(recipe, depth=3, *, enabled=True, residual=False):
    assert SpeculatorModel.registry is not None
    cls = SpeculatorModel.registry[recipe]
    extras: dict[str, object] = {}
    draft = decoder(depth)
    if residual:
        draft.partial_rotary_factor = 0.5
        extras.update(mtp_prefix_rank=4, draft_context_window=8)
    if recipe.startswith("dmtp"):
        extras["mtp_transformer_config"] = decoder(1)
    if recipe in {"dflash2", "dmtp2"}:
        extras.update(conv_group_size=4, selector_rank=4, selector_top_k=4)
    if recipe == "dspark":
        extras["markov_rank"] = 4
    config = cls.config_class(
        transformer_layer_config=draft,
        draft_vocab_size=32,
        block_size=4,
        sample_from_anchor=recipe == "dspark",
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        thunderkv_v1=enabled,
        speculators_config=SpeculatorsConfig(
            algorithm=recipe,
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path="dummy", architectures=[]),
        ),
        **extras,
    )
    model = cls(config).float()
    # The unit fixture has no verifier checkpoint to fill the frozen heads.
    for name, weight in model.named_parameters():
        if "norm" in name:
            torch.nn.init.ones_(weight)
        else:
            torch.nn.init.normal_(weight, std=0.02)
    return model


@pytest.mark.parametrize("recipe", [*RECIPES, "dmtp2_residual"])
def test_training_with_checkpointing(recipe):
    torch.manual_seed(11)
    residual = recipe == "dmtp2_residual"
    model = make_model("dmtp2" if residual else recipe, residual=residual).train()
    model.gradient_checkpointing_enable()
    _, loss, _ = model(
        hidden_states=torch.randn(1, 32, 32),
        verifier_last_hidden_states=torch.randn(1, 32, 16),
        input_ids=torch.randint(1, 32, (1, 32)),
        loss_mask=torch.ones(1, 32),
        document_ids=torch.arange(2).repeat_interleave(16)[None],
        position_ids=torch.arange(16).repeat(2)[None],
        max_anchors=4,
        loss_config=resolve_loss_config("ce" if residual else "kl_div", "eager"),
    )
    assert torch.isfinite(loss)
    loss.backward()
    for layer in model.layers:
        for proj in (layer.self_attn.k_proj, layer.self_attn.v_proj):
            grad = proj.weight.grad
            assert grad is not None
            assert torch.isfinite(grad).all()
            assert grad.abs().sum() > 0


@pytest.mark.parametrize("depth", [1, 3, 6])
def test_pair_projection_counts_and_independent_blocks(depth):
    model = make_model("dflash", depth)
    calls: dict[tuple[int, str], list[int]] = {}
    for i, layer in enumerate(model.layers):
        for name in ("k_proj", "v_proj"):
            lengths = calls[i, name] = []
            getattr(layer.self_attn, name).register_forward_pre_hook(
                lambda _module, args, log=lengths: log.append(args[0].shape[1])
            )
    for _ in range(2):
        model.backbone(
            torch.randn(1, 8, 16), torch.randn(1, 13, 32), torch.arange(21)[None]
        )
    for (i, _), lengths in calls.items():
        assert lengths == ([13, 8] if i % 2 == 0 else [8]) * 2


def test_shared_history_matches_independent_layers_with_equal_weights():
    torch.manual_seed(12)
    model = make_model("dflash2", 2)
    first, second = (layer.self_attn for layer in model.layers)
    for name in ("k_proj", "v_proj", "k_norm"):
        getattr(second, name).load_state_dict(getattr(first, name).state_dict())
    inputs = (torch.randn(1, 8, 16), torch.randn(1, 13, 32), torch.arange(21)[None])
    model.backbone.thunderkv_v1 = False
    expected = model.backbone(*inputs)
    model.backbone.thunderkv_v1 = True
    torch.testing.assert_close(model.backbone(*inputs), expected)


def test_consumer_backpropagates_through_owner_history_only():
    model = make_model("dflash", 2)
    owner, consumer = model.layers
    history = torch.randn(1, 11, 32)
    context = model.backbone.hidden_norm(model.backbone.fc(history))
    # Partial RoPE and different K norms make a second normalization observable.
    angle = torch.randn(1, 19, 4)
    positions = (angle.cos(), angle.sin())
    hidden, kv = owner(
        target_hidden=context,
        hidden_states=torch.randn(1, 8, 16),
        position_embeddings=positions,
        return_context_kv=True,
    )
    with torch.no_grad():
        consumer.self_attn.k_norm.weight.fill_(2)
    output = consumer(
        target_hidden=context,
        hidden_states=hidden.detach(),
        position_embeddings=positions,
        context_kv=kv,
    )
    output.square().mean().backward()
    for proj in (owner.self_attn.k_proj, owner.self_attn.v_proj):
        assert proj.weight.grad.abs().sum() > 0
    assert owner.self_attn.q_proj.weight.grad is None


@pytest.mark.parametrize("recipe", RECIPES)
def test_pretrained_opt_in_and_reload(tmp_path, recipe):
    original = make_model(recipe, enabled=False)
    old = tmp_path / "old"
    original.save_pretrained(old)
    path = old / "config.json"
    data = json.loads(path.read_text())
    data.pop("thunderkv_v1", None)
    path.write_text(json.dumps(data))
    cls = type(original)

    def load(directory, flag):
        args = argparse.Namespace(
            from_pretrained=str(directory),
            verifier_name_or_path="dummy",
            draft_attn_impl="eager",
            thunderkv_v1=flag,
        )
        with patch.object(cls, "load_verifier_weights"):
            return build_draft_model(args, cls, None, None, 32)

    assert not load(old, None).backbone.thunderkv_v1
    model = load(old, True)
    assert model.backbone.thunderkv_v1
    assert model.state_dict().keys() == original.state_dict().keys()
    for key, weight in original.backbone.state_dict().items():
        torch.testing.assert_close(model.backbone.state_dict()[key], weight)
    new = tmp_path / "new"
    optimizer = torch.optim.SGD(model.backbone.parameters(), lr=0.01)
    inputs = (torch.randn(1, 8, 16), torch.randn(1, 13, 32), torch.arange(21)[None])
    model.backbone(*inputs).sum().backward()
    optimizer.step()
    assert not torch.equal(model.backbone.fc.weight, original.backbone.fc.weight)
    model.save_pretrained(new)
    restored = load(new, None)
    assert restored.backbone.thunderkv_v1
    torch.testing.assert_close(restored.backbone(*inputs), model.backbone(*inputs))
    assert not load(new, False).backbone.thunderkv_v1


def test_cli_overrides():
    parser = build_parser()
    assert parser.parse_args(["--thunderkv-v1"]).thunderkv_v1 is True
    assert parser.parse_args(["--no-thunderkv-v1"]).thunderkv_v1 is False


def test_unsupported_recipe():
    with pytest.raises(ValueError, match="ThunderKV V1 supports"):
        TrainConfig.from_flat({"speculator_type": "eagle3", "thunderkv_v1": True})


def test_fresh_and_config_only(tmp_path):
    cls = DFlashDraftModel
    verifier = tmp_path / "verifier"
    decoder(8).save_pretrained(verifier)
    with patch.object(cls, "load_verifier_weights"):
        fresh = cls.from_training_args(
            verifier_config=decoder(4),
            verifier_name_or_path=str(verifier),
            draft_vocab_size=32,
            target_layer_ids=[0, 1],
            mask_token_id=0,
            thunderkv_v1=True,
        )
        assert fresh.backbone.thunderkv_v1
        fresh.config.save_pretrained(tmp_path)
        args = argparse.Namespace(
            from_pretrained=str(tmp_path),
            verifier_name_or_path="dummy",
            draft_attn_impl="eager",
            thunderkv_v1=False,
        )
        model = build_draft_model(args, cls, None, None, 32)
        assert isinstance(model, DFlashDraftModel)
        assert not model.backbone.thunderkv_v1
