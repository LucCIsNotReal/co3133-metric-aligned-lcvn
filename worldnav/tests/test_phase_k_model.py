"""Phase K tests: world-model head, residual flow refiner and losses.

The module-level imports must stay clean on machines without PyTorch; every
test that actually needs tensors is guarded by ``skipUnless(_HAS_TORCH)``.
"""

from __future__ import annotations

import types
import unittest

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - local CPU-only machine
    torch = None
    nn = None
    _HAS_TORCH = False

from worldnav.models.regression_head import (
    HeadBModel,
    TrajectoryRegressionHead,
)
from worldnav.train.head_b_loss import flow_matching_loss, world_model_loss

if _HAS_TORCH:
    from worldnav.models.regression_head import ResidualFlowRefiner


class ImportTests(unittest.TestCase):
    def test_phase_k_symbols_are_importable(self):
        self.assertTrue(callable(TrajectoryRegressionHead))
        self.assertTrue(callable(HeadBModel))
        self.assertTrue(callable(world_model_loss))
        self.assertTrue(callable(flow_matching_loss))
        if _HAS_TORCH:
            self.assertTrue(callable(ResidualFlowRefiner))


@unittest.skipUnless(_HAS_TORCH, "torch is not installed")
class ResidualFlowRefinerTests(unittest.TestCase):
    def test_output_projection_is_zero_initialized(self):
        refiner = ResidualFlowRefiner(cond_dim=11, refiner_dim=32)
        self.assertTrue(
            torch.equal(
                refiner.out_proj.weight,
                torch.zeros_like(refiner.out_proj.weight),
            )
        )
        self.assertTrue(
            torch.equal(
                refiner.out_proj.bias,
                torch.zeros_like(refiner.out_proj.bias),
            )
        )

    def test_forward_predicts_velocity_shape(self):
        refiner = ResidualFlowRefiner(cond_dim=11, refiner_dim=32)
        cond = torch.randn(2, 5, 11)
        noisy = torch.randn(2, 5, 3)
        t = torch.full((2,), 0.4)
        velocity = refiner(noisy, t, cond)
        self.assertEqual(tuple(velocity.shape), (2, 5, 3))
        self.assertTrue(torch.isfinite(velocity).all())

    def test_zero_init_sampling_returns_exact_zero(self):
        refiner = ResidualFlowRefiner(cond_dim=11, refiner_dim=32)
        cond = torch.randn(2, 5, 11)
        multi = refiner.sample_delta(cond, steps=8, num_samples=8)
        self.assertEqual(tuple(multi.shape), (2, 5, 3))
        self.assertTrue(torch.equal(multi, torch.zeros_like(multi)))

        single = refiner.sample_delta(cond, steps=8, num_samples=1)
        self.assertEqual(tuple(single.shape), (2, 5, 3))
        self.assertTrue(torch.equal(single, torch.zeros_like(single)))

        odd = refiner.sample_delta(cond, steps=8, num_samples=7)
        self.assertEqual(tuple(odd.shape), (2, 5, 3))
        self.assertTrue(torch.equal(odd, torch.zeros_like(odd)))

        gaussian_single = refiner.sample_delta(
            cond, steps=8, num_samples=1, deterministic=False
        )
        self.assertEqual(tuple(gaussian_single.shape), (2, 5, 3))
        self.assertTrue(
            torch.equal(gaussian_single, torch.zeros_like(gaussian_single))
        )


@unittest.skipUnless(_HAS_TORCH, "torch is not installed")
class WorldModelLossTests(unittest.TestCase):
    def test_perfect_world_and_length_predictions_have_zero_loss(self):
        torch.manual_seed(0)
        batch, queries, world_dim, steps = 2, 6, 5, 3
        world_pred = torch.randn(batch, queries, world_dim)
        step_indices = torch.tensor([[0, 2, 4], [1, 3, 5]])
        target_feats = torch.gather(
            world_pred,
            dim=1,
            index=step_indices.unsqueeze(-1).expand(-1, -1, world_dim),
        )
        gt_poses = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                [[0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0]],
            ]
        )
        valid = torch.ones(batch, gt_poses.shape[1])
        future_valid = torch.ones(batch, steps)
        true_length = torch.tensor([3.0, 3.0])
        result = world_model_loss(
            world_pred,
            target_feats,
            step_indices,
            future_valid,
            true_length,
            gt_poses,
            valid,
        )
        self.assertEqual(set(result), {"total", "world", "route_len"})
        self.assertAlmostEqual(float(result["world"]), 0.0, places=4)
        self.assertAlmostEqual(float(result["route_len"]), 0.0, places=4)
        self.assertAlmostEqual(float(result["total"]), 0.0, places=4)

    def test_world_loss_masks_invalid_future_steps(self):
        batch, queries, world_dim, steps = 1, 4, 3, 2
        world_pred = torch.zeros(batch, queries, world_dim)
        world_pred[0, 1] = 1.0
        world_pred[0, 3] = 2.0
        step_indices = torch.tensor([[1, 3]])
        target = torch.zeros(batch, steps, world_dim)
        target[0, 0] = 1.0
        future_valid = torch.tensor([[1.0, 0.0]])
        result = world_model_loss(
            world_pred,
            target,
            step_indices,
            future_valid,
            None,
            None,
            None,
        )
        self.assertTrue(torch.isfinite(result["total"]))
        self.assertGreater(float(result["world"]), 0.0)
        # The masked step is far from the target but must not dominate.
        result_masked = world_model_loss(
            world_pred,
            target,
            step_indices,
            torch.tensor([[1.0, 1.0]]),
            None,
            None,
            None,
        )
        self.assertGreater(
            float(result_masked["world"]), float(result["world"])
        )

    def test_world_loss_backpropagates(self):
        world_pred = torch.randn(2, 4, 3, requires_grad=True)
        target = torch.randn(2, 2, 3)
        step_indices = torch.tensor([[0, 2], [1, 3]])
        result = world_model_loss(
            world_pred,
            target,
            step_indices,
            torch.ones(2, 2),
            None,
            None,
            None,
        )
        result["total"].backward()
        self.assertIsNotNone(world_pred.grad)
        self.assertTrue(torch.isfinite(world_pred.grad).all())
        self.assertGreater(float(world_pred.grad.abs().sum()), 0.0)


@unittest.skipUnless(_HAS_TORCH, "torch is not installed")
class FlowMatchingLossTests(unittest.TestCase):
    def test_flow_loss_is_finite_and_has_gradients(self):
        torch.manual_seed(0)
        refiner = ResidualFlowRefiner(cond_dim=11, refiner_dim=32)
        cond = torch.randn(2, 5, 11)
        tau_base = torch.randn(2, 5, 3)
        gt_poses = tau_base + 0.5
        valid = torch.ones(2, 5)
        result = flow_matching_loss(refiner, cond, tau_base, gt_poses, valid)
        self.assertEqual(set(result), {"total", "flow"})
        self.assertTrue(torch.isfinite(result["total"]))
        self.assertGreater(float(result["flow"]), 0.0)

        result["total"].backward()
        grad = refiner.out_proj.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_flow_loss_ignores_invalid_steps(self):
        torch.manual_seed(0)
        refiner = ResidualFlowRefiner(cond_dim=5, refiner_dim=16)
        cond = torch.randn(1, 4, 5)
        tau_base = torch.zeros(1, 4, 3)
        gt_poses = torch.zeros(1, 4, 3)
        gt_poses[0, 2:] = 100.0
        valid = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        result = flow_matching_loss(refiner, cond, tau_base, gt_poses, valid)
        self.assertTrue(torch.isfinite(result["total"]))


@unittest.skipUnless(_HAS_TORCH, "torch is not installed")
class TrajectoryHeadBackwardCompatTests(unittest.TestCase):
    def test_default_head_keeps_legacy_state_dict_and_output(self):
        head = TrajectoryRegressionHead(hidden_size=8, num_queries=4)
        keys = set(head.state_dict())
        for prefix in ("world_head", "length_head", "flow_refiner"):
            self.assertFalse(any(key.startswith(prefix) for key in keys))

        hidden = torch.randn(2, 4, 8)
        head.eval()
        output = head(hidden)
        aux = head.forward_with_aux(hidden)
        self.assertEqual(tuple(output.shape), (2, 4, 4))
        self.assertEqual(set(aux), {"outputs", "hidden", "world_pred", "length_pred"})
        self.assertTrue(torch.equal(output, aux["outputs"]))
        self.assertEqual(tuple(aux["hidden"].shape), (2, 4, 8))
        self.assertIsNone(aux["world_pred"])
        self.assertIsNone(aux["length_pred"])

    def test_legacy_state_dict_loads_strictly(self):
        source = TrajectoryRegressionHead(
            hidden_size=8,
            num_queries=3,
            temporal_layers=1,
            temporal_heads=2,
        )
        target = TrajectoryRegressionHead(
            hidden_size=8,
            num_queries=3,
            temporal_layers=1,
            temporal_heads=2,
            world_dim=0,
            use_flow_refiner=False,
        )
        result = target.load_state_dict(source.state_dict(), strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])

    def test_aux_heads_shapes_and_zero_init_flow(self):
        head = TrajectoryRegressionHead(
            hidden_size=8,
            num_queries=4,
            world_dim=6,
            use_flow_refiner=True,
            flow_hidden_dim=16,
        )
        hidden = torch.randn(2, 4, 8)
        aux = head.forward_with_aux(hidden)
        self.assertEqual(tuple(aux["outputs"].shape), (2, 4, 4))
        self.assertEqual(tuple(aux["world_pred"].shape), (2, 4, 6))
        self.assertEqual(tuple(aux["length_pred"].shape), (2,))
        self.assertTrue((aux["length_pred"] >= 0).all())

        tau_base = aux["outputs"][..., :3]
        cond = head.flow_condition(aux["hidden"], tau_base)
        self.assertEqual(tuple(cond.shape), (2, 4, 11))
        delta = head.sample_delta(cond, steps=8, num_samples=8)
        self.assertEqual(tuple(delta.shape), (2, 4, 3))
        self.assertTrue(torch.equal(delta, torch.zeros_like(delta)))


@unittest.skipUnless(_HAS_TORCH, "torch is not installed")
class HeadBModelAuxTests(unittest.TestCase):
    def test_forward_and_forward_with_aux_share_backbone(self):
        class FakeInner(nn.Module):
            def forward(
                self,
                input_ids=None,
                inputs_embeds=None,
                attention_mask=None,
                **kwargs,
            ):
                return types.SimpleNamespace(
                    last_hidden_state=torch.tanh(inputs_embeds)
                )

        class FakeBase(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(10, 8)
                self.model = FakeInner()
                self.config = types.SimpleNamespace(image_token_id=None)

            def get_input_embeddings(self):
                return self.embed

        head = TrajectoryRegressionHead(
            hidden_size=8,
            num_queries=3,
            world_dim=4,
            use_flow_refiner=True,
            flow_hidden_dim=16,
        )
        model = HeadBModel(FakeBase(), head)
        model.eval()
        input_ids = torch.randint(0, 10, (2, 5))
        attention_mask = torch.ones(2, 5, dtype=torch.long)
        output = model(
            input_ids=input_ids, attention_mask=attention_mask
        )
        aux = model.forward_with_aux(
            input_ids=input_ids, attention_mask=attention_mask
        )
        self.assertEqual(tuple(output.shape), (2, 3, 4))
        self.assertEqual(tuple(aux["outputs"].shape), (2, 3, 4))
        self.assertTrue(torch.equal(output, aux["outputs"]))
        self.assertEqual(tuple(aux["hidden"].shape), (2, 3, 8))
        self.assertEqual(tuple(aux["world_pred"].shape), (2, 3, 4))
        self.assertEqual(tuple(aux["length_pred"].shape), (2,))


@unittest.skipUnless(_HAS_TORCH, "torch is not installed")
class EncodeVisualPooledTests(unittest.TestCase):
    def test_pools_visual_tokens_per_image(self):
        class FakeVisual(nn.Module):
            spatial_merge_size = 2

            def __init__(self):
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))

            def forward(self, pixel_values, grid_thw=None):
                counts = (
                    grid_thw.prod(dim=-1) // (self.spatial_merge_size**2)
                ).tolist()
                chunks = [
                    torch.full((int(count), 6), float(index + 1))
                    for index, count in enumerate(counts)
                ]
                return types.SimpleNamespace(
                    last_hidden_state=torch.cat(chunks, dim=0)
                )

        class FakeBase(nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = FakeVisual()
                self.dummy = nn.Parameter(torch.zeros(1))

        head = TrajectoryRegressionHead(hidden_size=8, num_queries=2)
        model = HeadBModel(FakeBase(), head)
        pixel_values = torch.zeros(1, 3, 4, 4)
        grid = torch.tensor([[1, 4, 4], [1, 2, 2]])
        pooled = model.encode_visual_pooled(pixel_values, grid)
        self.assertEqual(tuple(pooled.shape), (2, 6))
        self.assertTrue(
            torch.allclose(pooled[:, 0], torch.tensor([1.0, 2.0]))
        )
        self.assertFalse(pooled.requires_grad)


if __name__ == "__main__":
    unittest.main()
