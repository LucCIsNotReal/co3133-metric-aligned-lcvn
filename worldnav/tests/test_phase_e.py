"""Phase E tests: pose pooling and metric-aware loss (torch part optional)."""

from __future__ import annotations

import unittest

import numpy as np

from worldnav.eval.ensemble import (
    adaptive_alpha_from_weight,
    instruction_detail_weights,
    pool_group_poses,
)

try:
    import torch

    from worldnav.train.head_b_loss import action_frame_loss, metric_aware_loss

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


def _line(n, step=1.0, slope=0.0):
    return np.array([[i * step, i * slope, 0.0] for i in range(n)])


class PhaseETests(unittest.TestCase):
    def test_alpha_zero_is_noop(self):
        group = [_line(5), _line(7, slope=0.2)]
        pooled = pool_group_poses(group, alpha=0.0)
        for a, b in zip(group, pooled):
            np.testing.assert_allclose(a, b)

    def test_alpha_one_equalizes_common_steps_and_keeps_lengths(self):
        a, b = _line(5, slope=0.0), _line(7, slope=0.4)
        pa, pb = pool_group_poses([a, b], alpha=1.0)
        self.assertEqual(pa.shape, a.shape)
        self.assertEqual(pb.shape, b.shape)
        np.testing.assert_allclose(pa[:5], pb[:5])
        np.testing.assert_allclose(pa[3, 1], 0.6)  # mean of 0 and 1.2
        np.testing.assert_allclose(pb[6], b[6])  # only member with step 6

    def test_instruction_detail_weights_favor_detailed_text(self):
        concise = "Walk straight down the hallway and stop near the end."
        landmark = (
            "Walk straight down the hallway, passing a yellow bin on the left. "
            "Continue forward until you reach the end near the glass windows."
        )
        intricate = (
            "Proceed straight along the wide, carpeted corridor with large glass "
            "windows on the right and a white wall on the left. Continue forward "
            "past a yellow bin on the left, then turn right at the second doorway. "
            "Stop near the end of the corridor beside the glass windows."
        )
        weights = instruction_detail_weights([concise, intricate, landmark])
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(weights[1], weights[2])
        self.assertGreater(weights[2], weights[0])
        self.assertGreater(weights[1], 0.45)
        self.assertLess(weights[0], 0.25)

    def test_instruction_detail_weights_single_and_empty(self):
        self.assertEqual(instruction_detail_weights([]), [])
        self.assertEqual(instruction_detail_weights(["Turn left."]), [1.0])

    def test_adaptive_alpha_is_inverse_to_detail(self):
        self.assertAlmostEqual(adaptive_alpha_from_weight(0.18), 0.734)
        self.assertAlmostEqual(adaptive_alpha_from_weight(0.50), 0.35)
        self.assertEqual(adaptive_alpha_from_weight(0.0), 0.75)
        self.assertEqual(adaptive_alpha_from_weight(1.0), 0.35)

    def test_adaptive_pooling_uses_per_member_alpha(self):
        a, b = _line(5, slope=0.0), _line(5, slope=1.0)
        pa, pb = pool_group_poses(
            [a, b],
            alpha=0.0,
            weights=[0.2, 0.8],
            adaptive_alphas=[0.75, 0.35],
        )
        np.testing.assert_allclose(pa[1, 1], 0.75 * 0.8)
        np.testing.assert_allclose(pb[1, 1], 0.65 + 0.35 * 0.8)

    def test_pooling_reduces_noise(self):
        rng = np.random.default_rng(0)
        truth = _line(12, step=0.5)
        group = []
        for _ in range(3):
            noisy = truth.copy()
            noisy[1:, :2] += rng.normal(scale=0.2, size=(11, 2))
            group.append(noisy)
        pooled = pool_group_poses(group, alpha=1.0)
        before = np.mean([np.abs(g - truth).mean() for g in group])
        after = np.mean([np.abs(p - truth).mean() for p in pooled])
        self.assertLess(after, before)

    @unittest.skipUnless(_HAS_TORCH, "torch is not installed")
    def test_metric_loss_penalizes_overlength_more(self):
        gt = torch.tensor([[[1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0]]])
        valid = torch.ones(1, 3)
        longer = gt * 1.3
        shorter = gt * 0.7
        over = metric_aware_loss(longer, gt, valid)["length"]
        under = metric_aware_loss(shorter, gt, valid)["length"]
        self.assertGreater(float(over), float(under))
        perfect = metric_aware_loss(gt, gt, valid)["total"]
        self.assertAlmostEqual(float(perfect), 0.0, places=5)

    @unittest.skipUnless(_HAS_TORCH, "torch is not installed")
    def test_action_loss_zero_for_perfect_path(self):
        pred = torch.tensor(
            [[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]
        )
        valid = torch.ones(1, 3)
        result = action_frame_loss(pred, pred.clone(), valid)
        self.assertAlmostEqual(float(result["total"]), 0.0, places=6)

    @unittest.skipUnless(_HAS_TORCH, "torch is not installed")
    def test_action_loss_penalizes_lateral_step(self):
        gt = torch.tensor(
            [[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]
        )
        pred = gt.clone()
        pred[0, 1, 1] = 1.0
        pred[0, 2, 1] = 1.0
        result = action_frame_loss(pred, gt, torch.ones(1, 3))
        self.assertGreater(float(result["action"]), 0.0)
        self.assertGreater(float(result["endpoint"]), 0.0)

    @unittest.skipUnless(_HAS_TORCH, "torch is not installed")
    def test_action_loss_ignores_invalid_steps(self):
        gt = torch.tensor(
            [[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]
        )
        pred = gt.clone()
        pred[0, 2, 1] = 100.0
        valid = torch.tensor([[1.0, 1.0, 0.0]])
        result = action_frame_loss(pred, gt, valid)
        self.assertAlmostEqual(float(result["total"]), 0.0, places=6)

    @unittest.skipUnless(_HAS_TORCH, "torch is not installed")
    def test_metric_loss_has_gradient(self):
        gt = torch.tensor([[[1.0, 0, 0], [2.0, 0.5, 0.3]]])
        pred = (gt + 0.2).clone().requires_grad_(True)
        loss = metric_aware_loss(pred, gt, torch.ones(1, 2))["total"]
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(float(pred.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()


class ActionLimitTests(unittest.TestCase):
    def test_cap_action_enforces_server_limits(self):
        import math

        from worldnav.eval.postprocess import (
            MAX_STEP_HYPOT,
            MAX_STEP_YAW,
            cap_action,
            clamp_actions_by_source,
        )

        # The exact action rejected by the server.
        capped = cap_action([1.1023276580082337, -2.3574999999999995, -0.1955])
        self.assertLessEqual(math.hypot(capped[0], capped[1]), MAX_STEP_HYPOT)
        self.assertAlmostEqual(capped[2], -0.1955)
        # direction preserved
        self.assertAlmostEqual(
            capped[0] / capped[1], 1.1023276580082337 / -2.3574999999999995
        )
        out = clamp_actions_by_source(
            [[2.3, -2.3, 9.0]], "recon", margin=1.15
        )[0]
        self.assertLessEqual(math.hypot(out[0], out[1]), MAX_STEP_HYPOT)
        self.assertLessEqual(abs(out[2]), MAX_STEP_YAW)

    def test_repair_payload(self):
        from worldnav.eval.repair_submission import repair_payload

        payload = {
            "split": "test",
            "episodes": [
                {"episode_id": "a", "actions": [[1.1, -2.35, 0.0], [0.1, 0.0, 0.0]]},
                {"episode_id": "b", "actions": [[0.2, 0.2, 0.1]]},
            ],
        }
        fixed, stats = repair_payload(payload)
        self.assertEqual(stats["fixed_steps"], 1)
        self.assertEqual(stats["fixed_episodes"], 1)
        self.assertEqual(fixed["episodes"][1]["actions"], [[0.2, 0.2, 0.1]])
