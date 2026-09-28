"""Small CPU checks of the preserved snapshot, not paper reproduction tests."""
import ast
from pathlib import Path
import unittest

import numpy as np
import torch

from cmship_dataset import parse_direction_tokens, parse_shot_list, resolve_modality
from eval_metrics import eval_regdb
from loss import SubspaceExpansionModule, SubspacePairLoss
from model import CrossTokenMixer, ShiftExpand, XRABlock


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(13)

    def test_python_syntax(self):
        for path in Path(__file__).resolve().parents[1].glob("*.py"):
            ast.parse(path.read_text(), filename=str(path))

    def test_default_two_direction_rank_cap(self):
        module = ShiftExpand(dim=16, k_shifts=2, gamma_align=0)
        expanded, alignment = module(torch.randn(4, 16))
        self.assertEqual(tuple(expanded.shape), (12, 16))
        basis = SubspaceExpansionModule(rank=3)(expanded.reshape(3, 4, 16))
        # This intentional snapshot assertion exposes the manuscript mismatch.
        self.assertEqual(tuple(basis.shape), (4, 16, 2))
        self.assertTrue(torch.isfinite(basis).all())
        self.assertEqual(float(alignment), 0.0)

    def test_subspace_loss_finite(self):
        inputs = torch.randn(3 * 4, 16)
        labels = torch.tensor([0, 0, 1, 1]).repeat(3)
        modalities = torch.tensor([0, 1, 0, 1]).repeat(3)
        value = SubspacePairLoss(rank=3)(inputs, labels, modalities, 3)
        self.assertEqual(value.ndim, 0)
        self.assertTrue(torch.isfinite(value))

    def test_cross_token_bridge(self):
        bridge = CrossTokenMixer(32, attn_dim=32, lambda_corr=0.01,
                                 corr_radius=1, use_ctq=True)
        vis, ir = torch.randn(2, 32, 4, 4), torch.randn(2, 32, 4, 4)
        output_vis, output_ir, regularizer = bridge(vis, ir)
        self.assertEqual(output_vis.shape, vis.shape)
        self.assertEqual(output_ir.shape, ir.shape)
        self.assertTrue(torch.isfinite(output_vis).all())
        self.assertTrue(torch.isfinite(output_ir).all())
        self.assertTrue(torch.isfinite(regularizer))

    def test_reduced_attention_dimension_exposes_shape_error(self):
        bridge = CrossTokenMixer(32, attn_dim=16, lambda_corr=0.01,
                                 corr_radius=1, use_ctq=True)
        vis, ir = torch.randn(2, 32, 4, 4), torch.randn(2, 32, 4, 4)
        # Preserve and document this source-snapshot defect, not a working recipe.
        with self.assertRaisesRegex(RuntimeError, "size of tensor"):
            bridge(vis, ir)

    def test_reconstruction_losses(self):
        xra = XRABlock(32, lambda_sr=0.5, lambda_cr=0.5, beta=0.5)
        losses = xra(torch.randn(2, 32, 4, 4), torch.randn(2, 32, 4, 4))
        for name in ("loss_sr", "loss_cr", "loss_cra"):
            self.assertIn(name, losses)
            self.assertTrue(torch.isfinite(losses[name]))

    def test_perfect_retrieval(self):
        distances = np.array([[0.0, 5.0, 1.0, 6.0], [5.0, 0.0, 6.0, 1.0]])
        cmc, mean_ap, mean_inp = eval_regdb(
            distances, np.array([0, 1]), np.array([0, 1, 0, 1]), max_rank=4)
        self.assertAlmostEqual(float(cmc[0]), 1.0)
        self.assertAlmostEqual(float(mean_ap), 1.0)
        self.assertAlmostEqual(float(mean_inp), 1.0)

    def test_protocol_parsing(self):
        self.assertEqual(resolve_modality("vis"), "VIS")
        self.assertEqual(parse_shot_list("multi,1,3"), ["multi", 1, 3])
        self.assertEqual(parse_direction_tokens("forward,backward", "VIS", "TIR"),
                         [("VIS", "TIR"), ("TIR", "VIS")])


if __name__ == "__main__":
    unittest.main()
