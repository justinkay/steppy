import tempfile
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from step_lvm.decoder import LinearCellDecoder, QueryConditionedUNetDecoder
from step_lvm.encoder import (
    AlphaEarthViTCStem,
    SpacetimeEmbedding,
    make_attention_mask,
)
from step_lvm.model import StepLVMAutoregressiveTransformer
from step_lvm.training import build_model_parts, load_checkpoint


class UNetDecoderTest(unittest.TestCase):
    def _causal_outputs(self, first_targets, second_targets):
        torch.manual_seed(0)
        batch_size, num_timesteps, d_model = 1, 3, 32
        image_grid_hw = (2, 2)
        num_image_tokens = image_grid_hw[0] * image_grid_hw[1]
        embedder = SpacetimeEmbedding(
            d_model=d_model,
            image_grid_hw=image_grid_hw,
            mask_hw=(17, 17),
            max_timesteps=num_timesteps,
            num_taxonomy_nodes=8,
            next_location_encoding="categorical",
        ).eval()
        model = StepLVMAutoregressiveTransformer(
            d_model=d_model,
            n_heads=4,
            n_layers=2,
            mlp_ratio=2,
            mask_hw=(17, 17),
            image_grid_hw=image_grid_hw,
            decoder="unet",
            input_channels=3,
            dropout=0.0,
        ).eval()
        image_tokens = torch.randn(
            batch_size, num_timesteps, num_image_tokens, d_model
        )
        embedding_inputs = {
            "time_features": torch.randn(batch_size, num_timesteps, 4),
            "movement_features": torch.randn(batch_size, num_timesteps, 5),
            "step_duration_features": torch.randn(batch_size, num_timesteps, 1),
            "next_location_features": torch.randn(batch_size, num_timesteps, 3),
            "scale_features": torch.randn(batch_size, 1),
            "taxon_node_ids": torch.zeros(batch_size, 7, dtype=torch.long),
        }
        image_skips = (
            torch.randn(num_timesteps, 64, 9, 9),
            torch.randn(num_timesteps, 128, 5, 5),
            torch.randn(num_timesteps, 256, 3, 3),
        )
        image = torch.randn(num_timesteps, 3, 17, 17)
        attention_allowed = make_attention_mask(
            num_timesteps, num_image_tokens, torch.device("cpu")
        )

        def forward(targets):
            sequence, _, step_query_positions, _ = embedder(
                image_tokens, targets, **embedding_inputs
            )
            return model(
                sequence,
                attention_allowed,
                step_query_positions,
                image_skips=image_skips,
                image=image,
            )

        with torch.no_grad():
            return forward(first_targets), forward(second_targets)

    @staticmethod
    def _image_states(out):
        hidden = out["hidden"][:, 2:].reshape(1, 3, 8, 32)
        return hidden[:, :, 2:6]

    def test_vitc_stem_returns_expected_pyramid(self):
        stem = AlphaEarthViTCStem(65, 768).eval()
        image = torch.zeros(1, 65, 101, 101)
        with torch.no_grad():
            tokens, feature_map, skips = stem.forward_with_skips(image)
            ordinary_tokens, ordinary_feature_map = stem(image)

        self.assertEqual(tokens.shape, (1, 49, 768))
        self.assertEqual(feature_map.shape, (1, 768, 7, 7))
        self.assertEqual(
            [skip.shape for skip in skips],
            [(1, 64, 51, 51), (1, 128, 26, 26), (1, 256, 13, 13)],
        )
        torch.testing.assert_close(tokens, ordinary_tokens)
        torch.testing.assert_close(feature_map, ordinary_feature_map)

    def test_unet_returns_logits_for_every_timestep(self):
        batch_size, num_timesteps, d_model = 2, 3, 32
        num_image_tokens = 4
        model = StepLVMAutoregressiveTransformer(
            d_model=d_model,
            n_heads=4,
            n_layers=1,
            mlp_ratio=2,
            mask_hw=(101, 101),
            image_grid_hw=(2, 2),
            decoder="unet",
            input_channels=3,
            dropout=0.0,
        ).eval()
        sequence = torch.randn(
            batch_size, 2 + num_timesteps * (num_image_tokens + 4), d_model
        )
        step_query_positions = (
            2
            + torch.arange(num_timesteps) * (num_image_tokens + 4)
            + num_image_tokens
            + 2
        )
        attention_allowed = make_attention_mask(
            num_timesteps, num_image_tokens, torch.device("cpu")
        )
        bt = batch_size * num_timesteps
        with torch.no_grad():
            out = model(
                sequence,
                attention_allowed,
                step_query_positions,
                image_skips=(
                    torch.zeros(bt, 64, 51, 51),
                    torch.zeros(bt, 128, 26, 26),
                    torch.zeros(bt, 256, 13, 13),
                ),
                image=torch.zeros(bt, 3, 101, 101),
            )

        self.assertEqual(out["next_step_logits"].shape, (2, 3, 10201))
        self.assertEqual(out["next_step_heatmaps"].shape, (2, 3, 101, 101))
        self.assertTrue(torch.isfinite(out["next_step_logits"]).all())

    def test_decoder_uses_query_and_all_spatial_inputs(self):
        decoder = QueryConditionedUNetDecoder(32, 5, (17, 17))
        inputs = [
            torch.randn(2, 32, 2, 2, requires_grad=True),
            torch.randn(2, 32, requires_grad=True),
            torch.randn(2, 64, 9, 9, requires_grad=True),
            torch.randn(2, 128, 5, 5, requires_grad=True),
            torch.randn(2, 256, 3, 3, requires_grad=True),
            torch.randn(2, 5, 17, 17, requires_grad=True),
        ]
        logits = decoder(
            inputs[0], inputs[1], tuple(inputs[2:5]), inputs[5]
        )
        logits.square().mean().backward()

        for value in inputs:
            self.assertIsNotNone(value.grad)
            self.assertGreater(value.grad.abs().sum().item(), 0)
        for stage in (
            decoder.bottleneck,
            decoder.stage_13,
            decoder.stage_26,
            decoder.stage_51,
            decoder.stage_101,
        ):
            self.assertGreater(stage.residual.film.weight.grad.abs().sum().item(), 0)

    def test_coordinates_match_map_orientation(self):
        decoder = QueryConditionedUNetDecoder(32, 3, (101, 101))
        coordinates = decoder.coordinate_grid[0]

        torch.testing.assert_close(coordinates[:, 50, 50], torch.tensor([0.0, 0.0]))
        torch.testing.assert_close(coordinates[:, 50, 0], torch.tensor([-1.0, 0.0]))
        torch.testing.assert_close(coordinates[:, 50, 100], torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(coordinates[:, 0, 50], torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(coordinates[:, 100, 50], torch.tensor([0.0, -1.0]))
        self.assertNotIn("coordinate_grid", decoder.state_dict())

    def test_categorical_loss_matches_flattened_heatmaps(self):
        batch_size, num_timesteps, d_model = 2, 3, 32
        num_image_tokens = 4
        model = StepLVMAutoregressiveTransformer(
            d_model=d_model,
            n_heads=4,
            n_layers=1,
            mlp_ratio=2,
            mask_hw=(3, 3),
            image_grid_hw=(2, 2),
            decoder="linear",
            input_channels=3,
            dropout=0.0,
        ).eval()
        sequence = torch.randn(
            batch_size, 2 + num_timesteps * (num_image_tokens + 4), d_model
        )
        step_query_positions = (
            2
            + torch.arange(num_timesteps) * (num_image_tokens + 4)
            + num_image_tokens
            + 2
        )
        targets = torch.tensor([[0, 1, 2], [3, 4, 5]])
        loss_mask = torch.tensor([[True, True, False], [True, False, False]])
        out = model(
            sequence,
            make_attention_mask(
                num_timesteps, num_image_tokens, torch.device("cpu")
            ),
            step_query_positions,
            targets,
            loss_mask,
        )

        self.assertTrue(
            torch.equal(
                out["next_step_heatmaps"].flatten(2), out["next_step_logits"]
            )
        )
        probabilities = out["next_step_logits"].softmax(dim=-1)
        torch.testing.assert_close(
            probabilities.sum(dim=-1), torch.ones(batch_size, num_timesteps)
        )
        manual_loss = F.cross_entropy(
            out["next_step_logits"][loss_mask], targets[loss_mask]
        )
        torch.testing.assert_close(out["loss"], manual_loss)

    def test_current_and_future_targets_do_not_leak(self):
        base, changed = self._causal_outputs(
            torch.tensor([[0, 1, 2]]),
            torch.tensor([[0, 288, 287]]),
        )
        base_images = self._image_states(base)
        changed_images = self._image_states(changed)

        torch.testing.assert_close(
            base_images[:, 1], changed_images[:, 1], rtol=0, atol=0
        )
        torch.testing.assert_close(
            base["query_hidden"][:, :2],
            changed["query_hidden"][:, :2],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            base["next_step_logits"][:, :2],
            changed["next_step_logits"][:, :2],
            rtol=0,
            atol=0,
        )

    def test_past_target_conditions_future_prediction(self):
        base, changed = self._causal_outputs(
            torch.tensor([[0, 1, 2]]),
            torch.tensor([[288, 1, 2]]),
        )
        base_images = self._image_states(base)
        changed_images = self._image_states(changed)

        torch.testing.assert_close(
            base_images[:, 0], changed_images[:, 0], rtol=0, atol=0
        )
        torch.testing.assert_close(
            base["query_hidden"][:, 0],
            changed["query_hidden"][:, 0],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            base["next_step_logits"][:, 0],
            changed["next_step_logits"][:, 0],
            rtol=0,
            atol=0,
        )
        self.assertGreater(
            (base_images[:, 1] - changed_images[:, 1]).abs().max().item(), 0
        )
        self.assertGreater(
            (
                base["query_hidden"][:, 1] - changed["query_hidden"][:, 1]
            ).abs().max().item(),
            0,
        )
        self.assertGreater(
            (
                base["next_step_logits"][:, 1]
                - changed["next_step_logits"][:, 1]
            ).abs().max().item(),
            0,
        )

    def test_decoder_selection_preserves_linear_and_rejects_patch_unet(self):
        model = StepLVMAutoregressiveTransformer(
            d_model=32,
            n_heads=4,
            n_layers=1,
            mlp_ratio=2,
            mask_hw=(5, 5),
            image_grid_hw=(2, 2),
            decoder="linear",
            input_channels=3,
            dropout=0.0,
        ).eval()
        sequence = torch.randn(1, 2 + 2 * 8, 32)
        out = model(
            sequence,
            make_attention_mask(2, 4, torch.device("cpu")),
            torch.tensor([8, 16]),
        )
        self.assertIsInstance(model.decoder, LinearCellDecoder)
        self.assertFalse(model.requires_spatial_features)
        self.assertEqual(out["next_step_logits"].shape, (1, 2, 25))
        self.assertEqual(out["next_step_heatmaps"].shape, (1, 2, 5, 5))

        dataset = SimpleNamespace(band_ids=["band"], output_hw=(16, 16))
        args = SimpleNamespace(
            decoder="unet",
            encoder="spatial",
            image_stem="vit_patch",
            next_location_encoding="movement",
        )
        with self.assertRaisesRegex(
            ValueError, "decoder 'unet' requires image_stem 'vitc'"
        ):
            build_model_parts(dataset, None, args, torch.device("cpu"))

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = f"{directory}/version2.pt"
            torch.save({"checkpoint_version": 2}, checkpoint_path)
            with self.assertRaisesRegex(ValueError, "unsupported checkpoint format"):
                load_checkpoint(checkpoint_path)


if __name__ == "__main__":
    unittest.main()
