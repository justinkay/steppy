import tempfile
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from step_lvm.decoder import (
    DecoderFeatures,
    LinearCellDecoder,
    ViTCQueryConditionedUNetDecoder,
)
from step_lvm.encoder import AlphaEarthViTCStem, EncoderOutput
from step_lvm.model import Steppy, build_transformer_encoder
from step_lvm.sequence import StepSequenceBuilder, StepSequenceLayout
from step_lvm.training import build_model, forward_batch, load_checkpoint


class _PreencodedEncoder(torch.nn.Module):
    def __init__(self, layout):
        super().__init__()
        self.layout = layout

    def forward(self, batch):
        return EncoderOutput(
            sequence=batch["sequence"],
            input_image=batch.get("input_image"),
            spatial_skips=batch.get("spatial_skips"),
        )


class UNetDecoderTest(unittest.TestCase):
    @staticmethod
    def _model(layout, decoder, n_layers=1):
        transformer = build_transformer_encoder(
            d_model=32,
            n_heads=4,
            n_layers=n_layers,
            mlp_ratio=2,
            layout=layout,
            dropout=0.0,
        )
        return Steppy(_PreencodedEncoder(layout), transformer, decoder).eval()

    def _causal_outputs(self, first_targets, second_targets):
        torch.manual_seed(0)
        batch_size, num_timesteps, d_model = 1, 3, 32
        layout = StepSequenceLayout((2, 2))
        embedder = StepSequenceBuilder(
            d_model=d_model,
            layout=layout,
            mask_hw=(17, 17),
            max_timesteps=num_timesteps,
            num_taxonomy_nodes=8,
            next_location_encoding="categorical",
        ).eval()
        model = self._model(
            layout,
            ViTCQueryConditionedUNetDecoder(d_model, 3, (17, 17)),
            n_layers=2,
        )
        image_tokens = torch.randn(
            batch_size, num_timesteps, layout.num_image_tokens, d_model
        )
        embedding_inputs = {
            "time_features": torch.randn(batch_size, num_timesteps, 4),
            "movement_features": torch.randn(batch_size, num_timesteps, 5),
            "step_duration_features": torch.randn(batch_size, num_timesteps, 1),
            "next_location_features": torch.randn(batch_size, num_timesteps, 3),
            "scale_features": torch.randn(batch_size, 1),
            "taxon_node_ids": torch.zeros(batch_size, 7, dtype=torch.long),
        }
        spatial_skips = (
            torch.randn(num_timesteps, 64, 9, 9),
            torch.randn(num_timesteps, 128, 5, 5),
            torch.randn(num_timesteps, 256, 3, 3),
        )
        input_image = torch.randn(num_timesteps, 3, 17, 17)

        def forward(targets):
            sequence = embedder(image_tokens, targets, **embedding_inputs)
            return model(
                {
                    "sequence": sequence,
                    "movement_features": embedding_inputs["movement_features"],
                    "spatial_skips": spatial_skips,
                    "input_image": input_image,
                }
            )

        hidden_outputs = []
        handle = model.transformer.register_forward_hook(
            lambda _module, _inputs, output: hidden_outputs.append(output)
        )
        with torch.no_grad():
            first = forward(first_targets)
            second = forward(second_targets)
        handle.remove()
        return first, second, hidden_outputs

    @staticmethod
    def _image_states(hidden):
        layout = StepSequenceLayout((2, 2))
        timestep_hidden = hidden[:, layout.PREFIX_LEN :].reshape(
            hidden.shape[0],
            layout.num_timesteps(hidden.shape[1]),
            layout.block_len,
            hidden.shape[-1],
        )
        return timestep_hidden[:, :, layout.image_slice]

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
        layout = StepSequenceLayout((2, 2))
        model = self._model(
            layout,
            ViTCQueryConditionedUNetDecoder(d_model, 3, (101, 101)),
        )
        sequence = torch.randn(
            batch_size, layout.sequence_length(num_timesteps), d_model
        )
        bt = batch_size * num_timesteps
        with torch.no_grad():
            out = model(
                {
                    "sequence": sequence,
                    "movement_features": torch.zeros(batch_size, num_timesteps, 5),
                    "spatial_skips": (
                        torch.zeros(bt, 64, 51, 51),
                        torch.zeros(bt, 128, 26, 26),
                        torch.zeros(bt, 256, 13, 13),
                    ),
                    "input_image": torch.zeros(bt, 3, 101, 101),
                }
            )

        self.assertNotIn("hidden", out)
        self.assertEqual(out["next_step_logits"].shape, (2, 3, 10201))
        self.assertEqual(out["next_step_heatmaps"].shape, (2, 3, 101, 101))
        self.assertTrue(torch.isfinite(out["next_step_logits"]).all())

    def test_decoder_uses_query_and_all_spatial_inputs(self):
        decoder = ViTCQueryConditionedUNetDecoder(32, 5, (17, 17))
        stages = (
            decoder.bottleneck,
            decoder.stage_8x,
            decoder.stage_4x,
            decoder.stage_2x,
            decoder.stage_input,
        )
        with torch.no_grad():
            for stage in stages:
                stage.residual.conv2.weight.fill_(1e-3)
        inputs = [
            torch.randn(2, 32, 2, 2, requires_grad=True),
            torch.randn(2, 32, requires_grad=True),
            torch.randn(2, 64, 9, 9, requires_grad=True),
            torch.randn(2, 128, 5, 5, requires_grad=True),
            torch.randn(2, 256, 3, 3, requires_grad=True),
            torch.randn(2, 5, 17, 17, requires_grad=True),
        ]
        logits = decoder(
            DecoderFeatures(
                query_hidden=inputs[1],
                image_hidden=inputs[0],
                spatial_skips=tuple(inputs[2:5]),
                input_image=inputs[5],
            )
        )
        logits.square().mean().backward()

        for value in inputs:
            self.assertIsNotNone(value.grad)
            self.assertGreater(value.grad.abs().sum().item(), 0)
        for stage in stages:
            self.assertGreater(stage.residual.film.weight.grad.abs().sum().item(), 0)

    def test_coordinates_match_map_orientation(self):
        decoder = ViTCQueryConditionedUNetDecoder(32, 3, (101, 101))
        coordinates = decoder.coordinate_grid[0]

        torch.testing.assert_close(coordinates[:, 50, 50], torch.tensor([0.0, 0.0]))
        torch.testing.assert_close(coordinates[:, 50, 0], torch.tensor([-1.0, 0.0]))
        torch.testing.assert_close(coordinates[:, 50, 100], torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(coordinates[:, 0, 50], torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(coordinates[:, 100, 50], torch.tensor([0.0, -1.0]))
        self.assertNotIn("coordinate_grid", decoder.state_dict())

    def test_categorical_loss_matches_flattened_heatmaps(self):
        batch_size, num_timesteps, d_model = 2, 3, 32
        layout = StepSequenceLayout((2, 2))
        model = self._model(layout, LinearCellDecoder(d_model, (3, 3)))
        targets = torch.tensor([[0, 1, 2], [3, 4, 5]])
        loss_mask = torch.tensor([[True, True, False], [True, False, False]])
        batch = {
            "sequence": torch.randn(
                batch_size,
                layout.sequence_length(num_timesteps),
                d_model,
            ),
            "movement_features": torch.zeros(batch_size, num_timesteps, 5),
            "target_loc_rowmajor": targets,
            "real_mask": loss_mask,
        }
        out = forward_batch(model, batch, torch.device("cpu"))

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

        final_out = forward_batch(
            model,
            batch,
            torch.device("cpu"),
            loss_final_only=True,
        )
        final_mask = torch.tensor(
            [[False, True, False], [True, False, False]]
        )
        final_loss = F.cross_entropy(
            final_out["next_step_logits"][final_mask], targets[final_mask]
        )
        torch.testing.assert_close(final_out["loss"], final_loss)

        capped_batch = dict(batch)
        capped_batch["real_mask"] = torch.tensor(
            [[True, True, True], [True, True, False]]
        )
        capped_batch["loss_boundary_mask"] = torch.tensor(
            [[True, True, True], [False, True, False]]
        )
        capped_mask = torch.tensor(
            [[False, True, True], [False, True, False]]
        )
        capped_out = forward_batch(
            model,
            capped_batch,
            torch.device("cpu"),
            loss_last_n=2,
        )
        torch.testing.assert_close(capped_out["loss_mask"], capped_mask)
        capped_loss = F.cross_entropy(
            capped_out["next_step_logits"][capped_mask], targets[capped_mask]
        )
        torch.testing.assert_close(capped_out["loss"], capped_loss)

    def test_current_and_future_targets_do_not_leak(self):
        base, changed, hidden = self._causal_outputs(
            torch.tensor([[0, 1, 2]]),
            torch.tensor([[0, 288, 287]]),
        )
        base_images = self._image_states(hidden[0])
        changed_images = self._image_states(hidden[1])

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
        base, changed, hidden = self._causal_outputs(
            torch.tensor([[0, 1, 2]]),
            torch.tensor([[288, 1, 2]]),
        )
        base_images = self._image_states(hidden[0])
        changed_images = self._image_states(hidden[1])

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
        layout = StepSequenceLayout((2, 2))
        model = self._model(layout, LinearCellDecoder(32, (5, 5)))
        sequence = torch.randn(1, layout.sequence_length(2), 32)
        out = model(
            {
                "sequence": sequence,
                "movement_features": torch.zeros(1, 2, 5),
            }
        )
        self.assertIsInstance(model.decoder, LinearCellDecoder)
        self.assertFalse(model.decoder.requires_spatial_features)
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
            build_model(dataset, None, args, torch.device("cpu"))

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = f"{directory}/version2.pt"
            torch.save({"checkpoint_version": 2}, checkpoint_path)
            with self.assertRaisesRegex(ValueError, "unsupported checkpoint format"):
                load_checkpoint(checkpoint_path)


if __name__ == "__main__":
    unittest.main()
