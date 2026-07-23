import tempfile
import unittest
from types import SimpleNamespace

import torch

from step_lvm.encoder import (
    TrajectoryEncoder,
    StepLVMSpacetimeEmbedding,
    make_step_lvm_attention_mask,
)
from step_lvm.model import StepLVMAutoregressiveTransformer
from step_lvm.training import (
    CHECKPOINT_VERSION,
    MODEL_KEYS,
    build_model_parts,
    forward_batch,
    load_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)


class FakeTaxonomy:
    num_nodes = 8

    def to_dict(self):
        return {"num_nodes": self.num_nodes}


def make_args(
    encoder,
    decoder,
    *,
    image_stem="vitc",
    num_filters=2,
    sequence_len=2,
):
    return SimpleNamespace(
        encoder=encoder,
        decoder=decoder,
        image_stem=image_stem,
        vit_patch_size=16,
        num_filters=num_filters,
        sequence_len=sequence_len,
        n_heads=12,
        n_layers=1,
        mlp_ratio=2,
        dropout=0.0,
    )


def make_batch(output_hw, *, include_environment, batch_size=1, timesteps=2):
    height, width = output_hw
    movement = torch.zeros(batch_size, timesteps, 4)
    movement[..., 1] = 1
    batch = {
        "target_loc_rowmajor": (
            torch.arange(batch_size * timesteps).reshape(
                batch_size,
                timesteps,
            )
            % (height * width)
        ),
        "real_mask": torch.ones(
            batch_size,
            timesteps,
            dtype=torch.bool,
        ),
        "time_features": torch.zeros(batch_size, timesteps, 4),
        "movement_features": movement,
        "step_duration_features": torch.zeros(
            batch_size,
            timesteps,
            1,
        ),
        "scale_features": torch.zeros(batch_size, 1),
        "taxon_node_ids": torch.zeros(
            batch_size,
            7,
            dtype=torch.long,
        ),
    }
    if include_environment:
        batch["x"] = torch.zeros(
            batch_size,
            timesteps,
            1,
            height,
            width,
        )
        batch["map_valid"] = torch.ones(
            batch_size,
            timesteps,
            1,
            height,
            width,
            dtype=torch.bool,
        )
    return batch


def make_trajectory_encoder(d_model=32, timesteps=3):
    return TrajectoryEncoder(
        StepLVMSpacetimeEmbedding(
            d_model=d_model,
            image_grid_hw=(0, 0),
            mask_hw=(17, 17),
            max_timesteps=timesteps,
            num_taxonomy_nodes=8,
        )
    ).eval()


class EncoderIntegrationTest(unittest.TestCase):
    def test_trajectory_sequence_layout(self):
        encoder = make_trajectory_encoder()
        batch = make_batch(
            (17, 17),
            include_environment=False,
            timesteps=3,
        )

        out = encoder(batch)

        self.assertEqual(out["sequence"].shape, (1, 14, 32))
        torch.testing.assert_close(
            out["step_query_positions"],
            torch.tensor([4, 8, 12]),
        )
        self.assertEqual(encoder.num_image_tokens, 0)
        self.assertNotIn(
            "sequence_builder.img_row_embed.weight",
            encoder.state_dict(),
        )
        self.assertNotIn(
            "sequence_builder.img_col_embed.weight",
            encoder.state_dict(),
        )

    def test_trajectory_causality(self):
        torch.manual_seed(0)
        encoder = make_trajectory_encoder()
        model = StepLVMAutoregressiveTransformer(
            d_model=32,
            n_heads=4,
            n_layers=2,
            mlp_ratio=2,
            mask_hw=(17, 17),
            image_grid_hw=(0, 0),
            decoder="movement",
            input_channels=0,
            dropout=0.0,
            num_filters=2,
        ).eval()
        attention_allowed = make_step_lvm_attention_mask(
            3,
            0,
            torch.device("cpu"),
        )

        def predict(targets):
            batch = make_batch(
                (17, 17),
                include_environment=False,
                timesteps=3,
            )
            batch["target_loc_rowmajor"] = targets
            encoded = encoder(batch)
            return model(
                encoded["sequence"],
                attention_allowed,
                encoded["step_query_positions"],
                movement_features=batch["movement_features"],
            )

        with torch.no_grad():
            base = predict(torch.tensor([[0, 1, 2]]))
            current_future_changed = predict(
                torch.tensor([[0, 288, 287]])
            )
            past_changed = predict(torch.tensor([[288, 1, 2]]))

        torch.testing.assert_close(
            base["query_hidden"][:, :2],
            current_future_changed["query_hidden"][:, :2],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            base["next_step_logits"][:, :2],
            current_future_changed["next_step_logits"][:, :2],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            base["query_hidden"][:, 0],
            past_changed["query_hidden"][:, 0],
            rtol=0,
            atol=0,
        )
        self.assertGreater(
            (
                base["query_hidden"][:, 1]
                - past_changed["query_hidden"][:, 1]
            )
            .abs()
            .max()
            .item(),
            0,
        )
        self.assertGreater(
            (
                base["next_step_logits"][:, 1]
                - past_changed["next_step_logits"][:, 1]
            )
            .abs()
            .max()
            .item(),
            0,
        )

    def test_movement_forward_batch_trains_every_timestep(self):
        dataset = SimpleNamespace(
            band_ids=["band"],
            output_hw=(9, 9),
        )
        args = make_args(
            "trajectory",
            "movement",
            sequence_len=3,
        )
        parts = build_model_parts(
            dataset,
            FakeTaxonomy(),
            args,
            torch.device("cpu"),
        )
        batch = make_batch(
            (9, 9),
            include_environment=False,
            batch_size=2,
            timesteps=3,
        )

        out = forward_batch(parts, batch, torch.device("cpu"))
        out["loss"].backward()

        self.assertEqual(out["next_step_logits"].shape, (2, 3, 81))
        self.assertEqual(out["next_step_heatmaps"].shape, (2, 3, 9, 9))
        self.assertTrue(torch.isfinite(out["loss"]))
        gradient = parts[
            "step_lvm_model"
        ].decoder.parameter_head.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0)

    def test_encoder_decoder_compatibility_matrix(self):
        taxonomy = FakeTaxonomy()
        configurations = [
            ("trajectory", "linear", "vitc", (17, 17)),
            ("trajectory", "movement", "vitc", (17, 17)),
            ("spatial", "linear", "vitc", (17, 17)),
            ("spatial", "movement", "vitc", (17, 17)),
            ("spatial", "movement", "vit_patch", (16, 16)),
            ("spatial", "unet", "vitc", (17, 17)),
        ]
        for encoder, decoder, image_stem, output_hw in configurations:
            with self.subTest(
                encoder=encoder,
                decoder=decoder,
                image_stem=image_stem,
            ):
                dataset = SimpleNamespace(
                    band_ids=["band"],
                    output_hw=output_hw,
                )
                parts = build_model_parts(
                    dataset,
                    taxonomy,
                    make_args(
                        encoder,
                        decoder,
                        image_stem=image_stem,
                    ),
                    torch.device("cpu"),
                )
                batch = make_batch(
                    output_hw,
                    include_environment=encoder == "spatial",
                )
                out = forward_batch(
                    parts,
                    batch,
                    torch.device("cpu"),
                )
                self.assertEqual(
                    out["next_step_logits"].shape,
                    (1, 2, output_hw[0] * output_hw[1]),
                )
                self.assertTrue(torch.isfinite(out["loss"]))

        dataset = SimpleNamespace(
            band_ids=["band"],
            output_hw=(17, 17),
        )
        with self.assertRaisesRegex(
            ValueError,
            "decoder 'unet' requires encoder 'spatial'",
        ):
            build_model_parts(
                dataset,
                taxonomy,
                make_args("trajectory", "unet"),
                torch.device("cpu"),
            )
        with self.assertRaisesRegex(
            ValueError,
            "decoder 'unet' requires image_stem 'vitc'",
        ):
            build_model_parts(
                dataset,
                taxonomy,
                make_args(
                    "spatial",
                    "unet",
                    image_stem="vit_patch",
                ),
                torch.device("cpu"),
            )
        with self.assertRaisesRegex(
            ValueError,
            "num_filters must be positive",
        ):
            build_model_parts(
                dataset,
                taxonomy,
                make_args(
                    "trajectory",
                    "movement",
                    num_filters=0,
                ),
                torch.device("cpu"),
            )

    def test_version4_checkpoint_round_trips_both_movement_encoders(self):
        taxonomy = FakeTaxonomy()
        self.assertEqual(CHECKPOINT_VERSION, 4)
        self.assertEqual(MODEL_KEYS, ("encoder", "step_lvm_model"))

        with tempfile.TemporaryDirectory() as directory:
            for encoder in ("trajectory", "spatial"):
                with self.subTest(encoder=encoder):
                    torch.manual_seed(0)
                    dataset = SimpleNamespace(
                        band_ids=["band"],
                        output_hw=(17, 17),
                    )
                    args = make_args(
                        encoder,
                        "movement",
                        sequence_len=1,
                    )
                    batch = make_batch(
                        (17, 17),
                        include_environment=encoder == "spatial",
                        timesteps=1,
                    )
                    parts = build_model_parts(
                        dataset,
                        taxonomy,
                        args,
                        torch.device("cpu"),
                    )
                    optimizer = torch.optim.AdamW(
                        parts.parameters(),
                        lr=1e-3,
                    )
                    out = forward_batch(
                        parts,
                        batch,
                        torch.device("cpu"),
                    )
                    out["loss"].backward()
                    optimizer.step()
                    parts.eval()
                    with torch.no_grad():
                        expected = forward_batch(
                            parts,
                            batch,
                            torch.device("cpu"),
                        )["next_step_logits"]

                    checkpoint_path = (
                        f"{directory}/{encoder}_movement.pt"
                    )
                    config = {
                        "encoder": encoder,
                        "decoder": "movement",
                        "num_filters": 2,
                    }
                    save_checkpoint(
                        checkpoint_path,
                        parts,
                        optimizer,
                        taxonomy,
                        config,
                        step=1,
                        next_epoch=0,
                        next_batch_in_epoch=0,
                        train_dataset_size=1,
                    )
                    _, checkpoint = load_checkpoint(checkpoint_path)
                    self.assertEqual(
                        checkpoint["checkpoint_version"],
                        4,
                    )
                    self.assertEqual(checkpoint["config"], config)

                    restored_parts = build_model_parts(
                        dataset,
                        taxonomy,
                        args,
                        torch.device("cpu"),
                    )
                    restored_optimizer = torch.optim.AdamW(
                        restored_parts.parameters(),
                        lr=1e-3,
                    )
                    restore_checkpoint(
                        checkpoint,
                        restored_parts,
                        restored_optimizer,
                    )
                    restored_parts.eval()
                    with torch.no_grad():
                        actual = forward_batch(
                            restored_parts,
                            batch,
                            torch.device("cpu"),
                        )["next_step_logits"]
                    torch.testing.assert_close(actual, expected)

                    saved_optimizer = optimizer.state_dict()
                    actual_optimizer = restored_optimizer.state_dict()
                    self.assertEqual(
                        actual_optimizer["param_groups"],
                        saved_optimizer["param_groups"],
                    )
                    for parameter_id, saved_state in saved_optimizer[
                        "state"
                    ].items():
                        actual_state = actual_optimizer["state"][
                            parameter_id
                        ]
                        for key, value in saved_state.items():
                            if torch.is_tensor(value):
                                torch.testing.assert_close(
                                    actual_state[key],
                                    value,
                                )
                            else:
                                self.assertEqual(
                                    actual_state[key],
                                    value,
                                )

            version3_path = f"{directory}/version3.pt"
            torch.save(
                {"checkpoint_version": 3},
                version3_path,
            )
            with self.assertRaisesRegex(
                ValueError,
                "unsupported checkpoint format",
            ):
                load_checkpoint(version3_path)


if __name__ == "__main__":
    unittest.main()
