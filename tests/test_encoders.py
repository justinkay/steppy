import copy
import math
import tempfile
import unittest
from itertools import islice
from types import SimpleNamespace

import torch
import torch.nn as nn
from movebench.geometry import LOCAL_GEOMETRY

from step_lvm.data import ALIGNED_HORIZONS
from step_lvm.decoder import (
    CategoricalMovementDecoder,
    LinearCellDecoder,
    MovementKernelDecoder,
)
from step_lvm.encoder import TrajectoryEncoder
from step_lvm.model import AlignedHorizonSteppy, Steppy, build_transformer_encoder
from step_lvm.sequence import StepSequenceBuilder, StepSequenceLayout
from step_lvm.training import (
    CHECKPOINT_VERSION,
    aligned_horizon_view,
    build_model,
    forward_aligned_batch,
    forward_batch,
    load_checkpoint,
    restore_checkpoint,
    save_checkpoint,
    shuffled_batches,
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
    next_location_encoding="movement",
    num_filters=2,
    sequence_len=2,
):
    return SimpleNamespace(
        encoder=encoder,
        decoder=decoder,
        image_stem=image_stem,
        next_location_encoding=next_location_encoding,
        vit_patch_size=16,
        num_filters=num_filters,
        movement_filter_bank=[f"gamma/von_mises={num_filters}"],
        movement_length_units="pixels",
        movement_length_parameterization="softplus",
        sequence_len=sequence_len,
        n_heads=12,
        n_layers=1,
        mlp_ratio=2,
        dropout=0.0,
    )


def make_batch(output_hw, *, include_environment, batch_size=1, timesteps=2):
    height, width = output_hw
    movement = torch.zeros(batch_size, timesteps, 5)
    movement[..., 1] = 1
    movement[..., 3] = 1
    next_location = torch.zeros(batch_size, timesteps, 3)
    next_location[..., 2] = 1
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
        "next_location_features": next_location,
        "step_duration_features": torch.zeros(
            batch_size,
            timesteps,
            1,
        ),
        "scale_features": torch.zeros(batch_size, 1),
        "horizon_features": torch.zeros(batch_size, 1),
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


def make_aligned_batch(output_hw, *, batch_size=1, endpoints=3, timesteps=2):
    endpoint_mask = torch.ones(batch_size, endpoints, dtype=torch.bool)
    contexts = {}
    targets = {}
    hours = {"1h": 1, "12h": 12, "1d": 24, "7d": 168}
    for horizon_index, horizon in enumerate(ALIGNED_HORIZONS):
        flat = make_batch(
            output_hw,
            include_environment=False,
            batch_size=batch_size * endpoints,
            timesteps=timesteps,
        )
        context = {
            key: value.reshape(batch_size, endpoints, *value.shape[1:])
            for key, value in flat.items()
        }
        context["time_features"] = (
            context["time_features"] + horizon_index
        )
        context["context_available"] = endpoint_mask.clone()
        context["horizon_features"].fill_(math.log(hours[horizon]))
        context["target_loc_rowmajor"][:, :, -1] = 0
        context["next_location_features"][:, :, -1] = 0
        context["step_duration_features"][:, :, -1] = 0
        contexts[horizon] = context
        target_loc = (
            torch.arange(batch_size * endpoints).reshape(batch_size, endpoints)
            + horizon_index
        ) % (output_hw[0] * output_hw[1])
        targets[horizon] = {
            "target_valid": endpoint_mask.clone(),
            "target_loc_rowmajor": target_loc,
            "target_xy_m": torch.zeros(batch_size, endpoints, 2),
            "next_location_features": torch.zeros(batch_size, endpoints, 3),
            "step_duration_features": torch.zeros(batch_size, endpoints, 1),
            "point_id_end": target_loc + 100,
            "timestamp_end_ns": target_loc + 1_000,
        }
    point_ids = torch.arange(batch_size * endpoints).reshape(
        batch_size, endpoints
    )
    return {
        "horizons": ALIGNED_HORIZONS,
        "endpoint_mask": endpoint_mask,
        "point_id_start": point_ids,
        "timestamp_ns": point_ids * 10,
        "study_id": [["study"] * endpoints for _ in range(batch_size)],
        "individual_id": [["animal"] * endpoints for _ in range(batch_size)],
        "contexts": contexts,
        "targets": targets,
    }


def make_trajectory_encoder(
    d_model=32, timesteps=3, next_location_encoding="movement"
):
    layout = StepSequenceLayout((0, 0))
    return TrajectoryEncoder(
        StepSequenceBuilder(
            d_model=d_model,
            layout=layout,
            mask_hw=(17, 17),
            max_timesteps=timesteps,
            num_taxonomy_nodes=8,
            next_location_encoding=next_location_encoding,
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
        state = encoder.state_dict()

        self.assertEqual(out.sequence.shape, (1, 14, 32))
        torch.testing.assert_close(
            encoder.layout.step_query_positions(3, out.sequence.device),
            torch.tensor([4, 8, 12]),
        )
        self.assertEqual(encoder.layout.num_image_tokens, 0)
        self.assertNotIn(
            "sequence_builder.img_row_embed.weight",
            state,
        )
        self.assertNotIn(
            "sequence_builder.img_col_embed.weight",
            state,
        )
        self.assertIn("sequence_builder.next_location_proj.weight", state)
        for table in ("loc_token", "loc_row", "loc_col"):
            self.assertNotIn(f"sequence_builder.{table}_embed.weight", state)

    def test_categorical_trajectory_sequence_layout(self):
        encoder = make_trajectory_encoder(
            next_location_encoding="categorical"
        )
        batch = make_batch(
            (17, 17),
            include_environment=False,
            timesteps=3,
        )

        out = encoder(batch)
        state = encoder.state_dict()

        self.assertEqual(out.sequence.shape, (1, 14, 32))
        torch.testing.assert_close(
            encoder.layout.step_query_positions(3, out.sequence.device),
            torch.tensor([4, 8, 12]),
        )
        self.assertNotIn("sequence_builder.next_location_proj.weight", state)
        for table in ("loc_token", "loc_row", "loc_col"):
            self.assertIn(f"sequence_builder.{table}_embed.weight", state)

    def _assert_trajectory_causality(self, encoding):
        torch.manual_seed(0)
        encoder = make_trajectory_encoder(
            next_location_encoding=encoding
        )
        model = Steppy(
            encoder,
            build_transformer_encoder(
                d_model=32,
                n_heads=4,
                n_layers=2,
                mlp_ratio=2,
                layout=encoder.layout,
                dropout=0.0,
            ),
            MovementKernelDecoder(32, (17, 17), ["gamma/von_mises=2"]),
        ).eval()

        def predict(targets):
            batch = make_batch(
                (17, 17),
                include_environment=False,
                timesteps=3,
            )
            if encoding == "categorical":
                batch["target_loc_rowmajor"] = targets
            else:
                batch["next_location_features"] = (
                    targets.float().unsqueeze(-1).expand(-1, -1, 3)
                )
            return model(batch)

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

    def test_trajectory_causality(self):
        for encoding in ("movement", "categorical"):
            with self.subTest(encoding=encoding):
                self._assert_trajectory_causality(encoding)

    def test_unified_horizon_token_conditions_queries_and_trains(self):
        dataset = SimpleNamespace(band_ids=["band"], output_hw=(9, 9))
        args = make_args("trajectory", "movement", sequence_len=4)
        args.timescales = ["1h", "12h", "1d", "7d"]
        args.sequence_lens = {"1h": 4, "12h": 3, "1d": 2, "7d": 1}
        model = build_model(dataset, FakeTaxonomy(), args, torch.device("cpu"))
        model.eval()
        batch = make_batch(
            (9, 9), include_environment=False, batch_size=2, timesteps=3
        )

        self.assertEqual(model.layout.PREFIX_LEN, 3)
        self.assertEqual(model.layout.sequence_length(3), 15)
        torch.testing.assert_close(
            model.layout.step_query_positions(3, torch.device("cpu")),
            torch.tensor([5, 9, 13]),
        )
        builder = model.encoder.sequence_builder
        self.assertEqual(builder.type_embed.num_embeddings, 8)
        self.assertTrue(builder.horizon_conditioning)

        with torch.no_grad():
            one_hour = model(batch)["query_hidden"].clone()
            batch["horizon_features"].fill_(math.log(168.0))
            seven_day = model(batch)["query_hidden"]
        self.assertGreater(float((one_hour - seven_day).abs().max()), 0)

        out = forward_batch(model, batch, torch.device("cpu"))
        out["loss"].backward()
        gradient = builder.horizon_proj.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0)

    @torch.random.fork_rng()
    def test_aligned_horizons_share_causal_queries_and_train_valid_origins(self):
        torch.manual_seed(0)
        dataset = SimpleNamespace(band_ids=["band"], output_hw=(9, 9))
        args = make_args("trajectory", "movement", sequence_len=3)
        args.timescales = list(ALIGNED_HORIZONS)
        args.sequence_lens = {horizon: 3 for horizon in ALIGNED_HORIZONS}
        args.aligned_horizons = True
        model = build_model(dataset, FakeTaxonomy(), args, torch.device("cpu"))
        model.eval()
        batch = make_aligned_batch((9, 9))
        batch["targets"]["7d"]["target_valid"][0, 1] = False

        with torch.no_grad():
            base = model(batch)
        self.assertIsInstance(model, AlignedHorizonSteppy)
        self.assertEqual(base["query_hidden"].shape, (1, 3, 4, 768))
        self.assertEqual(base["next_step_logits"].shape, (1, 3, 4, 81))

        changed_invalid = copy.deepcopy(batch)
        changed_invalid["contexts"]["7d"]["time_features"][0, 1, -1, 0] = 9
        with torch.no_grad():
            invalid_out = model(changed_invalid)
        self.assertGreater(
            float(
                (
                    base["next_step_logits"][0, 1, 0]
                    - invalid_out["next_step_logits"][0, 1, 0]
                )
                .abs()
                .max()
            ),
            0,
        )
        unavailable = copy.deepcopy(batch)
        unavailable["contexts"]["7d"]["context_available"][0, 1] = False
        unavailable["targets"]["7d"]["target_valid"][0, 1] = True
        with torch.no_grad():
            unavailable_base = model(unavailable)

        changed_unavailable = copy.deepcopy(unavailable)
        for key in (
            "time_features",
            "movement_features",
            "scale_features",
        ):
            changed_unavailable["contexts"]["7d"][key][0, 1] = float("nan")
        with torch.no_grad():
            unavailable_changed = model(changed_unavailable)

        torch.testing.assert_close(
            unavailable_base["next_step_logits"],
            unavailable_changed["next_step_logits"],
            rtol=0,
            atol=0,
        )
        self.assertTrue(
            torch.isfinite(unavailable_changed["next_step_logits"]).all()
        )
        self.assertFalse(
            unavailable_changed["next_step_logits"][0, 1, 3].any()
        )
        unavailable_out = forward_aligned_batch(
            model, changed_unavailable, torch.device("cpu")
        )
        self.assertFalse(unavailable_out["loss_mask"][0, 1, 3])
        self.assertTrue(torch.isfinite(unavailable_out["loss"]))

        changed_future = copy.deepcopy(batch)
        changed_future["contexts"]["12h"]["time_features"][0, 2] = 20
        with torch.no_grad():
            future_out = model(changed_future)
        torch.testing.assert_close(
            base["next_step_logits"][:, :2],
            future_out["next_step_logits"][:, :2],
            rtol=0,
            atol=0,
        )

        changed_query_target = copy.deepcopy(batch)
        changed_query_target["contexts"]["1d"]["target_loc_rowmajor"][
            :, :, -1
        ] = 80
        changed_query_target["contexts"]["1d"]["next_location_features"][
            :, :, -1
        ] = 10
        changed_query_target["contexts"]["1d"]["step_duration_features"][
            :, :, -1
        ] = 10
        with torch.no_grad():
            target_out = model(changed_query_target)
        torch.testing.assert_close(
            base["next_step_logits"],
            target_out["next_step_logits"],
            rtol=0,
            atol=0,
        )

        out = forward_aligned_batch(model, batch, torch.device("cpu"))
        expected_mask = torch.stack(
            [
                batch["targets"][horizon]["target_valid"]
                for horizon in ALIGNED_HORIZONS
            ],
            dim=2,
        )
        torch.testing.assert_close(out["loss_mask"], expected_mask)
        self.assertEqual(int(out["loss_mask"].sum()), 11)
        self.assertEqual(set(out["losses"]), set(ALIGNED_HORIZONS))
        selected_batch, selected_out = aligned_horizon_view(batch, out, "7d")
        self.assertEqual(selected_batch["real_mask"].shape, (2, 1))
        self.assertEqual(selected_out["next_step_logits"].shape, (2, 1, 81))

        out["loss"].backward()
        gradient = model.horizon_transformer.layers[
            0
        ].self_attn.in_proj_weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0)

    def test_movement_forward_batch_trains_every_timestep(self):
        dataset = SimpleNamespace(
            band_ids=["band"],
            output_hw=(9, 9),
        )
        args = make_args(
            "trajectory",
            "movement",
            sequence_len=4,
        )
        model = build_model(
            dataset,
            FakeTaxonomy(),
            args,
            torch.device("cpu"),
        )
        self.assertIsInstance(model, Steppy)
        self.assertEqual(
            tuple(name for name, _ in model.named_children()),
            ("encoder", "transformer", "decoder"),
        )
        batch = make_batch(
            (9, 9),
            include_environment=False,
            batch_size=2,
            timesteps=3,
        )

        out = forward_batch(model, batch, torch.device("cpu"))
        out["loss"].backward()

        self.assertEqual(out["next_step_logits"].shape, (2, 3, 81))
        self.assertEqual(out["next_step_heatmaps"].shape, (2, 3, 9, 9))
        self.assertTrue(torch.isfinite(out["loss"]))
        gradient = model.decoder.parameter_head.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0)

    def test_heterogeneous_movement_bank_trains_through_model(self):
        dataset = SimpleNamespace(band_ids=["band"], output_hw=(9, 9))
        args = make_args("trajectory", "movement", sequence_len=3)
        args.movement_filter_bank = [
            "gamma/von_mises=2",
            "weibull/wrapped_cauchy=1",
            "gaussian=1",
            "student_t=1",
            "stay=1",
        ]
        model = build_model(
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

        out = forward_batch(model, batch, torch.device("cpu"))
        out["loss"].backward()

        self.assertEqual(model.decoder.num_filters, 6)
        self.assertEqual(
            [group.name for group in model.decoder.filter_bank],
            [
                specification.rsplit("=", 1)[0]
                for specification in args.movement_filter_bank
            ],
        )
        self.assertEqual(out["next_step_logits"].shape, (2, 3, 81))
        self.assertTrue(torch.isfinite(out["loss"]))
        gradient = model.decoder.parameter_head.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())

    def test_meter_decoder_receives_scale_for_every_timestep(self):
        dataset = SimpleNamespace(
            band_ids=["band"],
            output_hw=(9, 9),
            chips=[SimpleNamespace(pixel_size_m=100.0)],
        )
        args = make_args(
            "trajectory",
            "movement",
            sequence_len=3,
        )
        args.movement_length_units = "meters"
        args.movement_length_parameterization = "log-mean"
        model = build_model(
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
        batch["scale_features"] = torch.tensor(
            [[math.log(100.0)], [math.log(250.0)]]
        )
        captured = []

        def capture_scale(_, inputs):
            captured.append(inputs[0].log_meters_per_pixel)

        handle = model.decoder.register_forward_pre_hook(capture_scale)
        with torch.no_grad():
            model(batch)
        handle.remove()

        torch.testing.assert_close(
            captured[0].exp().flatten(),
            torch.tensor([100.0, 100.0, 100.0, 250.0, 250.0, 250.0]),
        )
        self.assertEqual(model.decoder.length_units, "meters")
        self.assertEqual(model.decoder.length_parameterization, "log-mean")

    def test_movement_wta_loss_matches_winner_component_objective(self):
        dataset = SimpleNamespace(
            band_ids=["band"],
            output_hw=(9, 9),
        )
        model = build_model(
            dataset,
            FakeTaxonomy(),
            make_args("trajectory", "movement", sequence_len=4),
            torch.device("cpu"),
        )
        batch = make_batch(
            (9, 9),
            include_environment=False,
            batch_size=2,
            timesteps=3,
        )
        batch["real_mask"][1, 2] = False

        out = forward_batch(
            model,
            batch,
            torch.device("cpu"),
            movement_wta_loss=True,
        )

        self.assertEqual(out["target_component_log_probs"].shape, (2, 3, 2))
        self.assertEqual(out["log_mixture"].shape, (2, 3, 2))
        loss_mask = batch["real_mask"]
        target_log_probs = out["target_component_log_probs"][loss_mask]
        winners = target_log_probs.argmax(dim=1, keepdim=True)
        expected = -(
            target_log_probs.gather(1, winners)
            + out["log_mixture"][loss_mask].gather(1, winners)
        ).mean()
        torch.testing.assert_close(out["loss"], expected)

        out["loss"].backward()
        gradient = model.decoder.parameter_head.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0)

    def test_invalid_incoming_geometry_is_finite(self):
        dataset = SimpleNamespace(band_ids=["band"], output_hw=(9, 9))
        for decoder in ("movement", "categorical_movement"):
            with self.subTest(decoder=decoder):
                model = build_model(
                    dataset,
                    FakeTaxonomy(),
                    make_args("trajectory", decoder),
                    torch.device("cpu"),
                )
                batch = make_batch(
                    (9, 9), include_environment=False, timesteps=2
                )
                batch["movement_features"].zero_()
                batch["movement_features"][..., 4] = torch.log(
                    torch.tensor(13.0)
                )
                batch["next_location_features"].zero_()
                batch["next_location_features"][..., 0] = torch.log1p(
                    torch.tensor(5.0)
                )

                out = forward_batch(model, batch, torch.device("cpu"))

                self.assertTrue(torch.isfinite(out["next_step_logits"]).all())
                self.assertTrue(torch.isfinite(out["loss"]))

    def test_encoder_decoder_compatibility_matrix(self):
        taxonomy = FakeTaxonomy()
        configurations = [
            (encoding, *configuration)
            for encoding in ("movement", "categorical")
            for configuration in (
                ("trajectory", "linear", "vitc", (17, 17)),
                ("trajectory", "movement", "vitc", (17, 17)),
                ("trajectory", "categorical_movement", "vitc", (17, 17)),
                ("spatial", "linear", "vitc", (17, 17)),
                ("spatial", "movement", "vitc", (17, 17)),
                ("spatial", "movement", "vit_patch", (16, 16)),
                ("spatial", "categorical_movement", "vitc", (17, 17)),
                ("spatial", "categorical_movement", "vit_patch", (16, 16)),
                ("spatial", "unet", "vitc", (17, 17)),
            )
        ]
        for encoding, encoder, decoder, image_stem, output_hw in configurations:
            with self.subTest(
                encoding=encoding,
                encoder=encoder,
                decoder=decoder,
                image_stem=image_stem,
            ):
                dataset = SimpleNamespace(
                    band_ids=["band"],
                    output_hw=output_hw,
                )
                model = build_model(
                    dataset,
                    taxonomy,
                    make_args(
                        encoder,
                        decoder,
                        image_stem=image_stem,
                        next_location_encoding=encoding,
                        sequence_len=3,
                    ),
                    torch.device("cpu"),
                )
                self.assertIsInstance(model, Steppy)
                self.assertEqual(
                    tuple(name for name, _ in model.named_children()),
                    ("encoder", "transformer", "decoder"),
                )
                self.assertIs(model.layout, model.encoder.layout)
                if decoder == "categorical_movement":
                    self.assertIsInstance(model.decoder, CategoricalMovementDecoder)
                    self.assertFalse(model.decoder.requires_spatial_features)
                batch = make_batch(
                    output_hw,
                    include_environment=encoder == "spatial",
                )
                out = forward_batch(
                    model,
                    batch,
                    torch.device("cpu"),
                )
                self.assertEqual(
                    out["next_step_logits"].shape,
                    (1, 2, output_hw[0] * output_hw[1]),
                )
                self.assertEqual(
                    out["next_step_heatmaps"].shape,
                    (1, 2, *output_hw),
                )
                self.assertTrue(torch.isfinite(out["loss"]))
                if decoder == "categorical_movement":
                    out["loss"].backward()
                    gradient = model.decoder.parameter_head.weight.grad
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(float(gradient.abs().sum()), 0)

        dataset = SimpleNamespace(
            band_ids=["band"],
            output_hw=(17, 17),
        )
        with self.assertRaisesRegex(
            ValueError,
            "decoder 'unet' requires encoder 'spatial'",
        ):
            build_model(
                dataset,
                taxonomy,
                make_args("trajectory", "unet"),
                torch.device("cpu"),
            )
        with self.assertRaisesRegex(
            ValueError,
            "decoder 'unet' requires image_stem 'vitc'",
        ):
            build_model(
                dataset,
                taxonomy,
                make_args(
                    "spatial",
                    "unet",
                    image_stem="vit_patch",
                ),
                torch.device("cpu"),
            )
        for decoder in ("movement", "categorical_movement"):
            with self.subTest(decoder=decoder), self.assertRaisesRegex(
                ValueError,
                "(movement filter counts|num_filters) must be positive",
            ):
                build_model(
                    dataset,
                    taxonomy,
                    make_args(
                        "trajectory",
                        decoder,
                        num_filters=0,
                    ),
                    torch.device("cpu"),
                )

    def test_categorical_linear_weights_are_tied(self):
        torch.manual_seed(0)
        expected_weight = nn.Linear(4, 9).weight.detach().clone()
        classifier_weight = nn.Parameter(torch.empty_like(expected_weight))
        torch.manual_seed(0)
        decoder = LinearCellDecoder(
            4,
            (3, 3),
            classifier_weight=classifier_weight,
        )
        self.assertIs(decoder.classifier.weight, classifier_weight)
        torch.testing.assert_close(classifier_weight, expected_weight)

        dataset = SimpleNamespace(band_ids=["band"], output_hw=(101, 101))
        model = build_model(
            dataset,
            FakeTaxonomy(),
            make_args(
                "trajectory",
                "linear",
                next_location_encoding="categorical",
            ),
            torch.device("cpu"),
        )
        shared = model.encoder.sequence_builder.loc_token_embed.weight
        classifier = model.decoder.classifier.weight

        self.assertIs(classifier, shared)
        self.assertEqual(classifier.data_ptr(), shared.data_ptr())
        model.double()
        shared = model.encoder.sequence_builder.loc_token_embed.weight
        self.assertIs(model.decoder.classifier.weight, shared)
        self.assertEqual(shared.dtype, torch.float64)
        model.float()
        shared = model.encoder.sequence_builder.loc_token_embed.weight
        self.assertIs(model.decoder.classifier.weight, shared)
        self.assertEqual(shared.dtype, torch.float32)

        parameters = list(model.parameters())
        self.assertEqual(sum(value is shared for value in parameters), 1)
        self.assertEqual(shared.numel(), 7_834_368)
        unique_count = sum(value.numel() for value in parameters)
        hypothetical_untied_count = unique_count + shared.numel()
        self.assertEqual(
            hypothetical_untied_count - unique_count,
            7_834_368,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer_parameters = [
            value
            for group in optimizer.param_groups
            for value in group["params"]
        ]
        self.assertEqual(
            sum(value is shared for value in optimizer_parameters), 1
        )
        batch = make_batch(
            (101, 101), include_environment=False, timesteps=2
        )
        before = shared.detach().clone()
        out = forward_batch(model, batch, torch.device("cpu"))
        out["loss"].backward()
        self.assertTrue(torch.isfinite(shared.grad).all())
        self.assertGreater(float(shared.grad.abs().sum()), 0)
        optimizer.step()
        self.assertIs(
            model.encoder.sequence_builder.loc_token_embed.weight,
            model.decoder.classifier.weight,
        )
        self.assertFalse(torch.equal(shared, before))

    def test_shuffled_batches_resume_at_global_step(self):
        uninterrupted = list(islice(shuffled_batches(range(10), 4, 7, 0), 8))
        resumed = list(islice(shuffled_batches(range(10), 4, 7, 5), 3))

        self.assertEqual(resumed, uninterrupted[5:])

    def test_version11_checkpoint_round_trips_both_encodings(self):
        taxonomy = FakeTaxonomy()
        self.assertEqual(CHECKPOINT_VERSION, 11)

        with tempfile.TemporaryDirectory() as directory:
            for encoding, decoder in (
                ("movement", "movement"),
                ("movement", "categorical_movement"),
                ("categorical", "linear"),
            ):
                with self.subTest(encoding=encoding, decoder=decoder):
                    encoder = "trajectory"
                    torch.manual_seed(0)
                    dataset = SimpleNamespace(
                        band_ids=["band"],
                        output_hw=(17, 17),
                    )
                    args = make_args(
                        encoder,
                        decoder,
                        sequence_len=2,
                        next_location_encoding=encoding,
                    )
                    if decoder == "movement":
                        args.movement_filter_bank = [
                            "gamma/von_mises=1",
                            "student_t=1",
                            "stay=1",
                        ]
                    batch = make_batch(
                        (17, 17),
                        include_environment=False,
                        timesteps=1,
                    )
                    model = build_model(
                        dataset,
                        taxonomy,
                        args,
                        torch.device("cpu"),
                    )
                    if encoding == "categorical":
                        self.assertIs(
                            model.encoder.sequence_builder.loc_token_embed.weight,
                            model.decoder.classifier.weight,
                        )

                    optimizer = torch.optim.AdamW(
                        model.parameters(),
                        lr=1e-3,
                    )
                    out = forward_batch(
                        model,
                        batch,
                        torch.device("cpu"),
                    )
                    out["loss"].backward()
                    optimizer.step()
                    if encoding == "categorical":
                        self.assertIs(
                            model.encoder.sequence_builder.loc_token_embed.weight,
                            model.decoder.classifier.weight,
                        )
                    model.eval()
                    with torch.no_grad():
                        expected = forward_batch(
                            model,
                            batch,
                            torch.device("cpu"),
                        )["next_step_logits"]

                    checkpoint_path = f"{directory}/{encoding}_{decoder}.pt"
                    config = {
                        "encoder": encoder,
                        "decoder": decoder,
                        "next_location_encoding": encoding,
                        "num_filters": 2,
                        "movement_filter_bank": args.movement_filter_bank,
                        "movement_wta_loss": False,
                    }
                    save_checkpoint(
                        checkpoint_path,
                        model,
                        optimizer,
                        taxonomy,
                        config,
                        step=1,
                        train_dataset_size=1,
                    )
                    _, checkpoint = load_checkpoint(checkpoint_path)
                    self.assertEqual(
                        set(checkpoint),
                        {
                            "checkpoint_version",
                            "geometry",
                            "step",
                            "train_dataset_size",
                            "torch_rng_state",
                            "cuda_rng_states",
                            "config",
                            "taxonomy",
                            "optimizer",
                            "model",
                        },
                    )
                    self.assertEqual(
                        checkpoint["checkpoint_version"], CHECKPOINT_VERSION
                    )
                    self.assertEqual(checkpoint["step"], 1)
                    self.assertEqual(checkpoint["train_dataset_size"], 1)
                    self.assertEqual(checkpoint["geometry"], LOCAL_GEOMETRY)
                    self.assertEqual(
                        checkpoint["config"],
                        {**config, "geometry": LOCAL_GEOMETRY},
                    )
                    self.assertEqual(checkpoint["taxonomy"], taxonomy.to_dict())
                    self.assertNotIn("encoder", checkpoint)
                    self.assertNotIn("step_lvm_model", checkpoint)

                    restored_model = build_model(
                        dataset,
                        taxonomy,
                        args,
                        torch.device("cpu"),
                    )
                    restored_shared = (
                        restored_model.encoder.sequence_builder.loc_token_embed.weight
                        if encoding == "categorical"
                        else None
                    )
                    if restored_shared is not None:
                        self.assertIs(
                            restored_model.decoder.classifier.weight,
                            restored_shared,
                        )
                    restored_optimizer = torch.optim.AdamW(
                        restored_model.parameters(),
                        lr=1e-3,
                    )
                    restore_checkpoint(
                        checkpoint,
                        restored_model,
                        restored_optimizer,
                    )
                    if restored_shared is not None:
                        self.assertIs(
                            restored_model.decoder.classifier.weight,
                            restored_shared,
                        )
                    restored_model.eval()
                    with torch.no_grad():
                        actual = forward_batch(
                            restored_model,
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

            version10_path = f"{directory}/version10.pt"
            torch.save(
                {
                    "checkpoint_version": 10,
                    "geometry": LOCAL_GEOMETRY,
                    "config": {"geometry": LOCAL_GEOMETRY},
                },
                version10_path,
            )
            _, version10 = load_checkpoint(version10_path)
            self.assertEqual(version10["checkpoint_version"], 10)

            version9_path = f"{directory}/version9.pt"
            torch.save(
                {"checkpoint_version": 9},
                version9_path,
            )
            with self.assertRaisesRegex(
                ValueError,
                "unsupported checkpoint format",
            ):
                load_checkpoint(version9_path)

            wrong_geometry_path = f"{directory}/wrong_geometry.pt"
            torch.save(
                {
                    "checkpoint_version": CHECKPOINT_VERSION,
                    "geometry": "legacy",
                    "config": {"geometry": "legacy"},
                },
                wrong_geometry_path,
            )
            with self.assertRaisesRegex(ValueError, "geometry mismatch"):
                load_checkpoint(wrong_geometry_path)


if __name__ == "__main__":
    unittest.main()
