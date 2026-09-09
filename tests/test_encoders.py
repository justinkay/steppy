import math
import tempfile
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
from movebench.geometry import LOCAL_GEOMETRY

from steppy.decoder import (
    CategoricalMovementDecoder,
    LinearCellDecoder,
    MovementKernelDecoder,
)
from steppy.model import (
    Steppy,
    TrajectoryBackbone,
    build_transformer_encoder,
)
from steppy.sequence import (
    HierarchicalTaxonEmbedding,
    StepSequenceBuilder,
    StepSequenceLayout,
)
from steppy.training import (
    CHECKPOINT_VERSION,
    build_model,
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
    decoder,
    *,
    next_location_encoding="movement",
    num_filters=2,
    sequence_len=2,
):
    return SimpleNamespace(
        decoder=decoder,
        next_location_encoding=next_location_encoding,
        num_categorical_filters=num_filters,
        movement_filter_bank=[f"gamma/von_mises={num_filters}"],
        movement_length_units="pixels",
        movement_length_parameterization="softplus",
        sequence_len=sequence_len,
        n_heads=12,
        n_layers=1,
        mlp_ratio=2,
        dropout=0.0,
    )


def make_batch(output_hw, *, batch_size=1, timesteps=2):
    height, width = output_hw
    movement = torch.zeros(batch_size, timesteps, 5)
    movement[..., 1] = 1
    movement[..., 3] = 1
    next_location = torch.zeros(batch_size, timesteps, 3)
    next_location[..., 2] = 1
    return {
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


def make_sequence_builder(
    d_model=32,
    timesteps=3,
    next_location_encoding="movement",
    taxon_rank_tokens=False,
    horizon_conditioning=False,
):
    return StepSequenceBuilder(
        d_model=d_model,
        layout=StepSequenceLayout(
            prefix_len=(7 if taxon_rank_tokens else 1) + 1 + int(horizon_conditioning)
        ),
        mask_hw=(17, 17),
        max_timesteps=timesteps,
        num_taxonomy_nodes=8,
        next_location_encoding=next_location_encoding,
        taxon_rank_tokens=taxon_rank_tokens,
        horizon_conditioning=horizon_conditioning,
    ).eval()


def build_sequence(builder, batch):
    return builder(
        batch["target_loc_rowmajor"],
        time_features=batch["time_features"],
        movement_features=batch["movement_features"],
        step_duration_features=batch["step_duration_features"],
        next_location_features=batch["next_location_features"],
        scale_features=batch["scale_features"],
        horizon_features=batch["horizon_features"],
        taxon_node_ids=batch["taxon_node_ids"],
    )


class EncoderIntegrationTest(unittest.TestCase):
    def test_trajectory_sequence_layout(self):
        builder = make_sequence_builder()
        batch = make_batch((17, 17), timesteps=3)

        sequence = build_sequence(builder, batch)
        state = builder.state_dict()

        self.assertEqual(sequence.shape, (1, 14, 32))
        torch.testing.assert_close(
            builder.layout.step_query_positions(3, sequence.device),
            torch.tensor([4, 8, 12]),
        )
        self.assertIn("next_location_proj.weight", state)
        for table in ("loc_token", "loc_row", "loc_col"):
            self.assertNotIn(f"{table}_embed.weight", state)

    def test_categorical_trajectory_sequence_layout(self):
        builder = make_sequence_builder(
            next_location_encoding="categorical"
        )
        batch = make_batch((17, 17), timesteps=3)

        sequence = build_sequence(builder, batch)
        state = builder.state_dict()

        self.assertEqual(sequence.shape, (1, 14, 32))
        torch.testing.assert_close(
            builder.layout.step_query_positions(3, sequence.device),
            torch.tensor([4, 8, 12]),
        )
        self.assertNotIn("next_location_proj.weight", state)
        for table in ("loc_token", "loc_row", "loc_col"):
            self.assertIn(f"{table}_embed.weight", state)

    def _assert_trajectory_causality(self, encoding, taxon_rank_tokens):
        torch.manual_seed(0)
        builder = make_sequence_builder(
            next_location_encoding=encoding,
            taxon_rank_tokens=taxon_rank_tokens,
            horizon_conditioning=True,
        )
        backbone = TrajectoryBackbone(
            builder,
            build_transformer_encoder(
                d_model=32,
                n_heads=4,
                n_layers=2,
                mlp_ratio=2,
                dropout=0.0,
            ),
        )
        model = Steppy(
            backbone,
            MovementKernelDecoder(32, (17, 17), ["gamma/von_mises=2"]),
        ).eval()

        def predict(targets):
            batch = make_batch(
                (17, 17),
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
            for rank_tokens in (False, True):
                with self.subTest(encoding=encoding, rank_tokens=rank_tokens):
                    self._assert_trajectory_causality(encoding, rank_tokens)

    def test_unified_horizon_token_conditions_queries_and_trains(self):
        for rank_tokens in (False, True):
            with self.subTest(rank_tokens=rank_tokens):
                dataset = SimpleNamespace(output_hw=(9, 9))
                args = make_args("movement", sequence_len=4)
                args.taxon_rank_tokens = rank_tokens
                args.timescales = ["1h", "12h", "1d", "7d"]
                args.sequence_lens = {"1h": 4, "12h": 3, "1d": 2, "7d": 1}
                model = build_model(
                    dataset, FakeTaxonomy(), args, torch.device("cpu")
                )
                model.eval()
                batch = make_batch(
                    (9, 9), batch_size=2, timesteps=3
                )

                prefix_len = 9 if rank_tokens else 3
                self.assertEqual(model.layout.PREFIX_LEN, prefix_len)
                self.assertEqual(model.layout.sequence_length(3), prefix_len + 12)
                torch.testing.assert_close(
                    model.layout.step_query_positions(3, torch.device("cpu")),
                    torch.tensor([2, 6, 10]) + prefix_len,
                )
                builder = model.backbone.sequence_builder
                self.assertEqual(builder.type_embed.num_embeddings, 8)
                self.assertTrue(builder.horizon_conditioning)
                mask = model.layout.attention_mask(3, torch.device("cpu"))
                self.assertFalse(mask[:prefix_len, :prefix_len].any())
                self.assertTrue(mask[:prefix_len, prefix_len:].all())
                batch["taxon_node_ids"] = torch.tensor(
                    [[1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 0, 0]]
                )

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
                for table in (
                    builder.taxon_embedder.node_embed,
                    builder.taxon_embedder.rank_embed,
                ):
                    self.assertTrue(torch.isfinite(table.weight.grad).all())
                    gradients = table.weight.grad
                    if table.padding_idx == 0:
                        self.assertEqual(float(gradients[0].abs().sum()), 0)
                        gradients = gradients[1:]
                    self.assertTrue((gradients.abs().sum(dim=-1) > 0).all())

    def test_rank_tokens_preserve_separate_rank_information_and_parameters(self):
        torch.manual_seed(0)
        averaged = HierarchicalTaxonEmbedding(9, 16, 32)
        torch.manual_seed(0)
        ranked = HierarchicalTaxonEmbedding(9, 16, 32, rank_tokens=True)
        torch.testing.assert_close(
            averaged.state_dict(), ranked.state_dict(), rtol=0, atol=0
        )
        node_ids = torch.arange(1, 8)[None, :]
        original = ranked(node_ids)
        self.assertEqual(original.shape, (1, 7, 32))
        for rank in range(7):
            changed_ids = node_ids.clone()
            changed_ids[0, rank] = 8
            changed = ranked(changed_ids)
            changed_tokens = (original != changed).any(dim=-1)
            self.assertEqual(changed_tokens.nonzero().tolist(), [[0, rank]])
        unknown = ranked(torch.zeros_like(node_ids))
        self.assertTrue(torch.isfinite(unknown).all())
        self.assertEqual(torch.unique(unknown[0], dim=0).shape[0], 7)

    def test_rank_token_checkpoint_restores_layout_and_predictions(self):
        dataset = SimpleNamespace(output_hw=(9, 9))
        taxonomy = FakeTaxonomy()
        args = make_args("movement")
        args.timescales = ["1h", "12h", "1d", "7d"]
        args.taxon_rank_tokens = True
        device = torch.device("cpu")
        model = build_model(dataset, taxonomy, args, device).eval()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        batch = make_batch((9, 9))
        batch["taxon_node_ids"] = torch.arange(1, 8)[None, :]
        ema_state = {key: value.clone() for key, value in model.state_dict().items()}
        ema_state[
            "backbone.sequence_builder.taxon_embedder.node_embed.weight"
        ].add_(0.25)
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/rank_tokens.pt"
            save_checkpoint(
                path,
                model,
                optimizer,
                taxonomy,
                vars(args),
                step=1,
                train_dataset_size=1,
                ema_model=ema_state,
            )
            _, checkpoint = load_checkpoint(path)
            self.assertTrue(checkpoint["config"]["taxon_rank_tokens"])
            restored = build_model(
                dataset, taxonomy, SimpleNamespace(**checkpoint["config"]), device
            ).eval()
            self.assertEqual(restored.layout.PREFIX_LEN, 9)
            for use_ema in (False, True):
                with self.subTest(use_ema=use_ema), torch.no_grad():
                    restore_checkpoint(checkpoint, restored, use_ema=use_ema)
                    model.load_state_dict(
                        ema_state if use_ema else checkpoint["model"]
                    )
                    torch.testing.assert_close(
                        restored(batch)["next_step_logits"],
                        model(batch)["next_step_logits"],
                        rtol=0,
                        atol=0,
                    )

    def test_movement_forward_batch_trains_every_timestep(self):
        dataset = SimpleNamespace(
            output_hw=(9, 9),
        )
        args = make_args("movement",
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
            ("backbone", "decoder"),
        )
        batch = make_batch(
            (9, 9),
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
        dataset = SimpleNamespace(output_hw=(9, 9))
        args = make_args("movement", sequence_len=3)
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
            output_hw=(9, 9),
            pixel_sizes_m=[100.0],
        )
        args = make_args("movement",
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
            output_hw=(9, 9),
        )
        model = build_model(
            dataset,
            FakeTaxonomy(),
            make_args("movement", sequence_len=4),
            torch.device("cpu"),
        )
        batch = make_batch(
            (9, 9),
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

        selected = forward_batch(
            model,
            batch,
            torch.device("cpu"),
            loss_last_n=1,
            movement_wta_loss=True,
        )
        selected_mask = loss_mask.clone()
        selected_mask &= selected_mask.cumsum(1) > (
            selected_mask.sum(1, True) - 1
        )
        target_log_probs = out["target_component_log_probs"][selected_mask]
        log_mixture = out["log_mixture"][selected_mask]
        winners = target_log_probs.argmax(dim=1, keepdim=True)
        expected = -(
            target_log_probs.gather(1, winners)
            + log_mixture.gather(1, winners)
        ).mean()
        torch.testing.assert_close(
            selected["target_component_log_probs"], target_log_probs
        )
        torch.testing.assert_close(selected["log_mixture"], log_mixture)
        torch.testing.assert_close(selected["loss"], expected)
        torch.testing.assert_close(selected["loss_mask"], selected_mask)

        selected["loss"].backward()
        gradient = model.decoder.parameter_head.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0)

    def test_invalid_incoming_geometry_is_finite(self):
        dataset = SimpleNamespace(output_hw=(9, 9))
        for decoder in ("movement", "categorical_movement"):
            with self.subTest(decoder=decoder):
                model = build_model(
                    dataset,
                    FakeTaxonomy(),
                    make_args(decoder),
                    torch.device("cpu"),
                )
                batch = make_batch(
                    (9, 9), timesteps=2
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

    def test_model_decoder_matrix(self):
        taxonomy = FakeTaxonomy()
        for encoding in ("movement", "categorical"):
            for decoder in ("linear", "movement", "categorical_movement"):
                with self.subTest(encoding=encoding, decoder=decoder):
                    output_hw = (17, 17)
                    dataset = SimpleNamespace(output_hw=output_hw)
                    model = build_model(
                        dataset,
                        taxonomy,
                        make_args(
                            decoder,
                            next_location_encoding=encoding,
                            sequence_len=3,
                        ),
                        torch.device("cpu"),
                    )
                    self.assertIsInstance(model, Steppy)
                    self.assertEqual(
                        tuple(name for name, _ in model.named_children()),
                        ("backbone", "decoder"),
                    )
                    self.assertIs(model.layout, model.backbone.layout)
                    if decoder == "categorical_movement":
                        self.assertIsInstance(
                            model.decoder, CategoricalMovementDecoder
                        )
                    out = forward_batch(
                        model,
                        make_batch(output_hw),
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

        dataset = SimpleNamespace(output_hw=(17, 17))
        for decoder in ("movement", "categorical_movement"):
            with self.subTest(decoder=decoder), self.assertRaisesRegex(
                ValueError,
                "(movement filter counts|num_filters) must be positive",
            ):
                build_model(
                    dataset,
                    taxonomy,
                    make_args(decoder, num_filters=0),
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

        dataset = SimpleNamespace(output_hw=(101, 101))
        model = build_model(
            dataset,
            FakeTaxonomy(),
            make_args("linear",
                next_location_encoding="categorical",
            ),
            torch.device("cpu"),
        )
        shared = model.backbone.sequence_builder.loc_token_embed.weight
        classifier = model.decoder.classifier.weight

        self.assertIs(classifier, shared)
        self.assertEqual(classifier.data_ptr(), shared.data_ptr())
        model.double()
        shared = model.backbone.sequence_builder.loc_token_embed.weight
        self.assertIs(model.decoder.classifier.weight, shared)
        self.assertEqual(shared.dtype, torch.float64)
        model.float()
        shared = model.backbone.sequence_builder.loc_token_embed.weight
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
            (101, 101), timesteps=2
        )
        before = shared.detach().clone()
        out = forward_batch(model, batch, torch.device("cpu"))
        out["loss"].backward()
        self.assertTrue(torch.isfinite(shared.grad).all())
        self.assertGreater(float(shared.grad.abs().sum()), 0)
        optimizer.step()
        self.assertIs(
            model.backbone.sequence_builder.loc_token_embed.weight,
            model.decoder.classifier.weight,
        )
        self.assertFalse(torch.equal(shared, before))

    def test_continuous_pdf_checkpoint_config_and_raw_ema_weights_round_trip(self):
        dataset = SimpleNamespace(output_hw=(9, 9))
        taxonomy = FakeTaxonomy()
        args = make_args("movement")
        args.movement_continuous_pdf = True
        device = torch.device("cpu")
        model = build_model(dataset, taxonomy, args, device)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        ema_state = {key: value.clone() for key, value in model.state_dict().items()}
        ema_state["decoder.parameter_head.bias"].add_(0.25)

        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/continuous.pt"
            save_checkpoint(
                path,
                model,
                optimizer,
                taxonomy,
                vars(args),
                step=1,
                train_dataset_size=1,
                ema_model=ema_state,
            )
            _, checkpoint = load_checkpoint(path)

        self.assertTrue(checkpoint["config"]["movement_continuous_pdf"])
        restored = build_model(
            dataset, taxonomy, SimpleNamespace(**checkpoint["config"]), device
        )
        self.assertTrue(restored.decoder.continuous_pdf)
        for use_ema in (False, True):
            with self.subTest(use_ema=use_ema):
                restore_checkpoint(checkpoint, restored, use_ema=use_ema)
                expected = checkpoint["ema_model" if use_ema else "model"]
                torch.testing.assert_close(restored.state_dict(), expected)

        legacy_config = dict(checkpoint["config"])
        del legacy_config["movement_continuous_pdf"]
        legacy = build_model(
            dataset, taxonomy, SimpleNamespace(**legacy_config), device
        )
        self.assertFalse(legacy.decoder.continuous_pdf)
        self.assertEqual(set(legacy.state_dict()), set(model.state_dict()))
        restore_checkpoint(checkpoint, legacy)
        torch.testing.assert_close(legacy.state_dict(), checkpoint["model"])

    def test_version12_checkpoint_round_trips_both_encodings(self):
        taxonomy = FakeTaxonomy()
        self.assertEqual(CHECKPOINT_VERSION, 12)

        with tempfile.TemporaryDirectory() as directory:
            for encoding, decoder in (
                ("movement", "movement"),
                ("movement", "categorical_movement"),
                ("categorical", "linear"),
            ):
                with self.subTest(encoding=encoding, decoder=decoder):
                    torch.manual_seed(0)
                    dataset = SimpleNamespace(
                        output_hw=(17, 17),
                    )
                    args = make_args(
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
                            model.backbone.sequence_builder.loc_token_embed.weight,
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
                            model.backbone.sequence_builder.loc_token_embed.weight,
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
                        "decoder": decoder,
                        "next_location_encoding": encoding,
                        "num_categorical_filters": 2,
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
                    self.assertNotIn("steppy_model", checkpoint)

                    restored_model = build_model(
                        dataset,
                        taxonomy,
                        args,
                        torch.device("cpu"),
                    )
                    restored_shared = (
                        restored_model.backbone.sequence_builder.loc_token_embed.weight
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

            version11_path = f"{directory}/version11.pt"
            torch.save(
                {
                    "checkpoint_version": 11,
                    "geometry": LOCAL_GEOMETRY,
                    "config": {"geometry": LOCAL_GEOMETRY},
                },
                version11_path,
            )
            with self.assertRaisesRegex(
                ValueError,
                "unsupported checkpoint format",
            ):
                load_checkpoint(version11_path)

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
