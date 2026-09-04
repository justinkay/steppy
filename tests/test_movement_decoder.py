import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from scipy.integrate import dblquad, quad
from scipy.special import gammainc, gammaincc, i0e, softmax
from scipy.stats import gamma, vonmises

from movebench.bench.executors.ssf_grid import _parametric_raw_cell_mass

from steppy.decoder import (
    CategoricalMovementDecoder,
    DecoderFeatures,
    MovementKernelDecoder,
)


def inverse_softplus(value):
    return value + math.log(-math.expm1(-value))


def set_parameters(decoder, components):
    bias = []
    for logit, mean, shape, mean_turn, concentration in components:
        mean_parameter = (
            inverse_softplus(mean - 1e-4)
            if decoder.length_parameterization == "softplus"
            else math.log(mean)
        )
        bias.extend(
            [
                logit,
                mean_parameter,
                inverse_softplus(shape - 1e-4),
                mean_turn,
                inverse_softplus(concentration) if concentration else -1000.0,
            ]
        )
    with torch.no_grad():
        decoder.parameter_head.weight.zero_()
        decoder.parameter_head.bias.copy_(torch.tensor(bias))


def continuous_cell_mass(
    east, north, mean, shape, direction, concentration, half_width=0.5
):
    """Independent float64 polar integral over an axis-aligned square."""
    center = math.atan2(east, north)
    corners = [
        math.atan2(east + x, north + y)
        for x in (-half_width, half_width)
        for y in (-half_width, half_width)
    ]
    corners = [
        center + math.atan2(math.sin(angle - center), math.cos(angle - center))
        for angle in corners
    ]
    lower, upper = (
        (-math.pi, math.pi)
        if east == north == 0
        else (min(corners), max(corners))
    )
    direction = math.atan2(math.sin(direction), math.cos(direction))
    peak_width = 1 / math.sqrt(max(concentration, 1))
    points = corners + [
        direction + shift + offset * peak_width
        for shift in (-2 * math.pi, 0, 2 * math.pi)
        for offset in (-8, -4, -2, -1, 0, 1, 2, 4, 8)
    ]

    def integrand(angle):
        inner, outer = 0.0, math.inf
        for coordinate, velocity in ((east, math.sin(angle)), (north, math.cos(angle))):
            if abs(velocity) < 1e-15:
                if abs(coordinate) > half_width:
                    return 0.0
                continue
            intersections = sorted(
                (
                    (coordinate - half_width) / velocity,
                    (coordinate + half_width) / velocity,
                )
            )
            inner, outer = max(inner, intersections[0]), min(outer, intersections[1])
        if outer <= inner:
            return 0.0
        low, high = inner * shape / mean, outer * shape / mean
        radial_mass = (
            gammaincc(shape, low) - gammaincc(shape, high)
            if gammainc(shape, low) > 0.5
            else gammainc(shape, high) - gammainc(shape, low)
        )
        angular_density = math.exp(
            concentration * (math.cos(angle - direction) - 1)
        ) / (2 * math.pi * i0e(concentration))
        return radial_mass * angular_density

    return quad(
        integrand,
        lower,
        upper,
        points=sorted({point for point in points if lower < point < upper}),
        epsabs=1e-13,
        epsrel=1e-10,
        limit=200,
    )[0]


def set_categorical_parameters(decoder, mixture, lengths, turns):
    values = torch.cat((mixture[:, None], lengths, turns), dim=1)
    with torch.no_grad():
        decoder.parameter_head.weight.zero_()
        decoder.parameter_head.bias.copy_(values.flatten())


def categorical_reference(
    mixture_logits,
    length_logits,
    turn_logits,
    output_hw,
    start_bearing,
):
    def softmax(values):
        values = np.exp(values - values.max(axis=-1, keepdims=True))
        return values / values.sum(axis=-1, keepdims=True)

    mixture = softmax(mixture_logits)
    lengths = softmax(length_logits)
    turns = softmax(turn_logits)
    height, width = output_hw
    num_turns = turns.shape[1]
    cell_mass = np.zeros(output_hw, dtype=np.float64)
    offsets = ((-0.25, -0.25), (-0.25, 0.25), (0.25, -0.25), (0.25, 0.25))
    for row in range(height):
        for column in range(width):
            north = (height - 1) / 2 - row
            east = column - (width - 1) / 2
            for east_offset, north_offset in offsets:
                sample_east = east + east_offset
                sample_north = north + north_offset
                radius = math.hypot(sample_east, sample_north)
                length_low = math.floor(radius)
                length_fraction = radius - length_low
                length_probability = (
                    (1 - length_fraction) * lengths[:, length_low]
                    + length_fraction * lengths[:, length_low + 1]
                )
                turn_position = (
                    (math.atan2(sample_east, sample_north) - start_bearing)
                    % (2 * math.pi)
                ) * num_turns / (2 * math.pi)
                turn_low = math.floor(turn_position)
                turn_fraction = turn_position - turn_low
                turn_probability = (
                    (1 - turn_fraction) * turns[:, turn_low]
                    + turn_fraction * turns[:, (turn_low + 1) % num_turns]
                )
                cell_mass[row, column] += np.sum(
                    mixture * length_probability * turn_probability / radius
                ) / 4
    return cell_mass / cell_mass.sum()


class MovementKernelDecoderTest(unittest.TestCase):
    def test_continuous_pdf_matches_gamma_von_mises_log_density(self):
        decoder = MovementKernelDecoder(
            1,
            (9, 9),
            ["gamma/von_mises=1"],
            continuous_pdf=True,
        )
        set_parameters(decoder, [(0.0, 3.0, 4.0, 0.2, 2.0)])
        start_bearing = 0.4
        target_bearing = 0.6
        features = DecoderFeatures(
            query_hidden=torch.zeros(1, 1),
            movement_features=torch.tensor(
                [
                    [
                        math.sin(start_bearing),
                        math.cos(start_bearing),
                        0.0,
                        1.0,
                        0.0,
                    ]
                ]
            ),
            log_meters_per_pixel=torch.tensor([[math.log(100.0)]]),
        )
        targets = torch.tensor(
            [
                [
                    math.log1p(300.0),
                    math.sin(target_bearing),
                    math.cos(target_bearing),
                ]
            ]
        )

        actual, log_mixture = decoder.continuous_target_log_probs(
            features, targets
        )
        expected = torch.distributions.Gamma(
            torch.tensor(4.0), torch.tensor(4.0 / 3.0)
        ).log_prob(torch.tensor(3.0)) + torch.distributions.VonMises(
            torch.tensor(target_bearing), torch.tensor(2.0)
        ).log_prob(torch.tensor(target_bearing))

        torch.testing.assert_close(actual, expected.reshape(1, 1))
        torch.testing.assert_close(log_mixture, torch.zeros(1, 1))

    def test_continuous_grid_matches_independent_integrals(self):
        output_hw = (9, 9)
        features = DecoderFeatures(
            query_hidden=torch.zeros(1, 2),
            movement_features=torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0]]),
            log_meters_per_pixel=torch.zeros(1, 1),
        )
        cases = [
            [(0.0, 1.0, 2.0, 0.0, 0.0)],
            [(0.0, 1.0, 0.3, 0.0, 1.0)],
            [(0.0, 1.0, 2.0, 0.0, 1000.0)],
            [(0.0, 1.5, 1000.0, 0.3, 100.0)],
            [(0.0, math.sqrt(0.5), 1000.0, math.pi / 4, 1000.0)],
            [
                (0.4, 2.0, 2.5, math.pi - 0.02, 15.0),
                (-0.4, 6.0, 5.0, -0.8, 3.0),
            ],
        ]
        for components in cases:
            with self.subTest(components=components):
                decoder = MovementKernelDecoder(
                    2,
                    output_hw,
                    [f"gamma/von_mises={len(components)}"],
                    continuous_pdf=True,
                ).eval()
                set_parameters(decoder, components)
                with torch.inference_mode():
                    actual = decoder(features).exp()[0, 0].double().numpy()
                weights = softmax([component[0] for component in components])
                reference = np.array(
                    [
                        [
                            sum(
                                weight * continuous_cell_mass(
                                    column - 4, 4 - row, *component[1:]
                                )
                                for weight, component in zip(weights, components)
                            )
                            for column in range(9)
                        ]
                        for row in range(9)
                    ]
                )
                reference /= reference.sum()
                self.assertAlmostEqual(actual.sum(), 1.0, places=6)
                self.assertLess(np.abs(actual - reference).sum() / 2, 0.002)
                np.testing.assert_allclose(
                    actual[3:6, 3:6], reference[3:6, 3:6], atol=0.002
                )

    def test_continuous_grid_preserves_tail_log_probabilities(self):
        decoder = MovementKernelDecoder(
            1, (101, 101), ["gamma/von_mises=1"], continuous_pdf=True
        ).eval()
        set_parameters(decoder, [(0.0, 1.0, 2.0, 0.0, 1.0)])
        features = DecoderFeatures(
            query_hidden=torch.zeros(1, 1),
            movement_features=torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0]]),
            log_meters_per_pixel=torch.zeros(1, 1),
        )
        with torch.inference_mode():
            actual = decoder(features)[0, 0, 38, 50].item()
        mass = continuous_cell_mass(0, 12, 1.0, 2.0, 0.0, 1.0)
        retained_mass = continuous_cell_mass(
            0, 0, 1.0, 2.0, 0.0, 1.0, half_width=50.5
        )
        self.assertAlmostEqual(actual, math.log(mass / retained_mass), delta=0.002)

    def test_continuous_extreme_tails_match_cartesian_integrals(self):
        decoder = MovementKernelDecoder(
            1, (9, 9), ["gamma/von_mises=1"], continuous_pdf=True
        ).eval()
        features = DecoderFeatures(
            query_hidden=torch.zeros(1, 1),
            movement_features=torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0]]),
            log_meters_per_pixel=torch.zeros(1, 1),
        )
        for shape, concentration, north in ((2.0, 1000.0, -2), (1000.0, 1.0, 4)):
            with self.subTest(shape=shape, concentration=concentration):
                set_parameters(decoder, [(0.0, 1.0, shape, 0.0, concentration)])
                radial = gamma(shape, scale=1 / shape)
                angular = vonmises(concentration)

                def log_density(east, north):
                    radius = math.hypot(east, north)
                    return (
                        radial.logpdf(radius)
                        + angular.logpdf(math.atan2(east, north))
                        - math.log(radius)
                    )

                # Shift before exponentiation: these cell masses are smaller
                # than float64 can represent, even though their logs are finite.
                shift = max(
                    log_density(east, north + offset)
                    for east in (-0.5, 0, 0.5)
                    for offset in (-0.5, 0, 0.5)
                )
                shifted_mass = dblquad(
                    lambda y, x: math.exp(log_density(x, y) - shift),
                    -0.5,
                    0.5,
                    north - 0.5,
                    north + 0.5,
                    epsabs=1e-12,
                    epsrel=1e-10,
                )[0]
                retained_mass = continuous_cell_mass(
                    0, 0, 1.0, shape, 0.0, concentration, half_width=4.5
                )
                expected = math.log(shifted_mass / retained_mass) + shift
                with torch.inference_mode():
                    actual = decoder(features)[0, 0, 4 - north, 4].item()
                self.assertAlmostEqual(actual, expected, delta=0.002)

    def test_continuous_component_targets_match_full_components(self):
        decoder = MovementKernelDecoder(
            2, (9, 9), ["gamma/von_mises=2"], continuous_pdf=True
        ).eval()
        components = [(1.0, 1.5, 3.0, -0.5, 2.0), (-1.0, 6.0, 5.0, 0.75, 4.0)]
        set_parameters(decoder, components)
        features = DecoderFeatures(
            query_hidden=torch.zeros(2, 2),
            movement_features=torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0]]).expand(2, -1),
            log_meters_per_pixel=torch.zeros(2, 1),
        )
        targets = torch.tensor([17, 40])
        with torch.inference_mode():
            heatmaps, component_log_probs, log_mixture = decoder(
                features, return_components=True
            )
            target_log_probs, target_log_mixture = decoder(
                features, component_targets=targets
            )
        self.assertEqual(target_log_probs.shape, (2, 2))
        torch.testing.assert_close(
            target_log_probs,
            component_log_probs.gather(
                2, targets[:, None, None].expand(-1, 2, 1)
            ).squeeze(2),
        )
        torch.testing.assert_close(target_log_mixture, log_mixture)
        torch.testing.assert_close(component_log_probs.exp().sum(-1), torch.ones(2, 2))
        torch.testing.assert_close(
            torch.logsumexp(component_log_probs + log_mixture[..., None], dim=1),
            heatmaps.flatten(1),
        )
        retained = np.array([
            continuous_cell_mass(0, 0, *component[1:], half_width=4.5)
            for component in components
        ])
        expected_mixture = softmax(
            np.array([component[0] for component in components]) + np.log(retained)
        )
        np.testing.assert_allclose(
            log_mixture[0].exp().numpy(), expected_mixture, atol=0.002
        )

    def test_matches_movebench_scipy_cell_probabilities(self):
        output_hw = (9, 9)
        d_model = 3
        start_bearing = 0.37
        gamma_mean = 2.6
        gamma_shape = 3.2
        mean_turn = -0.45
        concentration = 1.7

        decoder = MovementKernelDecoder(
            d_model, output_hw, ["gamma/von_mises=1"]
        ).eval()
        set_parameters(
            decoder,
            [
                (
                    0.0,
                    gamma_mean,
                    gamma_shape,
                    mean_turn,
                    concentration,
                )
            ],
        )

        movement_features = torch.tensor(
            [[math.sin(start_bearing), math.cos(start_bearing), 0.0, 1.0, 0.0]]
        )
        with torch.no_grad():
            actual = decoder(
                DecoderFeatures(
                    query_hidden=torch.zeros(1, d_model),
                    movement_features=movement_features,
                )
            ).exp()[0, 0]

        reference, _ = _parametric_raw_cell_mass(
            start_bearing_rad=np.array([start_bearing], dtype=np.float64),
            output_hw=output_hw,
            pixel_size_m=1.0,
            sampler_state={
                "gamma_params": (gamma_shape, 0.0, gamma_mean / gamma_shape),
                "vonmises_params": (concentration, mean_turn, 1.0),
            },
        )
        expected = torch.from_numpy(reference[0] / reference[0].sum()).float()
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-8)

    def test_length_units_and_parameterizations_are_equivalent(self):
        output_hw = (21, 21)
        meters_per_pixel = 250.0
        movement = torch.tensor(
            [[math.sin(0.3), math.cos(0.3), 0.0, 1.0, 0.0]]
        )
        for continuous_pdf in (False, True):
            outputs = {}
            for length_units in ("pixels", "meters"):
                for length_parameterization in ("softplus", "log-mean"):
                    with self.subTest(
                        continuous_pdf=continuous_pdf,
                        length_units=length_units,
                        length_parameterization=length_parameterization,
                    ):
                        decoder = MovementKernelDecoder(
                            3,
                            output_hw,
                            filter_bank=["gamma/von_mises=2"],
                            length_units=length_units,
                            length_parameterization=length_parameterization,
                            initial_meters_per_pixel=meters_per_pixel,
                            continuous_pdf=continuous_pdf,
                        ).eval()
                        length_scale = (
                            meters_per_pixel if length_units == "meters" else 1.0
                        )
                        set_parameters(
                            decoder,
                            [
                                (0.4, 3.5 * length_scale, 4.0, -0.3, 3.0),
                                (-0.4, 7.0 * length_scale, 6.0, 0.6, 5.0),
                            ],
                        )
                        features = DecoderFeatures(
                            query_hidden=torch.zeros(1, 3),
                            movement_features=movement,
                            log_meters_per_pixel=(
                                torch.tensor([[math.log(meters_per_pixel)]])
                                if length_units == "meters"
                                else None
                            ),
                        )
                        with torch.no_grad():
                            outputs[
                                length_units, length_parameterization
                            ] = decoder(features)

            expected = outputs["pixels", "softplus"]
            for configuration, actual in outputs.items():
                with self.subTest(
                    continuous_pdf=continuous_pdf, configuration=configuration
                ):
                    torch.testing.assert_close(
                        actual,
                        expected,
                        rtol=2e-6,
                        atol=1e-7,
                    )

    def test_meter_space_uses_each_example_scale(self):
        output_hw = (21, 21)
        movement = torch.tensor(
            [[math.sin(0.2), math.cos(0.2), 0.0, 1.0, 0.0]]
        )
        for continuous_pdf in (False, True):
            with self.subTest(continuous_pdf=continuous_pdf):
                meter_decoder = MovementKernelDecoder(
                    2,
                    output_hw,
                    filter_bank=["gamma/von_mises=1"],
                    length_units="meters",
                    length_parameterization="log-mean",
                    initial_meters_per_pixel=100.0,
                    continuous_pdf=continuous_pdf,
                ).eval()
                set_parameters(meter_decoder, [(0.0, 500.0, 5.0, 0.1, 4.0)])

                with torch.no_grad():
                    actual = meter_decoder(
                        DecoderFeatures(
                            query_hidden=torch.zeros(2, 2),
                            movement_features=movement.expand(2, -1),
                            log_meters_per_pixel=torch.tensor(
                                [[math.log(100.0)], [math.log(200.0)]]
                            ),
                        )
                    )

                pixel_decoder = MovementKernelDecoder(
                    2,
                    output_hw,
                    filter_bank=["gamma/von_mises=1"],
                    length_parameterization="log-mean",
                    continuous_pdf=continuous_pdf,
                ).eval()
                expected = []
                with torch.no_grad():
                    for mean_pixels in (5.0, 2.5):
                        set_parameters(
                            pixel_decoder,
                            [(0.0, mean_pixels, 5.0, 0.1, 4.0)],
                        )
                        expected.append(
                            pixel_decoder(
                                DecoderFeatures(
                                    query_hidden=torch.zeros(1, 2),
                                    movement_features=movement,
                                )
                            )
                        )

                torch.testing.assert_close(
                    actual,
                    torch.cat(expected),
                    rtol=2e-6,
                    atol=1e-7,
                )

    def test_orientation_center_and_normalization(self):
        decoder = MovementKernelDecoder(2, (21, 21), ["gamma/von_mises=1"]).eval()
        set_parameters(decoder, [(0.0, 5.0, 6.0, 0.0, 15.0)])
        query = torch.zeros(1, 2)

        def probabilities(start_bearing):
            movement = torch.tensor(
                [
                    [
                        math.sin(start_bearing),
                        math.cos(start_bearing),
                        0.0,
                        0.0,
                    ]
                ]
            )
            with torch.no_grad(), torch.autocast(
                "cpu",
                dtype=torch.bfloat16,
            ):
                log_probs = decoder(
                    DecoderFeatures(
                        query_hidden=query,
                        movement_features=movement,
                    )
                )
            self.assertEqual(log_probs.dtype, torch.float32)
            self.assertTrue(torch.isfinite(log_probs).all())
            return log_probs.exp()[0, 0]

        north = probabilities(0.0)
        east = probabilities(math.pi / 2)
        north_peak = divmod(int(north.argmax()), north.shape[1])
        east_peak = divmod(int(east.argmax()), east.shape[1])

        self.assertLess(north_peak[0], 10)
        self.assertLessEqual(abs(north_peak[1] - 10), 1)
        self.assertGreater(east_peak[1], 10)
        self.assertLessEqual(abs(east_peak[0] - 10), 1)
        self.assertGreater(float(north[10, 10]), 0)
        torch.testing.assert_close(north.sum(), torch.tensor(1.0))
        torch.testing.assert_close(east.sum(), torch.tensor(1.0))

    def test_component_permutation_is_invariant(self):
        torch.manual_seed(0)
        decoder = MovementKernelDecoder(4, (9, 9), ["gamma/von_mises=3"]).eval()
        query = torch.randn(2, 4)
        movement = torch.tensor(
            [
                [0.0, 1.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0, 0.0],
            ]
        )
        with torch.no_grad():
            features = DecoderFeatures(
                query_hidden=query,
                movement_features=movement,
            )
            expected = decoder(features)
            permutation = torch.tensor([2, 0, 1])
            decoder.parameter_head.weight.copy_(
                decoder.parameter_head.weight.reshape(3, 5, 4)[
                    permutation
                ].reshape(15, 4)
            )
            decoder.parameter_head.bias.copy_(
                decoder.parameter_head.bias.reshape(3, 5)[
                    permutation
                ].reshape(15)
            )
            actual = decoder(features)

        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_returns_normalized_components_without_changing_mixture(self):
        decoder = MovementKernelDecoder(2, (9, 9), ["gamma/von_mises=2"]).eval()
        set_parameters(
            decoder,
            [
                (1.0, 1.5, 3.0, -0.5, 2.0),
                (-1.0, 3.5, 5.0, 0.75, 4.0),
            ],
        )
        features = DecoderFeatures(
            query_hidden=torch.zeros(1, 2),
            movement_features=torch.tensor(
                [[0.0, 1.0, 0.0, 1.0, 0.0]]
            ),
        )

        with torch.no_grad():
            expected = decoder(features)
            actual, component_log_probs, log_mixture = decoder(
                features,
                return_components=True,
            )
            target_log_probs, target_log_mixture = decoder(
                features,
                component_targets=torch.tensor([17]),
            )

        torch.testing.assert_close(actual, expected)
        self.assertEqual(component_log_probs.shape, (1, 2, 81))
        torch.testing.assert_close(
            component_log_probs.exp().sum(dim=-1),
            torch.ones(1, 2),
        )
        torch.testing.assert_close(
            log_mixture.exp().sum(dim=-1),
            torch.ones(1),
        )
        torch.testing.assert_close(target_log_probs, component_log_probs[..., 17])
        torch.testing.assert_close(target_log_mixture, log_mixture)

    def test_wta_uses_effective_on_grid_mixture_weights(self):
        decoder = MovementKernelDecoder(2, (9, 9), ["gamma/von_mises=2"])
        set_parameters(
            decoder,
            [
                (4.0, 1.5, 4.0, -1.0, 10.0),
                (-4.0, 3.6, 6.0, 0.8, 12.0),
            ],
        )
        _, component_log_probs, log_mixture = decoder(
            DecoderFeatures(
                query_hidden=torch.ones(1, 2),
                movement_features=torch.tensor(
                    [[0.0, 1.0, 0.0, 1.0, 0.0]]
                ),
            ),
            return_components=True,
        )
        target_log_probs = component_log_probs[0, :, 2 * 9 + 7]
        winner = target_log_probs.argmax()
        self.assertEqual(int(winner), 1)

        loss = -(target_log_probs[winner] + log_mixture[0, winner])
        loss.backward()

        bias_grad = decoder.parameter_head.bias.grad.reshape(2, 5)
        self.assertTrue(torch.isfinite(bias_grad).all())
        self.assertTrue(torch.all(bias_grad[:, 0] != 0))
        self.assertGreater(float(bias_grad[0, 1:].abs().sum()), 0)
        self.assertTrue(torch.all(bias_grad[1, 1:] != 0))

    def test_gradients_reach_every_parameter_group(self):
        torch.manual_seed(0)
        decoder = MovementKernelDecoder(
            4,
            (9, 9),
            filter_bank=["gamma/von_mises=2"],
            length_parameterization="log-mean",
        )
        query = torch.randn(1, 4, requires_grad=True)
        movement = torch.tensor(
            [[math.sin(0.2), math.cos(0.2), 0.0, 1.0, 0.0]]
        )

        loss = -decoder(
            DecoderFeatures(
                query_hidden=query,
                movement_features=movement,
            )
        )[0, 0, 2, 7]
        loss.backward()

        self.assertTrue(torch.isfinite(query.grad).all())
        self.assertGreater(float(query.grad.abs().sum()), 0)
        weight_grad = decoder.parameter_head.weight.grad.reshape(2, 5, 4)
        bias_grad = decoder.parameter_head.bias.grad.reshape(2, 5)
        self.assertTrue(torch.isfinite(weight_grad).all())
        self.assertTrue(torch.isfinite(bias_grad).all())
        for parameter_index in range(5):
            self.assertGreater(
                float(weight_grad[:, parameter_index].abs().sum()),
                0,
            )
            self.assertGreater(
                float(bias_grad[:, parameter_index].abs().sum()),
                0,
            )

    def test_near_zero_concentration_gradient_is_finite(self):
        decoder = MovementKernelDecoder(1, (9, 9), ["gamma/von_mises=1"])
        with torch.no_grad():
            decoder.parameter_head.weight.zero_()
            decoder.parameter_head.bias[4] = -20.0

        log_probs = decoder(
            DecoderFeatures(
                query_hidden=torch.ones(1, 1),
                movement_features=torch.tensor(
                    [[0.0, 1.0, 0.0, 1.0, 0.0]]
                ),
            )
        )
        (-log_probs[0, 0, 2, 4]).backward()

        self.assertTrue(torch.isfinite(log_probs).all())
        self.assertTrue(torch.isfinite(decoder.parameter_head.bias.grad).all())


class CategoricalMovementDecoderTest(unittest.TestCase):
    def test_bin_geometry_and_parameter_count(self):
        decoder = CategoricalMovementDecoder(
            768,
            (101, 101),
            num_filters=4,
        )
        self.assertEqual(decoder.num_length_bins, 73)
        self.assertEqual(decoder.num_turn_bins, 449)
        self.assertEqual(decoder.parameter_head.out_features, 2092)
        self.assertEqual(
            sum(parameter.numel() for parameter in decoder.parameter_head.parameters()),
            1_608_748,
        )

        small = CategoricalMovementDecoder(3, (9, 9), num_filters=1)
        self.assertEqual(small.num_length_bins, 8)
        self.assertEqual(small.num_turn_bins, 40)

    def test_matches_independent_categorical_rasterization(self):
        torch.manual_seed(0)
        output_hw = (9, 9)
        decoder = CategoricalMovementDecoder(3, output_hw, num_filters=2).eval()
        mixture = torch.randn(2)
        lengths = torch.randn(2, decoder.num_length_bins)
        turns = torch.randn(2, decoder.num_turn_bins)
        set_categorical_parameters(decoder, mixture, lengths, turns)
        start_bearing = 0.37
        features = DecoderFeatures(
            query_hidden=torch.zeros(1, 3),
            movement_features=torch.tensor(
                [[math.sin(start_bearing), math.cos(start_bearing), 0.0, 1.0, 0.0]]
            ),
        )

        with torch.no_grad():
            actual = decoder(features).flatten().softmax(dim=0).reshape(output_hw)
        expected = torch.from_numpy(
            categorical_reference(
                mixture.double().numpy(),
                lengths.double().numpy(),
                turns.double().numpy(),
                output_hw,
                start_bearing,
            )
        ).float()

        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-8)

    def test_rotation_maps_straight_ahead_north_then_east(self):
        output_hw = (21, 21)
        decoder = CategoricalMovementDecoder(2, output_hw, num_filters=1).eval()
        mixture = torch.zeros(1)
        lengths = torch.full((1, decoder.num_length_bins), -20.0)
        lengths[0, 5] = 20.0
        turns = torch.full((1, decoder.num_turn_bins), -20.0)
        turns[0, [decoder.num_turn_bins - 1, 0, 1]] = 20.0
        set_categorical_parameters(decoder, mixture, lengths, turns)

        def peak(start_bearing):
            with torch.no_grad():
                logits = decoder(
                    DecoderFeatures(
                        query_hidden=torch.zeros(1, 2),
                        movement_features=torch.tensor(
                            [[
                                math.sin(start_bearing),
                                math.cos(start_bearing),
                                0.0,
                                1.0,
                                0.0,
                            ]]
                        ),
                    )
                )[0, 0]
            return divmod(int(logits.argmax()), output_hw[1])

        north = peak(0.0)
        east = peak(math.pi / 2)
        self.assertLess(north[0], 10)
        self.assertLessEqual(abs(north[1] - 10), 1)
        self.assertGreater(east[1], 10)
        self.assertLessEqual(abs(east[0] - 10), 1)

    def test_center_normalization_and_gradients_are_finite(self):
        decoder = CategoricalMovementDecoder(2, (9, 9), num_filters=1)
        mixture = torch.zeros(1)
        lengths = torch.full((1, decoder.num_length_bins), -10.0)
        lengths[0, 0] = 10.0
        turns = torch.linspace(
            -2.0,
            2.0,
            decoder.num_turn_bins,
        )[None]
        set_categorical_parameters(decoder, mixture, lengths, turns)
        features = DecoderFeatures(
            query_hidden=torch.ones(1, 2),
            movement_features=torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0]]),
        )

        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = decoder(features)
            loss = F.cross_entropy(logits.flatten(1), torch.tensor([40]))
        loss.backward()
        probabilities = logits.flatten(1).softmax(dim=1)

        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(logits[0, 0, 4, 4]))
        torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))
        self.assertTrue(torch.isfinite(decoder.parameter_head.weight.grad).all())
        self.assertTrue(torch.isfinite(decoder.parameter_head.bias.grad).all())

    def test_mixture_preserves_length_turn_associations(self):
        decoder = CategoricalMovementDecoder(1, (21, 21), num_filters=2).eval()
        mixture = torch.zeros(2)
        lengths = torch.full((2, decoder.num_length_bins), -20.0)
        lengths[0, 4] = 20.0
        lengths[1, 7] = 20.0
        turns = torch.full((2, decoder.num_turn_bins), -20.0)
        turns[0, [decoder.num_turn_bins - 1, 0, 1]] = 20.0
        right = round(decoder.num_turn_bins / 4)
        turns[1, [right - 1, right]] = 20.0
        set_categorical_parameters(decoder, mixture, lengths, turns)

        with torch.no_grad():
            logits = decoder(
                DecoderFeatures(
                    query_hidden=torch.zeros(1, 1),
                    movement_features=torch.tensor(
                        [[0.0, 1.0, 0.0, 1.0, 0.0]]
                    ),
                )
            )[0, 0]

        intended = (logits[6, 10], logits[10, 17])
        crossed = (logits[10, 14], logits[3, 10])
        for intended_score in intended:
            for crossed_score in crossed:
                self.assertGreater(float(intended_score), float(crossed_score))

    def test_component_permutation_is_invariant(self):
        torch.manual_seed(0)
        decoder = CategoricalMovementDecoder(4, (9, 9), num_filters=3).eval()
        features = DecoderFeatures(
            query_hidden=torch.randn(2, 4),
            movement_features=torch.tensor(
                [
                    [0.0, 1.0, 0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0, 1.0, 0.0],
                ]
            ),
        )

        with torch.no_grad():
            expected = decoder(features)
            size = 1 + decoder.num_length_bins + decoder.num_turn_bins
            permutation = torch.tensor([2, 0, 1])
            decoder.parameter_head.weight.copy_(
                decoder.parameter_head.weight.reshape(3, size, 4)[
                    permutation
                ].reshape(3 * size, 4)
            )
            decoder.parameter_head.bias.copy_(
                decoder.parameter_head.bias.reshape(3, size)[
                    permutation
                ].reshape(3 * size)
            )
            actual = decoder(features)

        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_cell_cross_entropy_reaches_every_parameter_group(self):
        torch.manual_seed(0)
        decoder = CategoricalMovementDecoder(4, (9, 9), num_filters=2)
        query = torch.randn(2, 4, requires_grad=True)
        logits = decoder(
            DecoderFeatures(
                query_hidden=query,
                movement_features=torch.tensor(
                    [
                        [math.sin(0.2), math.cos(0.2), 0.0, 1.0, 0.0],
                        [math.sin(-0.4), math.cos(-0.4), 0.0, 1.0, 0.0],
                    ]
                ),
            )
        )
        loss = F.cross_entropy(logits.flatten(1), torch.tensor([25, 61]))
        loss.backward()

        self.assertTrue(torch.isfinite(query.grad).all())
        self.assertGreater(float(query.grad.abs().sum()), 0)
        self.assertTrue(torch.isfinite(decoder.parameter_head.weight.grad).all())
        self.assertGreater(float(decoder.parameter_head.weight.grad.abs().sum()), 0)
        bias_grad = decoder.parameter_head.bias.grad.reshape(
            decoder.num_filters,
            -1,
        )
        self.assertTrue(torch.isfinite(bias_grad).all())
        self.assertGreater(float(bias_grad[:, 0].abs().sum()), 0)
        length_end = 1 + decoder.num_length_bins
        self.assertGreater(float(bias_grad[:, 1:length_end].abs().sum()), 0)
        self.assertGreater(float(bias_grad[:, length_end:].abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
