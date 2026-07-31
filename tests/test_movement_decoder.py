import math
import unittest

import numpy as np
import torch

from movebench.bench.executors.ssf_grid import _parametric_raw_cell_mass

from step_lvm.decoder import DecoderFeatures, MovementKernelDecoder


def inverse_softplus(value):
    return math.log(math.expm1(value))


def set_parameters(decoder, components):
    bias = []
    for logit, mean, shape, mean_turn, concentration in components:
        bias.extend(
            [
                logit,
                inverse_softplus(mean - 1e-4),
                inverse_softplus(shape - 1e-4),
                mean_turn,
                inverse_softplus(concentration),
            ]
        )
    with torch.no_grad():
        decoder.parameter_head.weight.zero_()
        decoder.parameter_head.bias.copy_(torch.tensor(bias))


class MovementKernelDecoderTest(unittest.TestCase):
    def test_matches_movebench_scipy_cell_probabilities(self):
        output_hw = (9, 9)
        d_model = 3
        start_bearing = 0.37
        gamma_mean = 2.6
        gamma_shape = 3.2
        mean_turn = -0.45
        concentration = 1.7

        decoder = MovementKernelDecoder(d_model, output_hw, num_filters=1).eval()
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
        with torch.no_grad():
            logits = decoder.parameter_head(torch.zeros(1, d_model))
            _, mean, shape, turn, kappa = decoder._transform_parameters(
                logits
            )
        torch.testing.assert_close(mean[0, 0], torch.tensor(gamma_mean))
        torch.testing.assert_close(shape[0, 0], torch.tensor(gamma_shape))
        torch.testing.assert_close(turn[0, 0], torch.tensor(mean_turn))
        torch.testing.assert_close(kappa[0, 0], torch.tensor(concentration))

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

    def test_orientation_center_and_normalization(self):
        decoder = MovementKernelDecoder(2, (21, 21), num_filters=1).eval()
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
        decoder = MovementKernelDecoder(4, (9, 9), num_filters=3).eval()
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
        decoder = MovementKernelDecoder(2, (9, 9), num_filters=2).eval()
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

    def test_wta_only_updates_winner_density_and_mixture_logits(self):
        decoder = MovementKernelDecoder(2, (9, 9), num_filters=2)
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
        self.assertTrue(torch.all(bias_grad[:, 0] != 0))
        torch.testing.assert_close(
            bias_grad[0, 1:],
            torch.zeros(4),
        )
        self.assertTrue(torch.all(bias_grad[1, 1:] != 0))

    def test_gradients_reach_every_parameter_group(self):
        torch.manual_seed(0)
        decoder = MovementKernelDecoder(4, (9, 9), num_filters=2)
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
        decoder = MovementKernelDecoder(1, (9, 9), num_filters=1)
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


if __name__ == "__main__":
    unittest.main()
