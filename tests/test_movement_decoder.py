import math
import unittest

import numpy as np
import torch

from movebench.bench.executors.ssf_grid import _parametric_raw_cell_mass

from step_lvm.decoder import MovementKernelDecoder


def inverse_softplus(value):
    return math.log(math.expm1(value))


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
        with torch.no_grad():
            decoder.parameter_head.weight.zero_()
            decoder.parameter_head.bias.copy_(
                torch.tensor(
                    [
                        0.0,
                        inverse_softplus(gamma_mean - 1e-4),
                        inverse_softplus(gamma_shape - 1e-4),
                        mean_turn,
                        inverse_softplus(concentration),
                    ]
                )
            )

        movement_features = torch.tensor(
            [[math.sin(start_bearing), math.cos(start_bearing), 0.0, 0.0]]
        )
        with torch.no_grad():
            actual = decoder(torch.zeros(1, d_model), movement_features).exp()[0, 0]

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
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
