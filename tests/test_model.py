import unittest

import torch
import torch.nn as nn

from step_lvm.model import TrajAndMapTransformerEncoderLayer
from step_lvm.sequence import StepSequenceLayout


class QuerySplitAttentionTest(unittest.TestCase):
    def test_matches_dense_attention_forward_and_backward(self):
        d_model = 16
        num_heads = 4
        layout = StepSequenceLayout((2, 2))
        self.assertEqual(layout.block_len, 8)
        self.assertEqual(layout.sequence_length(2), 18)
        torch.testing.assert_close(
            layout.step_query_positions(2, torch.device("cpu")),
            torch.tensor([8, 16]),
        )

        for num_timesteps in (1, 3):
            with self.subTest(num_timesteps=num_timesteps):
                torch.manual_seed(0)
                dense_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=num_heads,
                    dim_feedforward=32,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                torch.manual_seed(0)
                split_layer = TrajAndMapTransformerEncoderLayer(
                    d_model=d_model,
                    nhead=num_heads,
                    dim_feedforward=32,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                    layout=layout,
                )
                dense = nn.TransformerEncoder(
                    dense_layer,
                    num_layers=2,
                    norm=nn.LayerNorm(d_model),
                    enable_nested_tensor=False,
                )
                split = nn.TransformerEncoder(
                    split_layer,
                    num_layers=2,
                    norm=nn.LayerNorm(d_model),
                    enable_nested_tensor=False,
                )

                seq_len = layout.sequence_length(num_timesteps)
                dense_input = torch.randn(2, seq_len, d_model, requires_grad=True)
                split_input = dense_input.detach().clone().requires_grad_()
                blocked = layout.attention_mask(
                    num_timesteps, dense_input.device
                )
                self.assertIs(
                    blocked,
                    layout.attention_mask(num_timesteps, dense_input.device),
                )
                allowed = ~blocked

                def allowed_columns(row):
                    return set(allowed[row].nonzero().flatten().tolist())

                prefix_len = layout.sequence_length(0)
                self.assertEqual(allowed.shape, (seq_len, seq_len))
                for row in range(prefix_len):
                    self.assertEqual(
                        allowed_columns(row), set(range(prefix_len))
                    )
                for timestep in range(num_timesteps):
                    block_start = prefix_len + timestep * layout.block_len
                    image_start = block_start + layout.image_slice.start
                    image_stop = block_start + layout.image_slice.stop
                    for row in range(block_start, image_start):
                        self.assertEqual(
                            allowed_columns(row), set(range(image_stop))
                        )
                    for row in range(image_start, image_stop):
                        expected = set(range(prefix_len))
                        expected.update(range(block_start, image_start))
                        expected.add(row)
                        self.assertEqual(allowed_columns(row), expected)
                    query_pos = block_start + layout.query_offset
                    self.assertEqual(
                        allowed_columns(query_pos), set(range(query_pos + 1))
                    )
                    location_pos = block_start + layout.next_location_offset
                    self.assertEqual(
                        allowed_columns(location_pos),
                        set(range(location_pos + 1)),
                    )

                dense_out = dense(
                    dense_input, mask=blocked, is_causal=False
                )
                split_out = split(
                    split_input, mask=blocked, is_causal=False
                )
                torch.testing.assert_close(split_out, dense_out, rtol=1e-5, atol=1e-6)

                output_grad = torch.randn_like(dense_out)
                dense_out.backward(output_grad)
                split_out.backward(output_grad)
                torch.testing.assert_close(
                    split_input.grad, dense_input.grad, rtol=1e-4, atol=1e-6
                )
                for dense_param, split_param in zip(dense.parameters(), split.parameters()):
                    torch.testing.assert_close(
                        split_param.grad, dense_param.grad, rtol=1e-4, atol=1e-6
                    )


    def test_three_token_prefix_matches_dense_attention(self):
        d_model = 16
        layout = StepSequenceLayout((2, 2), prefix_len=3)
        self.assertEqual(layout.sequence_length(2), 19)
        torch.testing.assert_close(
            layout.step_query_positions(2, torch.device("cpu")),
            torch.tensor([9, 17]),
        )
        torch.manual_seed(0)
        dense_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=32,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        torch.manual_seed(0)
        split_layer = TrajAndMapTransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=32,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            layout=layout,
        )
        dense = nn.TransformerEncoder(dense_layer, num_layers=1)
        split = nn.TransformerEncoder(split_layer, num_layers=1)
        inputs = torch.randn(2, layout.sequence_length(2), d_model)
        mask = layout.attention_mask(2, inputs.device)

        dense_out = dense(inputs, mask=mask, is_causal=False)
        split_out = split(inputs, mask=mask, is_causal=False)

        torch.testing.assert_close(split_out, dense_out, rtol=1e-5, atol=1e-6)
        self.assertTrue((~mask[:3, :3]).all())


if __name__ == "__main__":
    unittest.main()
