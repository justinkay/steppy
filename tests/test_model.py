import unittest

import torch
import torch.nn as nn

from step_lvm.encoder import make_step_lvm_attention_mask
from step_lvm.model import QuerySplitTransformerEncoderLayer


class QuerySplitAttentionTest(unittest.TestCase):
    def test_matches_dense_attention_forward_and_backward(self):
        d_model = 16
        num_heads = 4
        num_image_tokens = 4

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
                split_layer = QuerySplitTransformerEncoderLayer(
                    d_model=d_model,
                    nhead=num_heads,
                    dim_feedforward=32,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                    num_image_tokens=num_image_tokens,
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

                seq_len = 2 + num_timesteps * (num_image_tokens + 4)
                dense_input = torch.randn(2, seq_len, d_model, requires_grad=True)
                split_input = dense_input.detach().clone().requires_grad_()
                blocked = ~make_step_lvm_attention_mask(
                    num_timesteps, num_image_tokens, dense_input.device
                )

                dense_out = dense(dense_input, mask=blocked)
                split_out = split(split_input, mask=blocked)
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


if __name__ == "__main__":
    unittest.main()
