import torch


def grid_energy_scores(probs, truth_xy_m, pixel_size_m):
    probs = probs.to(dtype=torch.float64)
    batch_size, height, width = probs.shape
    device = probs.device
    truth = torch.as_tensor(
        truth_xy_m, dtype=torch.float64, device=device
    ).reshape(-1, 2)
    truth = truth.expand(batch_size, -1)
    pixel_size = torch.as_tensor(
        pixel_size_m, dtype=torch.float64, device=device
    ).reshape(-1)
    pixel_size = pixel_size.expand(batch_size)

    x = (
        torch.arange(width, dtype=torch.float64, device=device)
        - (width - 1) / 2.0
    ).view(1, 1, width) * pixel_size.view(-1, 1, 1)
    y = (
        (height - 1) / 2.0
        - torch.arange(height, dtype=torch.float64, device=device)
    ).view(1, height, 1) * pixel_size.view(-1, 1, 1)
    accuracy = torch.sum(
        probs
        * torch.sqrt(
            (x - truth[:, 0].view(-1, 1, 1)) ** 2
            + (y - truth[:, 1].view(-1, 1, 1)) ** 2
        ),
        dim=(-2, -1),
    )

    row_offsets = torch.arange(
        -(height - 1), height, dtype=torch.float64, device=device
    )
    col_offsets = torch.arange(
        -(width - 1), width, dtype=torch.float64, device=device
    )
    kernel = torch.sqrt(
        row_offsets.view(-1, 1) ** 2 + col_offsets.view(1, -1) ** 2
    ).unsqueeze(0) * pixel_size.view(-1, 1, 1)
    padded_shape = (2 * height - 1, 2 * width - 1)
    corr = torch.fft.ifftn(
        torch.fft.fftn(probs, s=padded_shape, dim=(-2, -1))
        * torch.fft.fftn(
            torch.flip(probs, dims=(-2, -1)),
            s=padded_shape,
            dim=(-2, -1),
        ),
        dim=(-2, -1),
    ).real.clamp_min(0.0)
    calibration = torch.sum(corr * kernel, dim=(-2, -1))
    return accuracy - 0.5 * calibration
