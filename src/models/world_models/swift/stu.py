import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_hankel_eigenvectors(T: int, num_filters: int) -> torch.Tensor:
    num_filters = min(num_filters, T)
    indices = torch.arange(1, T + 1, dtype=torch.float64)
    ij = indices.unsqueeze(0) + indices.unsqueeze(1)
    Z = 2.0 / (ij ** 3 - ij)
    eigenvalues, eigenvectors = torch.linalg.eigh(Z)
    top_k_idx = eigenvalues.abs().argsort(descending=True)[:num_filters]
    return eigenvectors[:, top_k_idx].float()


class STULayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, num_filters: int, max_seq_len: int) -> None:
        super().__init__()
        self.num_filters = num_filters

        filters = compute_hankel_eigenvectors(max_seq_len, num_filters)
        self.register_buffer('filters', filters)  # (max_seq_len, num_filters)

        self.M = nn.ModuleList([
            nn.Linear(d_in, d_out, bias=False) for _ in range(num_filters)
        ])

    def _causal_conv_fft(self, x: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        fft_len = 2 * T  # pad to avoid circular convolution

        # FFT of input and filter along time axis
        x_f = torch.fft.rfft(x, n=fft_len, dim=1)           # (B, fft_len//2+1, D)
        phi_f = torch.fft.rfft(phi, n=fft_len)               # (fft_len//2+1,)

        # multiply in frequency domain and inverse FFT
        conv = torch.fft.irfft(x_f * phi_f.unsqueeze(0).unsqueeze(-1),
                               n=fft_len, dim=1)
        return conv[:, :T, :]                                  # (B, T, D) causal part

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        phi = self.filters[:T]  # (T, num_filters)

        output = torch.zeros(B, T, self.M[0].weight.shape[0], device=x.device)

        for k in range(self.num_filters):
            conv_k = self._causal_conv_fft(x, phi[:, k])      # (B, T, D)
            proj_k = self.M[k](conv_k)                        # (B, T, d_out)
            output = output + proj_k

        return output


class STUBackbone(nn.Module):
    def __init__(self, d_in: int, d_out: int, num_layers: int, num_filters: int,
                 max_seq_len: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            STULayer(d_in, d_out, num_filters, max_seq_len)
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_in) -> (B, T, d_out)"""
        for layer in self.layers:
            x = layer(x)
        return x