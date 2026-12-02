# Adapted from SolarRenderer (Apache-2.0) for WorldRender inference.
"""Inference-only token chunking with native FeedForward parameter names."""

import torch
from diffusers.models.attention import FeedForward


class ChunkedFeedForward(FeedForward):
    """Reuse the loaded FF layers without allocating or copying any weights."""

    def __init__(self, source: FeedForward, chunk_size: int):
        torch.nn.Module.__init__(self)
        if type(source) is not FeedForward or source.training or chunk_size <= 0:
            raise ValueError("Expected a native eval FeedForward and positive chunk size")
        self.net = source.net
        self.chunk_size = chunk_size
        self.eval()

    def forward(self, hidden_states):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Chunked H3 feed-forward is inference-only")
        if hidden_states.ndim != 3:
            raise ValueError("Expected batch, token and channel dimensions")
        output = torch.empty_like(hidden_states)
        for start in range(0, hidden_states.shape[1], self.chunk_size):
            stop = start + self.chunk_size
            output[:, start:stop] = super().forward(hidden_states[:, start:stop])
        return output


def enable_feed_forward_chunking(model, chunk_size=8192):
    """Configure the H3 block stack after strict loading and LoRA merging."""
    if (
        model.training
        or not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):
        raise ValueError("Expected an eval model and positive integer chunk size")
    blocks = model.transformer_blocks
    if any(type(block.ff) is not FeedForward or block.ff.training for block in blocks):
        raise TypeError("Expected native eval H3 FeedForward modules")
    for block in blocks:
        block.ff = ChunkedFeedForward(block.ff, chunk_size)
