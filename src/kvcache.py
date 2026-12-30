import torch
from transformers import DynamicCache

from .util import norm_logits, sample


class KVCacheModel:
    """Minimal Hugging Face DynamicCache wrapper used by SpecTr-GBV."""

    def __init__(
        self,
        model: torch.nn.Module,
        vocab_size: int,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> None:
        self.model = model
        self.vocab_size = vocab_size
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.past_key_values = None
        self.prob_start = 0
        self.prob_history = None

    def start_round(self, prefix_len: int) -> None:
        """Keep KV state, but store only probability rows used in this round.

        Row zero predicts the first draft token. The last prefix token (the
        previous correction or bonus) has not yet been passed to the model.
        """
        if prefix_len < 1:
            raise ValueError("A nonempty prefix is required")
        self.prob_start = prefix_len - 1
        self.prob_history = None

    def _normalize(self, logits: torch.Tensor) -> torch.Tensor:
        shape = logits.shape
        logits = logits[..., : self.vocab_size].reshape(-1, self.vocab_size)
        probs = norm_logits(logits, self.temperature, self.top_k, self.top_p)
        return probs.reshape(*shape[:-1], self.vocab_size)

    def _forward_with_kvcache(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.past_key_values is None:
            self.past_key_values = DynamicCache()
        cached_len = self.past_key_values.get_seq_length()
        outputs = self.model(
            input_ids[:, cached_len:],
            past_key_values=self.past_key_values,
            use_cache=True,
        )
        # After a fully accepted block the draft cache lags by two tokens.
        # We need both for KV state, but only the last one's probabilities.
        skip = max(0, self.prob_start - cached_len)
        new_probs = self._normalize(outputs.logits[:, skip:])
        if self.prob_history is None:
            self.prob_history = new_probs
        else:
            self.prob_history = torch.cat((self.prob_history, new_probs), dim=1)

        self.past_key_values = outputs.past_key_values
        return self.prob_history[:, -1, :]

    @torch.no_grad()
    def generate(self, prefix: torch.Tensor, gamma: int) -> torch.Tensor:
        batch_size, prefix_len = prefix.shape
        output = torch.empty(
            (batch_size, prefix_len + gamma),
            dtype=prefix.dtype,
            device=prefix.device,
        )
        output[:, :prefix_len] = prefix

        cur_len = prefix_len
        for _ in range(gamma):
            probs = self._forward_with_kvcache(output[:, :cur_len])
            output[:, cur_len : cur_len + 1] = sample(probs).to(output.device)
            cur_len += 1
        return output

    @torch.no_grad()
    def rollback(self, end_pos: int) -> None:
        if end_pos < self.prob_start:
            raise ValueError("Cannot roll back before the current probability window")
        self.past_key_values.crop(end_pos)
        self.prob_history = self.prob_history[:, : end_pos - self.prob_start, :]

    @torch.no_grad()
    def select_candidate(self, index: int) -> None:
        """Keep one candidate branch and repeat it to restore the batch size."""
        batch_size = self.prob_history.shape[0]
        indices = torch.tensor([index], device=self.prob_history.device)

        self.prob_history = self.prob_history[index : index + 1].repeat(batch_size, 1, 1)
        self.past_key_values.batch_select_indices(indices)
        self.past_key_values.batch_repeat_interleave(batch_size)
