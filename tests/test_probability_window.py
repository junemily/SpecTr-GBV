"""Validate window offsets against full-history decoding with a tiny Llama."""
import unittest

import torch

from src.kvcache import KVCacheModel
from test_dynamic_cache import small_model


class TestProbabilityWindow(unittest.TestCase):
    @torch.no_grad()
    def test_round_boundaries(self):
        torch.manual_seed(7)
        model = small_model()
        # A draft generating three tokens caches only the first two.
        # The target sees all three and also computes the bonus distribution.
        for draft in (True, False):
            for accepted in (0, 1, 2, 3):
                with self.subTest(draft=draft, accepted=accepted):
                    cache = KVCacheModel(model, model.config.vocab_size)
                    prefix = torch.arange(24).repeat(4, 1)
                    for _ in range(3):
                        size = prefix.shape[1]
                        cache.start_round(size)
                        if draft:
                            block = cache.generate(prefix, 3)
                        else:
                            proposals = torch.randint(0, 31, (4, 3))
                            block = torch.cat((prefix, proposals), dim=1)
                            cache.generate(block, 1)
                        cached = block[:, :-1] if draft else block
                        expected = model(cached, use_cache=False).logits[:, size - 1:].softmax(-1)
                        torch.testing.assert_close(cache.prob_history, expected)
                        self.assertEqual(cache.prob_history.shape[1], 3 if draft else 4)
                        branch = 2 if accepted else 0
                        if accepted:
                            cache.select_candidate(branch)
                        end = min(size + accepted, cached.shape[1])
                        cache.rollback(end)
                        torch.testing.assert_close(
                            cache.prob_history,
                            expected[branch:branch + 1, :end - size + 1].expand(4, -1, -1),
                        )
                        # Append the correction/bonus token before the next round.
                        prefix = torch.cat(
                            (block[branch:branch + 1, :size + accepted], torch.tensor([[5]])),
                            dim=1,
                        ).repeat(4, 1)
