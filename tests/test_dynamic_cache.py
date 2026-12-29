"""Small random Llama, no downloaded weights or GPU."""
import unittest

import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

from src.kvcache import KVCacheModel


def small_model():
    config = LlamaConfig(
        vocab_size=31,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    return LlamaForCausalLM(config).eval()


class TestDynamicCache(unittest.TestCase):
    @torch.no_grad()
    def test_select_crop_and_resume(self):
        torch.manual_seed(29)
        model = small_model()
        cache = KVCacheModel(model, model.config.vocab_size)
        prefix = torch.tensor([[2, 4, 5], [2, 6, 7]])
        cache.generate(prefix, 2)
        self.assertIsInstance(cache.past_key_values, DynamicCache)
        cache.select_candidate(1)
        cache.rollback(2)
        self.assertEqual(cache.past_key_values.get_seq_length(), 2)
        continuation = torch.tensor([[2, 6, 8], [2, 6, 9]])
        cache.generate(continuation, 1)
        expected = model(continuation, use_cache=False).logits.softmax(-1)
        torch.testing.assert_close(cache.prob_history, expected)
