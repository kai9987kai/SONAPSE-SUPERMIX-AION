"""Regression tests for CPU WhiteMatter inference and cache compatibility."""
import pytest
import torch

from aion.axon.white_matter_ref import MiniatureWhiteMatterLM


@pytest.mark.parametrize("dummy", [False, True])
@pytest.mark.parametrize("bits", [32, 8, 4])
def test_prefill_split_does_not_change_logits_or_cache(dummy, bits):
    torch.manual_seed(1234)
    model = MiniatureWhiteMatterLM(
        vocab_size=256, hidden_size=48, num_layers=4, num_heads=4,
        num_kv_heads=2, num_kv_channels=2, ffn_dim=96, use_dummy_token=dummy,
    ).eval()
    with torch.inference_mode():
        model.kv_pool.k_router.proj.weight.normal_(0, 0.05)
        model.kv_pool.v_router.proj.weight.normal_(0, 0.05)
        tokens = torch.randint(0, 256, (2, 16))
        full, full_cache = model.forward_autoregressive(tokens, cache_bits=bits, return_cache=True)
        for split in (1, 10, 15):
            prefix, cache = model.forward_autoregressive(
                tokens[:, :split], cache_bits=bits, return_cache=True
            )
            pieces = [prefix]
            for i in range(split, tokens.shape[1]):
                logits, cache = model.step_decode(tokens[:, i], cache)
                pieces.append(logits)
            torch.testing.assert_close(torch.cat(pieces, dim=1), full, rtol=0, atol=0)
            torch.testing.assert_close(cache.keys, full_cache.keys, rtol=0, atol=0)
            torch.testing.assert_close(cache.values, full_cache.values, rtol=0, atol=0)
            assert model.reset_cache(cache).real_length == 0
