import torch

from transformers_impl.llavaonevision2 import LlavaOnevision2Config, LlavaOnevision2ForConditionalGeneration
from transformers_impl.llavaonevision2.modeling_llava_onevision2 import _default_patch_positions_from_grid


def _tiny_image_batch():
    config = LlavaOnevision2Config(
        text_config={
            "model_type": "qwen3_5_text",
            "vocab_size": 128,
            "hidden_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "num_hidden_layers": 2,
            "intermediate_size": 128,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_value_head_dim": 32,
            "linear_key_head_dim": 32,
            "pad_token_id": 0,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [6, 5, 5],
            },
        },
        vision_config={
            "hidden_size": 32,
            "out_hidden_size": 64,
            "num_attention_heads": 1,
            "num_hidden_layers": 1,
            "intermediate_size": 64,
            "image_size": 12,
            "patch_size": 2,
            "spatial_merge_size": 3,
        },
        vision_start_token_id=99,
        vision_end_token_id=98,
        image_token_id=100,
        video_token_id=101,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7633)
        model = LlavaOnevision2ForConditionalGeneration(config).eval()
        pixels = torch.randn(18, 12).repeat(2, 1)

    # Each image gives two merged tokens. Only the first row has left padding.
    ids = torch.tensor([[0, 0, 0, 1, 99, 100, 100, 98, 7], [1, 99, 100, 100, 98, 5, 6, 3, 4]])
    grid = torch.tensor([[1, 3, 6], [1, 3, 6]])
    return model, {
        "input_ids": ids,
        "attention_mask": ids.ne(0).long(),
        "pixel_values": pixels,
        "image_grid_thw": grid,
        "patch_positions": _default_patch_positions_from_grid(grid, 3, ids.device),
    }


def test_left_padded_mrope_generation_matches_uncached_logits():
    model, inputs = _tiny_image_batch()
    inputs.update(
        max_new_tokens=3,
        do_sample=False,
        suppress_tokens=[98, 99, 100, 101],
        output_logits=True,
        return_dict_in_generate=True,
    )
    cached = model.generate(**inputs, use_cache=True)
    uncached = model.generate(**inputs, use_cache=False)
    torch.testing.assert_close(torch.stack(cached.logits), torch.stack(uncached.logits), atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_cached_mrope_preserves_custom_2d_positions():
    model, inputs = _tiny_image_batch()
    mask = torch.cat([inputs["attention_mask"], torch.ones(2, 2, dtype=torch.long)], dim=1)

    def decode(position_ids):
        prefill = model(**inputs, use_cache=True)
        return model(
            input_ids=torch.tensor([[26, 97], [39, 125]]),
            attention_mask=mask,
            position_ids=position_ids,
            cache_position=torch.tensor([9, 10]),
            past_key_values=prefill.past_key_values,
            use_cache=True,
        ).logits

    # Only the first entry of row 0 matches its mask-relative position.
    # Keep both custom rows intact before applying the prefill deltas (-5, -2).
    actual = decode(torch.tensor([[6, 27], [30, 31]]))
    expected = decode(torch.tensor([[1, 22], [28, 29]]).expand(3, -1, -1))
    torch.testing.assert_close(actual, expected)
