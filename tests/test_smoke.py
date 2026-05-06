import torch

from ssa_slm import ByteTokenizer, SSASLM, SSASLMConfig
from ssa_slm.data import SyntheticOCRDataset


def small_config():
    return SSASLMConfig(
        vocab_size=258,
        max_seq_len=512,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256,
        local_window=64,
        block_size=32,
        summary_tokens_per_block=2,
        global_memory_tokens=8,
        routed_blocks_k=2,
        mixer_interval=2,
        image_patch_size=8,
        max_image_patches=16,
        audio_feature_dim=16,
        max_audio_tokens=12,
    )


def test_ssa_slm_smoke_forward():
    config = small_config()
    model = SSASLM(config)
    input_ids = torch.randint(0, 255, (2, 128))
    logits = model(input_ids)
    assert logits.shape == (2, 128, config.vocab_size)


def test_ssa_slm_generate_smoke():
    config = small_config()
    model = SSASLM(config)
    tokenizer = ByteTokenizer()
    input_ids = torch.tensor([tokenizer.encode("hello")], dtype=torch.long)
    output_ids = model.generate(input_ids, max_new_tokens=4, do_sample=False)
    assert output_ids.shape[1] == input_ids.shape[1] + 4
    assert output_ids.shape[0] == 1


def test_ssa_slm_multimodal_forward_and_generate():
    config = small_config()
    model = SSASLM(config)
    tokenizer = ByteTokenizer()
    input_ids = torch.tensor([tokenizer.encode("vision")], dtype=torch.long)
    images = torch.randn(1, 3, 32, 32)
    audio = torch.randn(1, 10, config.audio_feature_dim)

    logits = model(input_ids, images=images, audio_features=audio)
    assert logits.shape == (1, input_ids.shape[1], config.vocab_size)

    output_ids = model.generate(
        input_ids,
        max_new_tokens=3,
        do_sample=False,
        images=images,
        audio_features=audio,
    )
    assert output_ids.shape[1] == input_ids.shape[1] + 3


def test_ssa_slm_vision_cross_attention_smoke():
    config = small_config()
    config.use_vision_cross_attention = True
    model = SSASLM(config)
    tokenizer = ByteTokenizer()
    input_ids = torch.tensor([tokenizer.encode("vision")], dtype=torch.long)
    images = torch.randn(1, 3, 32, 32)

    logits = model(input_ids, images=images)
    assert logits.shape == (1, input_ids.shape[1], config.vocab_size)

    output_ids = model.generate(
        input_ids,
        max_new_tokens=3,
        do_sample=False,
        images=images,
    )
    assert output_ids.shape[1] == input_ids.shape[1] + 3


def test_synthetic_ocr_dataset_minimal_prompt_mode():
    tokenizer = ByteTokenizer()
    ds = SyntheticOCRDataset(tokenizer, size=4, synthetic_style="transcript", prompt_style="minimal", seed=3)
    sample = ds[0]
    assert sample.prompt == "ocr:\n"
    assert sample.target


def test_synthetic_ocr_dataset_typed_prompt_mode():
    tokenizer = ByteTokenizer()
    ds = SyntheticOCRDataset(tokenizer, size=8, synthetic_style="templated", prompt_style="typed", seed=5)
    prompts = {ds[i].prompt for i in range(len(ds))}
    assert any(prompt in {"ocr document:\n", "read network diagram:\n"} for prompt in prompts)
