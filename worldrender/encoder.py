import hashlib
import inspect


# Qwen hook adapted from Diffusers. Copyright 2026 The MiniMax and HuggingFace Teams.
# Pipeline assembly adapted from SolarRenderer (Apache-2.0).
def _get_qwen3vl_prompt_embeds(
    text_encoder,
    processor,
    token_ids,
    vision_inputs=None,
    text_encoder_layer=50,
    device=None,
    dtype=None,
):
    import torch

    layers = text_encoder.model.language_model.layers
    if not 0 < text_encoder_layer < len(layers):
        raise ValueError("H3 requires an intermediate, unnormalized decoder state")
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    tags = torch.tensor(
        processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=device
    )
    vision = {
        name: value.to(device, text_encoder.dtype)
        if name.startswith("pixel_")
        else value.to(device)
        for name, value in (vision_inputs or {}).items()
    }
    offload = getattr(text_encoder, "_hf_hook", None)
    if offload is not None and hasattr(offload, "pre_forward"):
        offload.pre_forward(text_encoder)
    selected = []

    def capture(module, args, output):
        selected.append(output)

    handle = layers[text_encoder_layer - 1].register_forward_hook(capture)
    try:
        text_encoder.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            mm_token_type_ids=tags,
            use_cache=False,
            output_hidden_states=False,
            **vision,
        )
        if len(selected) != 1 or not isinstance(selected[0], torch.Tensor):
            raise RuntimeError("Unexpected Qwen decoder output contract")
        return selected[0].to(device=device, dtype=dtype)
    finally:
        handle.remove()


def install_qwen_hook():
    """Replace the pinned helper; fail explicitly if the upstream contract changes."""
    from diffusers.modular_pipelines.minimax_h3 import encoders

    current = encoders.get_qwen3vl_prompt_embeds
    if current is _get_qwen3vl_prompt_embeds:
        return
    digest = hashlib.sha256(inspect.getsource(current).encode()).hexdigest()
    if digest != "77bebbe607aebaf905eee0af05bb95e39190edf89f71543bffaadcd5be2a82f2":
        raise RuntimeError("Unrecognized Diffusers Qwen helper; validate before adapting it")
    encoders.get_qwen3vl_prompt_embeds = _get_qwen3vl_prompt_embeds


def load_encoder(model_path, window_frames):
    import torch
    from diffusers import ModularPipeline
    from diffusers.modular_pipelines import SequentialPipelineBlocks

    install_qwen_hook()
    blocks = ModularPipeline.from_pretrained(model_path).blocks.get_workflow("ref2va").sub_blocks
    selected = SequentialPipelineBlocks.from_blocks_dict(
        {name: blocks[name] for name in ("before_encode", "text_encoder", "vae_encoder")}
    )
    if window_frames > 158:
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline

        class LongReferencePipeline(MiniMaxH3ModularPipeline):
            @property
            def max_duration(self):
                return window_frames / 24

        pipe = LongReferencePipeline(blocks=selected, pretrained_model_name_or_path=model_path)
    else:
        pipe = selected.init_pipeline(model_path)
    # H3's published index references Hub IDs. Resolve components from --model instead.
    pipe.load_components(
        dtype=torch.bfloat16, pretrained_model_name_or_path=model_path, local_files_only=True
    )
    if window_frames > 158:
        # Compact strided VAE tiles before the reflection padding kernel.
        pipe.vae.encoder.register_forward_pre_hook(lambda module, args: (args[0].contiguous(),))
    pipe.register_to_config(reference_image_short_edge=768)
    return pipe
