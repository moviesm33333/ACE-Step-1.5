"""
Gradio UI Settings Tab Module
Contains service configuration and model settings
"""
import sys
import gradio as gr
from acestep.gradio_ui.i18n import t


def create_settings_section(dit_handler, llm_handler, init_params=None, language='en') -> dict:
    """Create settings tab with service configuration

    Args:
        dit_handler: DiT handler instance
        llm_handler: LM handler instance
        init_params: Dictionary containing initialization parameters and state.
                    If None, service will not be pre-initialized.
        language: UI language code ('en', 'zh', 'ja')
    """
    # Check if service is pre-initialized
    service_pre_initialized = init_params is not None and init_params.get('pre_initialized', False)

    # Check if running in service mode (restricted UI)
    service_mode = init_params is not None and init_params.get('service_mode', False)

    # Get current language from init_params if available
    current_language = init_params.get('language', language) if init_params else language

    # Determine default offload setting
    default_offload = True
    try:
        import torch
        if hasattr(torch, 'xpu') and torch.xpu.is_available():
            default_offload = False
    except ImportError:
        pass

    with gr.Tab(t("service.title")):
        gr.HTML("""
        <div style="text-align: center; padding: 10px; margin-bottom: 15px;">
            <h2>⚙️ Service Configuration</h2>
            <p>Configure models, device, and advanced settings</p>
        </div>
        """)

        # Language selector at the top
        with gr.Row():
            language_dropdown = gr.Dropdown(
                choices=[
                    ("English", "en"),
                    ("中文", "zh"),
                    ("日本語", "ja"),
                ],
                value=current_language,
                label=t("service.language_label"),
                info=t("service.language_info"),
                scale=1,
            )

        gr.HTML("<hr><h3>🎯 Model Selection</h3>")

        # Dropdown options section - all dropdowns grouped together
        with gr.Row(equal_height=True):
            with gr.Column(scale=4):
                # Set checkpoint value from init_params if pre-initialized
                checkpoint_value = init_params.get('checkpoint') if service_pre_initialized else None
                checkpoint_dropdown = gr.Dropdown(
                    label=t("service.checkpoint_label"),
                    choices=dit_handler.get_available_checkpoints(),
                    value=checkpoint_value,
                    info=t("service.checkpoint_info")
                )
            with gr.Column(scale=1, min_width=90):
                refresh_btn = gr.Button(t("service.refresh_btn"), size="sm")

        with gr.Row():
            # Get available acestep-v15- model list
            available_models = dit_handler.get_available_acestep_v15_models()
            default_model = "acestep-v15-turbo" if "acestep-v15-turbo" in available_models else (available_models[0] if available_models else None)

            # Set config_path value from init_params if pre-initialized
            config_path_value = init_params.get('config_path', default_model) if service_pre_initialized else default_model
            config_path = gr.Dropdown(
                label=t("service.model_path_label"),
                choices=available_models,
                value=config_path_value,
                info=t("service.model_path_info")
            )
            # Set device value from init_params if pre-initialized
            device_value = init_params.get('device', 'auto') if service_pre_initialized else 'auto'
            device = gr.Dropdown(
                choices=["auto", "cuda", "mps", "xpu", "cpu"],
                value=device_value,
                label=t("service.device_label"),
                info=t("service.device_info")
            )

        with gr.Row():
            # Get available 5Hz LM model list
            available_lm_models = llm_handler.get_available_5hz_lm_models()
            default_lm_model = "acestep-5Hz-lm-0.6B" if "acestep-5Hz-lm-0.6B" in available_lm_models else (available_lm_models[0] if available_lm_models else None)

            # Set lm_model_path value from init_params if pre-initialized
            lm_model_path_value = init_params.get('lm_model_path', default_lm_model) if service_pre_initialized else default_lm_model
            lm_model_path = gr.Dropdown(
                label=t("service.lm_model_path_label"),
                choices=available_lm_models,
                value=lm_model_path_value,
                info=t("service.lm_model_path_info")
            )
            # Set backend value from init_params if pre-initialized
            backend_value = init_params.get('backend', 'vllm') if service_pre_initialized else 'vllm'
            backend_dropdown = gr.Dropdown(
                choices=["vllm", "pt", "mlx"],
                value=backend_value,
                label=t("service.backend_label"),
                info=t("service.backend_info")
            )

        gr.HTML("<hr><h3>🔧 Optimization Settings</h3>")

        # Checkbox options section - all checkboxes grouped together
        from acestep.gpu_config import get_global_gpu_config
        gpu_config = init_params.get('gpu_config') if init_params else None
        if gpu_config is None:
            gpu_config = get_global_gpu_config()

        lm_initialized = init_params.get('init_llm', False) if init_params else False
        init_lm_default = gpu_config.init_lm_default

        with gr.Row():
            # Set init_llm value from init_params if pre-initialized, otherwise use GPU config default
            init_llm_value = init_params.get('init_llm', init_lm_default) if service_pre_initialized else init_lm_default
            init_llm_checkbox = gr.Checkbox(
                label=t("service.init_llm_label"),
                value=init_llm_value,
                info=t("service.init_llm_info"),
            )
            # Auto-detect flash attention availability
            flash_attn_available = dit_handler.is_flash_attention_available(device_value)
            # Set use_flash_attention value from init_params if pre-initialized
            use_flash_attention_value = init_params.get('use_flash_attention', flash_attn_available) if service_pre_initialized else flash_attn_available
            use_flash_attention_checkbox = gr.Checkbox(
                label=t("service.flash_attention_label"),
                value=use_flash_attention_value,
                interactive=flash_attn_available,
                info=t("service.flash_attention_info_enabled") if flash_attn_available else t("service.flash_attention_info_disabled")
            )
            # Set offload_to_cpu value from init_params if pre-initialized (default True)
            offload_to_cpu_value = init_params.get('offload_to_cpu', default_offload) if service_pre_initialized else default_offload
            offload_to_cpu_checkbox = gr.Checkbox(
                label=t("service.offload_cpu_label"),
                value=offload_to_cpu_value,
                info=t("service.offload_cpu_info")
            )

        with gr.Row():
            # Set offload_dit_to_cpu value from init_params if pre-initialized (default True)
            offload_dit_to_cpu_value = init_params.get('offload_dit_to_cpu', default_offload) if service_pre_initialized else default_offload
            offload_dit_to_cpu_checkbox = gr.Checkbox(
                label=t("service.offload_dit_cpu_label"),
                value=offload_dit_to_cpu_value,
                info=t("service.offload_dit_cpu_info")
            )
            # Set compile_model value from init_params if pre-initialized (default True)
            compile_model_value = init_params.get('compile_model', True) if service_pre_initialized else True
            compile_model_checkbox = gr.Checkbox(
                label=t("service.compile_model_label"),
                value=compile_model_value,
                info=t("service.compile_model_info")
            )
            # Set quantization value from init_params if pre-initialized.
            # Default to False on macOS to avoid torchao incompatibilities.
            default_quantization = False if sys.platform == "darwin" else True
            quantization_value = init_params.get('quantization', default_quantization) if service_pre_initialized else default_quantization
            quantization_checkbox = gr.Checkbox(
                label=t("service.quantization_label"),
                value=quantization_value,
                info=t("service.quantization_info")
            )

        gr.HTML("<hr>")

        init_btn = gr.Button(t("service.init_btn"), variant="primary", size="lg")
        # Set init_status value from init_params if pre-initialized
        init_status_value = init_params.get('init_status', '') if service_pre_initialized else ''
        init_status = gr.Textbox(label=t("service.status_label"), interactive=False, lines=3, value=init_status_value)

        # LoRA Configuration Section
        gr.HTML("<hr><h3>🔧 LoRA Adapter</h3>")
        with gr.Row():
            lora_path = gr.Textbox(
                label="LoRA Path",
                placeholder="./lora_output/final/adapter",
                info="Path to trained LoRA adapter directory",
                scale=3,
            )
            load_lora_btn = gr.Button("📥 Load LoRA", variant="secondary", scale=1)
            unload_lora_btn = gr.Button("🗑️ Unload", variant="secondary", scale=1)
        with gr.Row():
            use_lora_checkbox = gr.Checkbox(
                label="Use LoRA",
                value=False,
                info="Enable LoRA adapter for inference",
                scale=1,
            )
            lora_scale_slider = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                value=1.0,
                step=0.05,
                label="LoRA Scale",
                info="LoRA influence strength (0=disabled, 1=full)",
                scale=2,
            )
            lora_status = gr.Textbox(
                label="LoRA Status",
                value="No LoRA loaded",
                interactive=False,
                scale=2,
            )

    return {
        "language_dropdown": language_dropdown,
        "checkpoint_dropdown": checkpoint_dropdown,
        "refresh_btn": refresh_btn,
        "config_path": config_path,
        "device": device,
        "init_btn": init_btn,
        "init_status": init_status,
        "lm_model_path": lm_model_path,
        "init_llm_checkbox": init_llm_checkbox,
        "backend_dropdown": backend_dropdown,
        "use_flash_attention_checkbox": use_flash_attention_checkbox,
        "offload_to_cpu_checkbox": offload_to_cpu_checkbox,
        "offload_dit_to_cpu_checkbox": offload_dit_to_cpu_checkbox,
        "compile_model_checkbox": compile_model_checkbox,
        "quantization_checkbox": quantization_checkbox,
        # LoRA components
        "lora_path": lora_path,
        "load_lora_btn": load_lora_btn,
        "unload_lora_btn": unload_lora_btn,
        "use_lora_checkbox": use_lora_checkbox,
        "lora_scale_slider": lora_scale_slider,
        "lora_status": lora_status,
    }
