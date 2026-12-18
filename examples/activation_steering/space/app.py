# Copyright 2026-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import gradio as gr
from steering import (
    ADAPTER_LABELS,
    DEFAULT_MODEL,
    DEFAULT_NEGATIVE_LOSS_WEIGHT,
    OTHER_PEFT_METHODS,
    Sample,
    SteeringSession,
    generic_peft_config,
    read_samples,
)


TRAINING_PROGRESS = gr.Progress()
NEGATIVE_LOSS_WEIGHT_INFO = "0 skips negative replies. 1 applies their reversed loss at full weight. 2 doubles it."


def adapter_choices(session: SteeringSession, selected: str = "base"):
    choices = [("Base model", "base")]
    choices.extend(
        (f"{name} · {ADAPTER_LABELS[checkpoint.peft_type]} · session", f"session:{name}")
        for (model_id, name), checkpoint in session.trained_adapters.items()
        if model_id == session.model_id
    )
    choices.extend(
        (f"{name} · {ADAPTER_LABELS[checkpoint.peft_type]} · disk", f"disk:{name}")
        for name, checkpoint in session.saved_adapters().items()
    )
    return gr.update(choices=choices, value=selected)


def generate(
    session: SteeringSession,
    prompt: str | None,
    chat: bool,
    instruction: str | None,
    tokens: int,
    adapter: str,
    scale: float,
    do_sample: bool = False,
    temperature: float | None = 0.7,
    top_p: float | None = 0.8,
    top_k: int | None = 20,
    num_beams: int | None = None,
    length_penalty: float | None = 1.0,
    repetition_penalty: float | None = None,
    presence_penalty: float | None = 0.0,
) -> str:
    generation_kwargs = {}
    if do_sample:
        if any(value is None for value in (temperature, top_p, top_k)):
            raise ValueError("Set temperature, top-p, and top-k when sampling is enabled.")
        generation_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)

    # Zero and blank both defer to the model's generation config for these overrides.
    if num_beams:
        generation_kwargs["num_beams"] = num_beams
        if num_beams > 1 and length_penalty is not None:
            generation_kwargs["length_penalty"] = length_penalty

    if repetition_penalty:
        generation_kwargs["repetition_penalty"] = repetition_penalty

    return session.generate(
        prompt,
        chat,
        instruction,
        int(tokens),
        session.checkpoint_for(adapter),
        scale,
        do_sample=do_sample,
        presence_penalty=presence_penalty,
        **generation_kwargs,
    )


def sample_choices(session: SteeringSession, selected: str | None = None):
    choices = [
        (f"{index + 1}. {sample.label.capitalize()} · {' '.join(sample.prompt.split())[:72]}", str(index))
        for index, sample in enumerate(session.samples)
    ]
    positive = sum(sample.label == "positive" for sample in session.samples)
    return gr.update(choices=choices, value=selected), f"{positive} positive · {len(choices) - positive} negative"


def sample_index(session: SteeringSession, selection: str | None) -> int:
    if selection is None:
        raise ValueError("Choose a sample.")

    index = int(selection)
    if not 0 <= index < len(session.samples):
        raise ValueError("Choose a sample from the current list.")
    return index


def add_sample(session, prompt, reply, chat, label):
    session.samples.append(Sample(prompt, reply, label, chat))
    return sample_choices(session, str(len(session.samples) - 1))


def inspect_sample(session: SteeringSession, selection: str | None):
    if selection is None:
        return "", "", "positive", False

    sample = session.samples[sample_index(session, selection)]
    return sample.prompt, sample.reply, sample.label, sample.chat_template


def edit_sample(session, selection, prompt, reply, label, chat):
    session.samples[sample_index(session, selection)] = Sample(prompt, reply, label, chat)
    return sample_choices(session, selection)


def delete_sample(session, selection):
    del session.samples[sample_index(session, selection)]
    return sample_choices(session)


def try_sample(session, selection):
    sample = session.samples[sample_index(session, selection)]
    return sample.prompt, sample.chat_template, "", ""


def import_samples(session: SteeringSession, path: str | None):
    samples = read_samples(path)
    first_new_sample = str(len(session.samples))
    session.samples.extend(samples)
    return *sample_choices(session, first_new_sample), None


def train_adapter(
    session: SteeringSession,
    name,
    num_neurons,
    init_val,
    targets,
    skip_last,
    negative_loss_weight: float = DEFAULT_NEGATIVE_LOSS_WEIGHT,
    multiplier=1.0,
    progress=TRAINING_PROGRESS,
):
    """Train Activation Steering"""
    diagnostics = session.train(
        name,
        int(num_neurons),
        init_val,
        targets,
        int(skip_last),
        progress,
        negative_loss_weight=negative_loss_weight,
        multiplier=multiplier,
    )
    name = name.strip()
    return adapter_choices(session, f"session:{name}"), f"Trained {name}. Generate to try it.", name, diagnostics


def train_lora_adapter(
    session: SteeringSession,
    name: str,
    epochs: int,
    learning_rate: float,
    rank: int,
    lora_alpha: int,
    batch_size: int,
    activation_checkpointing: bool,
    negative_loss_weight: float = DEFAULT_NEGATIVE_LOSS_WEIGHT,
    target_modules: str | None = "all-linear",
    target_parameters: str | None = None,
    progress=TRAINING_PROGRESS,
):
    """Train LoRA"""
    diagnostics = session.train_lora(
        name,
        epochs=epochs,
        learning_rate=learning_rate,
        rank=rank,
        lora_alpha=lora_alpha,
        batch_size=batch_size,
        activation_checkpointing=activation_checkpointing,
        negative_loss_weight=negative_loss_weight,
        progress=progress,
        target_modules=target_modules,
        target_parameters=target_parameters,
    )
    name = name.strip()
    return adapter_choices(session, f"session:{name}"), f"Trained {name}. Generate to try it.", name, diagnostics


def train_generic_adapter(
    session: SteeringSession,
    name: str,
    method: str,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    activation_checkpointing: bool,
    negative_loss_weight: float,
    target_modules: str | None,
    config_json: str | None,
    progress=TRAINING_PROGRESS,
):
    """Train a PEFT method other than Activation Steering or LoRA"""
    config = generic_peft_config(method, target_modules, config_json)
    diagnostics = session.train_peft(
        name, config, epochs, learning_rate, batch_size, activation_checkpointing, negative_loss_weight, progress
    )
    name = name.strip()
    return adapter_choices(session, f"session:{name}"), f"Trained {name}. Generate to try it.", name, diagnostics


def save_adapter(session, selection, name):
    path = session.save_adapter(selection, name)
    return adapter_choices(session, f"disk:{path.name}"), f"Saved {path.name} to {path}."


def optimizer_settings():
    with gr.Row():
        epochs = gr.Number(value=5, minimum=1, precision=0, label="Epochs")
        lr = gr.Number(value=0.0002, minimum=0, step=0.0001, label="Learning rate")
        batch_size = gr.Number(value=1, minimum=1, precision=0, label="Batch size")

    targets = gr.Textbox(
        value="all-linear",
        label="Target modules",
        info='Enter a regex, `all-linear`, or a JSON list such as `["q_proj", "v_proj"]`. '
        "Leave blank for the PEFT default where available. Use `[]` for parameter-only targeting.",
    )
    checkpointing = gr.Checkbox(
        value=True,
        label="Activation checkpointing",
        info="Recompute activations during backward to save memory.",
    )
    negative_weight = gr.Slider(
        0.0,
        2.0,
        value=DEFAULT_NEGATIVE_LOSS_WEIGHT,
        step=0.1,
        label="Negative loss weight",
        info=NEGATIVE_LOSS_WEIGHT_INFO,
    )
    return epochs, lr, batch_size, targets, checkpointing, negative_weight


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="PEFT Playground") as demo:
        session = gr.State(SteeringSession(), delete_callback=SteeringSession.close)
        gr.Markdown("# PEFT Playground\nCollect example replies, train PEFT adapters, and compare model behavior.")

        with gr.Row():
            model_id = gr.Textbox(
                value=DEFAULT_MODEL,
                label="Hugging Face model ID",
                info="Load a model from the local cache or approve a download.",
                scale=4,
            )
            load = gr.Button("Load model", variant="primary")

        model_status = gr.Textbox(
            value="Choose a model to begin.", show_label=False, interactive=False, container=False
        )
        with gr.Group(visible=False) as download_prompt:
            download_message = gr.Markdown()
            with gr.Row():
                download = gr.Button("Download and load", variant="primary")
                choose_another = gr.Button("Choose another model")

        with gr.Row():
            with gr.Column(scale=6):
                gr.Markdown("## Generate")
                with gr.Row():
                    adapter = gr.Dropdown(
                        choices=[("Base model", "base")],
                        value="base",
                        label="Adapter",
                        info="The selected adapter is loaded when you generate.",
                    )
                    scale = gr.Number(
                        value=1.0,
                        step=0.1,
                        label="Adapter multiplier",
                        info="For LoRA and Activation Steering, 0 removes the adapter's effect and negative values reverse it. "
                        "Use 1 for other PEFT methods.",
                    )
                prompt = gr.Textbox(label="Prompt", lines=3, placeholder="Tell me about your weekend.")
                with gr.Row():
                    use_chat = gr.Checkbox(value=True, label="Use the model's chat template")
                    tokens = gr.Slider(1, 2048, value=64, step=1, label="Maximum new tokens")

                with gr.Accordion("Optional system instruction", open=False):
                    instruction = gr.Textbox(
                        value="",
                        label="System instruction",
                        info="Used only for chat generation. Saved samples use the user prompt and reply.",
                        placeholder="Always reply in German.",
                    )

                with gr.Accordion("Generation settings", open=False):
                    do_sample = gr.Checkbox(label="Sample tokens", info="Turn on temperature, top-p, and top-k.")
                    with gr.Row():
                        temperature = gr.Number(
                            value=0.7, minimum=0.01, step=0.05, label="Temperature", interactive=False
                        )
                        top_p = gr.Number(value=0.8, minimum=0, maximum=1, step=0.05, label="Top-p", interactive=False)
                        top_k = gr.Number(
                            value=20,
                            minimum=0,
                            precision=0,
                            label="Top-k",
                            interactive=False,
                            info="0 disables top-k.",
                        )
                    with gr.Row():
                        num_beams = gr.Number(
                            value=0,
                            label="Beam count",
                            minimum=0,
                            precision=0,
                            info="0 uses the model default. Use 2 or more for beam search.",
                        )
                        length_penalty = gr.Number(
                            value=1.0,
                            step=0.1,
                            label="Beam length penalty",
                            info="Applies when beam count is 2 or more.",
                        )
                    with gr.Row():
                        repetition_penalty = gr.Number(
                            value=0,
                            label="Repetition penalty",
                            minimum=0,
                            step=0.1,
                            info="0 uses the model default. Values above 1 discourage repetition.",
                        )
                        presence_penalty = gr.Number(
                            value=0.0,
                            step=0.1,
                            label="Presence penalty",
                            info="Positive values discourage tokens already generated in this reply. 0 turns it off.",
                        )

                generate_button = gr.Button("Generate reply", variant="primary")
                reply = gr.Textbox(
                    label="Reply",
                    lines=6,
                    info="Generate, edit, or write a reply. Samples use the chat setting above.",
                )
                with gr.Row():
                    positive = gr.Button("Add positive sample")
                    negative = gr.Button("Add negative sample")

            with gr.Column(scale=5):
                with gr.Tab("Samples"):
                    gr.Markdown(
                        "Positive replies show the behavior to encourage. Negative replies show what to steer away from."
                    )
                    counts = gr.Markdown("0 positive · 0 negative")
                    samples = gr.Dropdown(label="Sample library", choices=[], value=None)
                    edit_prompt = gr.Textbox(label="Sample prompt", lines=2)
                    edit_reply = gr.Textbox(label="Sample reply", lines=4)

                    with gr.Row():
                        edit_label = gr.Radio(["positive", "negative"], value="positive", label="Label")
                        edit_chat = gr.Checkbox(label="Use chat template for this sample")

                    with gr.Row():
                        update = gr.Button("Save edits")
                        delete = gr.Button("Delete sample", variant="stop")
                        try_prompt = gr.Button("Use sample prompt")

                    with gr.Accordion("Import and export samples", open=False):
                        file_input = gr.File(label="Sample text file", file_types=[".txt", ".jsonl"], type="filepath")
                        with gr.Row():
                            import_button = gr.Button("Append from file")
                            export = gr.Button("Export samples")
                        file_output = gr.File(label="Download sample file", interactive=False)

                with gr.Tab("Train Activation Steering"):
                    gr.Markdown(
                        "Calibrate on the reference passage, then select the neurons with the strongest gradients. "
                        "Only reply tokens contribute to the loss."
                    )
                    train_name = gr.Textbox(label="New adapter name", placeholder="german")
                    steer_negative_weight = gr.Slider(
                        0.0,
                        2.0,
                        value=DEFAULT_NEGATIVE_LOSS_WEIGHT,
                        step=0.1,
                        label="Negative loss weight",
                        info=NEGATIVE_LOSS_WEIGHT_INFO,
                    )

                    with gr.Row():
                        neurons = gr.Number(value=4, minimum=1, precision=0, label="Neurons to keep")
                        dose = gr.Number(
                            value=0.5,
                            step=0.1,
                            label="Initial dose",
                            info="Magnitude of the intervention at each selected neuron.",
                        )

                    with gr.Accordion("Projection targets", open=False):
                        targets = gr.Textbox(
                            value="down_proj",
                            label="Module suffixes",
                            info="Separate suffixes with commas. For GPT-2, use mlp.c_proj. For OPT, use fc2.",
                        )
                        skip_last = gr.Number(
                            value=2,
                            minimum=0,
                            precision=0,
                            label="Skip final layers",
                            info="The recipe skips the final two layers, which often steer individual tokens.",
                        )

                    train = gr.Button("Train adapter", variant="primary")
                    steering_diagnostics = gr.Textbox(
                        label="Activation Steering diagnostics",
                        lines=7,
                        interactive=False,
                        info="Loss compares the base and steered models, with each training reply weighted equally.",
                    )

                    gr.Markdown(
                        "Save the selected adapter as a PEFT checkpoint so it can be loaded in a later session."
                    )
                    save_name = gr.Textbox(label="Save to disk as")
                    save = gr.Button("Save selected adapter")
                    adapter_status = gr.Textbox(label="Adapter status", interactive=False)

                with gr.Tab("Train LoRA"):
                    gr.Markdown("Train a low-rank adapter on the same reply tokens.")
                    lora_name = gr.Textbox(label="New adapter name", placeholder="german-lora")
                    with gr.Row():
                        rank = gr.Number(value=1, minimum=1, precision=0, label="Rank")
                        alpha = gr.Number(value=2, minimum=1, precision=0, label="LoRA alpha")

                    epochs, lr, batch_size, lora_targets, checkpointing, lora_negative_weight = optimizer_settings()
                    lora_parameters = gr.Textbox(
                        value=None,
                        label="Target parameters",
                        info="Optional JSON list of parameter names, for example expert weights in MoE models.",
                        placeholder='["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]',
                    )

                    train_lora = gr.Button("Train LoRA", variant="primary")
                    lora_diagnostics = gr.Textbox(
                        label="LoRA training diagnostics",
                        lines=4,
                        interactive=False,
                        info="Epoch averages. Gradient norms are measured before clipping.",
                    )
                    lora_save_name = gr.Textbox(label="Save to disk as")
                    lora_save = gr.Button("Save selected adapter")
                    lora_status = gr.Textbox(label="Adapter status", interactive=False)

                with gr.Tab("Train other PEFT method"):
                    gr.Markdown(
                        "Train another PEFT method using the shared reply loss. "
                        "Some methods require specialized training and may be incompatible with this loop."
                    )
                    generic_name = gr.Textbox(label="New adapter name")
                    method = gr.Dropdown(
                        choices=sorted(
                            (ADAPTER_LABELS[peft_type], peft_type.value) for peft_type in OTHER_PEFT_METHODS
                        ),
                        value=None,
                        label="PEFT method",
                    )
                    (
                        generic_epochs,
                        generic_lr,
                        generic_batch_size,
                        generic_targets,
                        generic_checkpointing,
                        generic_negative_weight,
                    ) = optimizer_settings()

                    config_json = gr.Textbox(
                        value="{}",
                        lines=5,
                        label="Method configuration (JSON)",
                        info="Enter the selected config's keyword arguments. JSON values override target settings.",
                    )
                    train_generic = gr.Button("Train adapter", variant="primary")
                    generic_diagnostics = gr.Textbox(
                        label="PEFT training diagnostics",
                        lines=4,
                        interactive=False,
                        info="Epoch averages. Gradient norms are measured before clipping.",
                    )
                    generic_save_name = gr.Textbox(label="Save to disk as")
                    generic_save = gr.Button("Save selected adapter")
                    generic_status = gr.Textbox(label="Adapter status", interactive=False)

        def finish_loading(state: SteeringSession):
            has_template = state.has_chat_template()
            template_status = (
                "Chat template available." if has_template else "This tokenizer provides no default chat template."
            )
            num_layers = state.model.config.get_text_config().num_hidden_layers

            return {
                session: state,
                model_id: gr.update(value=state.model_id, interactive=True),
                load: gr.update(interactive=True),
                download_prompt: gr.update(visible=False),
                model_status: f"Loaded {state.model_id} on {state.model.device}. {template_status}",
                use_chat: has_template,
                adapter: adapter_choices(state),
                skip_last: gr.update(value=min(2, num_layers - 1), maximum=num_layers - 1),
                reply: "",
            }

        def load_model(state: SteeringSession, requested_id: str):
            requested_id = requested_id.strip()
            state.pending_model_id = None

            if state.load_model(requested_id):
                return finish_loading(state)

            # Keep the confirmation bound to this ID and leave the generation controls in place.
            state.pending_model_id = requested_id
            return {
                session: state,
                model_id: gr.update(value=requested_id, interactive=False),
                load: gr.update(interactive=False),
                download_prompt: gr.update(visible=True),
                download_message: (
                    f"A local copy of `{requested_id}` could not be loaded. Download it from the Hugging Face Hub?"
                ),
            }

        def download_model(state: SteeringSession):
            requested_id = state.pending_model_id
            if requested_id is None:
                raise ValueError("Click Load model first to check the cache.")

            state.load_model(requested_id, allow_download=True)
            state.pending_model_id = None
            return finish_loading(state)

        def cancel_download(state: SteeringSession):
            state.pending_model_id = None
            return {
                session: state,
                model_id: gr.update(interactive=True),
                load: gr.update(interactive=True),
                download_prompt: gr.update(visible=False),
            }

        # Serialize callbacks so model changes, generation, and training can safely reuse the same weights.
        queue = {"concurrency_id": "steering", "concurrency_limit": 1}
        model_outputs = [
            session,
            model_id,
            load,
            download_prompt,
            download_message,
            model_status,
            use_chat,
            adapter,
            skip_last,
            reply,
        ]
        load.click(load_model, [session, model_id], model_outputs, **queue)
        download.click(download_model, session, model_outputs, **queue)
        choose_another.click(cancel_download, session, model_outputs, **queue)

        do_sample.change(
            lambda enabled: [gr.update(interactive=enabled) for _ in range(3)],
            do_sample,
            [temperature, top_p, top_k],
            queue=False,
            api_visibility="private",
        )
        generation_inputs = [
            session,
            prompt,
            use_chat,
            instruction,
            tokens,
            adapter,
            scale,
            do_sample,
            temperature,
            top_p,
            top_k,
            num_beams,
            length_penalty,
            repetition_penalty,
            presence_penalty,
        ]
        generate_button.click(generate, generation_inputs, reply, **queue)
        positive.click(
            lambda state, prompt, reply, chat: add_sample(state, prompt, reply, chat, "positive"),
            [session, prompt, reply, use_chat],
            [samples, counts],
            api_name="add_positive",
            **queue,
        )
        negative.click(
            lambda state, prompt, reply, chat: add_sample(state, prompt, reply, chat, "negative"),
            [session, prompt, reply, use_chat],
            [samples, counts],
            api_name="add_negative",
            **queue,
        )

        samples.change(inspect_sample, [session, samples], [edit_prompt, edit_reply, edit_label, edit_chat], **queue)
        update.click(
            edit_sample, [session, samples, edit_prompt, edit_reply, edit_label, edit_chat], [samples, counts], **queue
        )
        delete.click(delete_sample, [session, samples], [samples, counts], **queue)
        try_prompt.click(try_sample, [session, samples], [prompt, use_chat, reply, instruction], **queue)
        import_button.click(import_samples, [session, file_input], [samples, counts, file_input], **queue)
        export.click(SteeringSession.export_samples, session, file_output, api_name="export_samples", **queue)

        train.click(
            train_adapter,
            [session, train_name, neurons, dose, targets, skip_last, steer_negative_weight, scale],
            [adapter, adapter_status, save_name, steering_diagnostics],
            **queue,
        )
        save.click(save_adapter, [session, adapter, save_name], [adapter, adapter_status], **queue)

        train_lora.click(
            train_lora_adapter,
            [
                session,
                lora_name,
                epochs,
                lr,
                rank,
                alpha,
                batch_size,
                checkpointing,
                lora_negative_weight,
                lora_targets,
                lora_parameters,
            ],
            [adapter, lora_status, lora_save_name, lora_diagnostics],
            **queue,
        )
        lora_save.click(
            save_adapter,
            [session, adapter, lora_save_name],
            [adapter, lora_status],
            api_name="save_lora_adapter",
            **queue,
        )

        train_generic.click(
            train_generic_adapter,
            [
                session,
                generic_name,
                method,
                generic_epochs,
                generic_lr,
                generic_batch_size,
                generic_checkpointing,
                generic_negative_weight,
                generic_targets,
                config_json,
            ],
            [adapter, generic_status, generic_save_name, generic_diagnostics],
            **queue,
        )
        generic_save.click(
            save_adapter,
            [session, adapter, generic_save_name],
            [adapter, generic_status],
            api_name="save_generic_adapter",
            **queue,
        )

    return demo


if __name__ == "__main__":
    build_demo().queue().launch(
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        show_error=True,
        max_file_size="5mb",
    )
