---
title: PEFT Playground
short_description: Train and compare PEFT adapters interactively
emoji: 🐂
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.1
python_version: "3.13"
app_file: app.py
suggested_hardware: a10g-small
---

# PEFT Playground

Explore PEFT methods interactively by collecting positive and negative replies, training adapters, and comparing their generations with the base model. Train LoRA and other PEFT methods or use Activation Steering to steer the model.

Note: This app is _not_ intended for fine-tuning of the model. The difference is that fine-tuning aims at considerably changing the model outputs, e.g. by teaching the model new capabilities that it didn't have before (say, teaching a coding model about your personal code base). Here we intend to _steer_ the model, which is more like changing its direction without teaching it anything new. So for example, you can steer the model towards replying in German, but only if the model has already been trained on German text; if it has only been trained on English text, you won't be able to steer it towards German.

## Run locally

From the PEFT checkout, install the checkout and the app dependencies.

```sh
python -m pip install -e .
python -m pip install gradio
python examples/activation_steering/space/app.py
```

Open the URL printed by Gradio. Models must be Transformers causal LMs with safetensors weights and a supported built-in architecture. The app uses one CUDA GPU if available and otherwise uses CPU.

## Usage

Here is what the general interface looks like:

<div class="flex flex-col basis-3/4 pl-10 pr-10"><img style="border: 0;box-shadow: none;border-radius: 0;"
src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/peft/peft-llm-steering-space.png" width="100%"></div>

In the following, you will learn how to use the different stages of this app.

### Starting

Enter a Hub model ID and click **Load model**. The app first tries the local cache. If the files are unavailable there, click **Download and load** to fetch them or **Choose another model** to enter a different ID.

### Collect training samples

Chat mode uses the tokenizer's default template when provided. Use plain-text mode for tokenizers without one. You can choose whether to use the chat template (if any exists) or not, and what generation parameters you would like. You can also use greedy sampling by disabling "Sample tokens". For longer replies, increase the **Maximum new tokens**.

Next write your prompt into the **Prompt** field and click **Generate reply**. You will see what the base model would reply to your prompt. Now you can do one of the following:

- If you like the reply and want to reinforce it, add it as a _positive training sample_ by clicking on **Add positive sample**.
- If you don't like the reply and want to steer the model away from answering in this way, add it as a _negative training sample_ by clicking on **Add negative sample**
- If the sample is neither positive nor negative, try another prompt.
- If you want to provide your own answer, just type your text into the **Reply** box. So e.g. if you want the model to answer in German, type your German reply there. Then click **Add positive sample**, since you want the model to be steered in this direction.

Do this a couple of times until you've collected your training dataset. A good starting point is to have 10 samples overall, with at least half being positive samples.

### Editing, saving and loading training samples

After the collection phase, you can review your samples. For this, ensure that the **Samples** tab is active on the right side. Under **Sample library**, you can review each of your training samples. If you want to make changes, just edit the text and click **Save edits**. If you want to completely delete the sample, click **Delete sample**. Finally, if you want to use the sample for generation, click **Use sample prompt**.

When you're done with collecting and editing the training samples, you should save it so that you can reload it in a future session. Click **Import and export samples** > **Export Samples** and download the file to the desired location. You will find that it's just a text file with JSONs for the prompt and reply and some meta data. If you want to load training samples from a previous session, click on **Click to Upload** or drag and drop a file into the field, then click **Append from file**.

### Training

Now that you have the training data and a base model, it's time to train the model. In general, under **New Adapter Name**, you should enter a unique name for the adapter. The other factors depend on the specific PEFT method and are described below.

#### Train an Activation Steering adapter

Click on the **Train Activation Steering** tab on the right side of the app screen. Choose the number of **Neurons to keep** and the **Initial dose**. As a rule of thumb, the higher the number of neurons, the lower the initial dose should be, so e.g. for 4 neurons, try a dose of 0.25. You can also choose the weight that the negative samples should have in the overall loss; positive samples have a weight of 1, so **Negative loss weight** is relative to that. You can set it to 0 to train only on the positive samples.

Once you click **Train adapter**, the Activation Steering adapter is trained. It should be relatively fast to train and require little extra memory, because the adapter is small and we don't need an expensive optimizer. You should see some diagnostics being printed which give you some insights into the training. Take a look to ensure that nothing strange is happening, like huge values for the loss.

#### Train a LoRA adapter

Instead of Activation Steering, you can also train a LoRA adapter. For this, click on the **Train LoRA** tab on the right. Then choose the hyper-parameters for the adapter and training, like the learning rate or the LoRA rank. The defaults should work well out of the box, but do experiment with other settings. In general, in our testing, we found that a very small LoRA rank, as small as 1, is enough to steer the model.

Once you chose the hyper-parameters, click on **Train LoRA**. This requires extra memory for the gradients and optimizer states. By default, activation checkpointing is enabled: It reduces memory usage at the cost of higher runtime, but runtime shouldn't really be an issue here. Moreover, the small LoRA rank also helps with keeping memory down.

Check the training diagnostics for anything fishy, like diverging loss. If everything looks good, proceed to testing the adapter.

#### Train an arbitrary PEFT method

Besides Activation Steering and LoRA, the app also allows to train any arbitrary PEFT method. For this, click on **Train other PEFT method**. The general parameters, like learning rate and `target_modules` are the same as for LoRA. For all other, PEFT method-specific parameters, please enter them into the **Method configuration** field using JSON syntax. So e.g. for IA³, you may enter `{"feedforward_modules": []}` there. We haven't checked good settings for all PEFT methods, but generally it seems like it's best to keep the _learning capacity_ low, e.g. by choosing a low rank or a PEFT method with little learning capacity like IA³.

Once that is done, click **Train adapter** and check the training diagnostics for anything suspicious. If all looks good, proceed to the testing phase.

### Testing the adapter

After you trained an adapter, it is automatically loaded. You can see which adapter is loaded in the **Adapter** field on the left. There, you can also switch between adapters or choose the **Base model**.

Now that you have trained the adapter, try some prompts to see if you could successfully steer it into the direction you wanted. Remember, you can go to the **Samples** tab on the right, select a sample from the **Sample library**, and click **Use sample prompt** to test this prompt. However, also try out prompts that are not in the training set to check for overfitting.

With the generated replies, you can again decide to add them to your training dataset, choosing positive or negative depending on whether you like the reply or not. This way, you can iteratively refine your training dataset, helping you to better steer the model.

For Activation Steering and LoRA, you can also change the scaling of the adapter by adjusting the **Adapter multiplier**. This will change the strength of the adapter on the fly, without the need of retraining. A strength of 1 corresponds to the strength used during training, but it can still be useful to change the value. If you find that the model is not steered enough, i.e. it still replies like the base model, try increasing the multiplier, say to 1.5. On the other hand, if you find that the model outputs non-sense, like a repeating pattern, it means that the adapter could be too strong -- try decreasing the multiplier, e.g. to 0.5. Especially for Activation Steering, we found that very precise choice of the multiplier can be crucial, e.g. 1.55 working but 1.56 not working.

### Saving the adapter

If you like the generations from the trained the adapter, click **Save Selected Adapter** in the training tab on the right. It will be saved in `examples/activation_steering/space/adapters/<adapter-name>` and it will be available to load for future sessions with this app (note that the scaling multiplier is not part of the checkpoint). Move it elsewhere if you don't like the location or share it with other developers on Hugging Face Hub.
