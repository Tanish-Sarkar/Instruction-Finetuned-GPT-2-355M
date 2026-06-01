# Instruction Fine-Tuning GPT-2

This repository contains a modular implementation for instruction fine-tuning a GPT-2 model (specifically GPT-2 Medium with 355M parameters) using a custom instruction dataset in the Alpaca format.

## Table of Contents
- [Instruction Fine-Tuning](#instruction-fine-tuning)
- [Alpaca Format](#alpaca-format)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Training Process](#training-process)
- [Evaluation](#evaluation)

---

## Instruction Fine-Tuning
Instruction fine-tuning is the process of training a pretrained Large Language Model (LLM) to follow specific instructions. While base LLMs are trained to predict the next token on a massive corpus of text, they may not naturally understand how to behave as an assistant or perform specific tasks. By fine-tuning the model on a supervised dataset of instructions and their corresponding desired outputs, we "steer" the model to be more helpful and responsive to human commands.

## Alpaca Format
This project utilizes the **Alpaca** prompt style, a widely used template for instruction following. The format structures the data into three main parts:
- **Instruction**: A clear command or task description.
- **Input** (Optional): Additional context or data needed for the task.
- **Response**: The expected output from the model.

**Example Template:**
```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}
```

---

## Training Process

The training loop follows a standard supervised fine-tuning (SFT) approach. Below is the ASCII chart of the training process:

```text
┌──────────────────────────────┐
│ Start train_model_simple()   │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ Initialize:                  │
│ train_losses = []            │
│ val_losses = []              │
│ track_tokens_seen = []       │
│ tokens_seen = 0              │
│ global_step = -1             │
└──────────────┬───────────────┘
               │
               ▼
       ┌─────────────────┐
       │ For each epoch  │
       │ in num_epochs   │
       └───────┬─────────┘
               │
               ▼
┌──────────────────────────────┐
│ model.train()                │
│ Set training mode            │
└──────────────┬───────────────┘
               │
               ▼
      ┌───────────────────────┐
      │ For each batch in     │
      │ train_loader          │
      └──────────┬────────────┘
                 │
                 ▼
┌──────────────────────────────┐
│ optimizer.zero_grad()        │
│ Clear old gradients          │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ loss = calc_loss_batch()     │
│ Forward pass + loss          │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ loss.backward()              │
│ Compute gradients            │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ optimizer.step()             │
│ Update weights               │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ tokens_seen +=               │
│ input_batch.numel()          │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ global_step += 1             │
└──────────────┬───────────────┘
               │
               ▼
        ┌─────────────────┐
        │ global_step %   │
        │ eval_freq == 0? │
        └───────┬─────────┘
            Yes │ No
                │
                ▼
     ┌───────────────────────┐
     │ Continue training     │
     │ next batch            │
     └───────────────────────┘

Yes branch:
     ▼
┌──────────────────────────────┐
│ evaluate_model()             │
│ Compute train_loss           │
│ Compute val_loss             │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ Append losses to lists       │
│ Append tokens_seen           │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ Print progress               │
│ Train loss / Val loss        │
└──────────────┬───────────────┘
               │
               ▼
      (Back to next batch)

─────────────────────────────────
After all batches in an epoch:
─────────────────────────────────

               ▼
┌──────────────────────────────┐
│ generate_and_print_sample()  │
│ Generate sample text         │
└──────────────┬───────────────┘
               │
               ▼
        ┌─────────────────┐
        │ More epochs?    │
        └───────┬─────────┘
            Yes │ No
                │
                ▼
      Back to epoch loop

No branch:
               ▼
┌──────────────────────────────┐
│ Return:                      │
│ train_losses                 │
│ val_losses                   │
│ track_tokens_seen            │
└──────────────┬───────────────┘
               │
               ▼
            End
```

### Loss Visualization
![Training Loss Plot](instruction-fintuning-loss-plot.png)

---

## Project Structure
- `main.py`: The entry point for downloading data, model, and starting the training process.
- `evaluate.py`: Script to evaluate the fine-tuned model's responses using Llama 3 via Ollama.
- `src/`: Core logic modules.
    - `config.py`: Model and training configurations.
    - `model.py`: GPT-2 architecture implementation.
    - `data_utils.py`: Dataset and DataLoader utilities.
    - `train_utils.py`: Training logic and loss calculations.
    - `inference_utils.py`: Text generation logic.
    - `download_utils.py`: Data and weight downloaders.
- `data/`: Directory for input and generated datasets.

---

## Getting Started

### Prerequisites
- Python 3.8+
- PyTorch
- [Ollama](https://ollama.com/) (Required for evaluation with Llama 3)

### Installation
1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd Instruction-Finetuning
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Project
1. **Finetuning**: Start the training process by running:
   ```bash
   python main.py
   ```
   This will download the instruction dataset, load the pretrained GPT-2 weights, and perform fine-tuning. The results and the fine-tuned model weights will be saved locally.

2. **Evaluation**: Ensure Ollama is running and has the `llama3` model pulled (`ollama pull llama3`), then run:
   ```bash
   python evaluate.py
   ```
   This script will use Llama 3 as a judge to score the responses generated by your fine-tuned model on the test set.

---

## Evaluation
The project uses "LLM-as-a-Judge" methodology. We use a larger, more capable model (Llama 3) to evaluate the quality of the fine-tuned GPT-2's responses on a scale of 0 to 100, comparing them against the ground-truth outputs in the test dataset.

![Evaluation Results](IFT2.png)

