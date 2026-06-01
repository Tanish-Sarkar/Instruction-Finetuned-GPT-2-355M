import os
import torch
import tiktoken
from functools import partial
from torch.utils.data import DataLoader

from src.config import BASE_CONFIG, MODEL_CONFIGS
from src.model import GPTModel
from src.data_utils import InstructionDataset, custom_collate_fn, format_input
from src.train_utils import train_model_simple, plot_losses, calc_loss_loader
from src.inference_utils import text_to_token_ids, token_ids_to_text, generate
from src.download_utils import download_and_load_file
from src.gpt_download3 import load_weights_into_gpt2, download_and_load_gpt2

def main():
    # 1. Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    file_path = os.path.join(data_dir, "instruction-data.json")
    url = (
        "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
        "/main/ch07/01_main-chapter-code/instruction-data.json"
    )

    # 2. Download and load data
    data = download_and_load_file(file_path, url)
    print("Number of entries:", len(data))

    # 3. Split data
    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.10)
    val_portion = len(data) - train_portion - test_portion

    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:]

    print("Training set length:", len(train_data))
    print("Validation set length:", len(val_data))
    print("Test set length:", len(test_data))

    # 4. Initialize tokenizer and device
    tokenizer = tiktoken.get_encoding("gpt2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 5. Create DataLoaders
    batch_size = 8
    num_workers = 0
    allowed_max_length = 1024

    customized_collate_fn = partial(
        custom_collate_fn, 
        device=device, 
        allowed_max_length=allowed_max_length
    )

    train_dataset = InstructionDataset(train_data, tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        collate_fn=customized_collate_fn,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers
    )

    val_dataset = InstructionDataset(val_data, tokenizer)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        collate_fn=customized_collate_fn,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers
    )

    # 6. Load Pretrained Model
    CHOOSE_MODEL = "gpt2-medium (355M)"
    BASE_CONFIG.update(MODEL_CONFIGS[CHOOSE_MODEL])

    model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
    settings, params = download_and_load_gpt2(
        model_size=model_size,
        models_dir="gpt2"
    )

    model = GPTModel(BASE_CONFIG)
    load_weights_into_gpt2(model, params)
    model.to(device)
    model.eval()

    # 7. Initial evaluation
    print("Initial losses:")
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=5)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=5)
    print("Training loss:", train_loss)
    print("Validation loss:", val_loss)

    # 8. Finetuning
    print("Starting finetuning...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.1)
    num_epochs = 1

    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=num_epochs, eval_freq=5, eval_iter=5,
        start_context=format_input(val_data[0]), tokenizer=tokenizer
    )

    # 9. Plot losses
    epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses, 
                save_path=os.path.join(base_dir, "instruction-fintuning-loss-plot.png"))

    # 10. Evaluation on test set
    print("Evaluating on test set...")
    for entry in test_data[:3]:
        input_text = format_input(entry)
        token_ids = generate(
            model=model,
            idx=text_to_token_ids(input_text, tokenizer).to(device),
            max_new_tokens=256,
            context_size=BASE_CONFIG["context_length"],
            eos_id=50256
        )

        generated_text = token_ids_to_text(token_ids, tokenizer)
        response_text = (
            generated_text[len(input_text):].replace("### Response:", "").strip()
        )
        print(f"\nInstruction: {entry['instruction']}")
        print(f"Correct response: {entry['output']}")
        print(f"Model response: {response_text}")
        print("-" * 30)

    # 11. Save model
    import re
    file_name = f"{re.sub(r'[ ()]', '', CHOOSE_MODEL)}-sft.pth"
    torch.save(model.state_dict(), os.path.join(base_dir, file_name))
    print(f"Model saved as {file_name}")

if __name__ == "__main__":
    main()
