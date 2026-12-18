import os
import yaml
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Load config

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    return config


# Set random seed

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Simple MLP model

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

# Train one run

def train_one_run(seed, config, run_id):
    print(f"\n===== Run {run_id} | seed={seed} =====")

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and config["device"] != "cpu" else "cpu"
    )

    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True
    )

    model = SimpleMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    criterion = nn.CrossEntropyLoss()

    total_steps = len(train_loader) * config["epochs"]
    half_step = total_steps // 2
    global_step = 0

    losses = []
    accuracies = []

    for epoch in range(config["epochs"]):
        model.train()

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            acc = (preds == y).float().mean().item()

            losses.append(loss.item())
            accuracies.append(acc)

            global_step += 1

            if config["save_halfway"] and global_step == half_step:
                os.makedirs("checkpoints", exist_ok=True)
                torch.save(
                    model.state_dict(),
                    f"checkpoints/run{run_id}_half.pt"
                )

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(
        model.state_dict(),
        f"checkpoints/run{run_id}_final.pt"
    )

    # save logs
    os.makedirs("logs", exist_ok=True)
    np.save(f"logs/run{run_id}_loss.npy", np.array(losses))
    np.save(f"logs/run{run_id}_acc.npy", np.array(accuracies))


# Main

def main():
    config = load_config()

    seeds = config["seeds"]

    for i, seed in enumerate(seeds):
        train_one_run(seed, config, i)


if __name__ == "__main__":
    main()
