import os
import numpy as np
import matplotlib.pyplot as plt

LOG_DIR = "logs" if os.path.isfile("logs/run4_loss.npy") else "recorded"
PLOT_DIR = "plots"

os.makedirs(PLOT_DIR, exist_ok=True)


# Load all runs

losses = []
accs = []

for i in range(5):
    loss = np.load(os.path.join(LOG_DIR, f"run{i}_loss.npy"))
    acc = np.load(os.path.join(LOG_DIR, f"run{i}_acc.npy"))

    losses.append(loss)
    accs.append(acc)

losses = np.array(losses)
accs = np.array(accs)
steps = np.arange(losses.shape[1])


mean_loss = losses.mean(axis=0)
std_loss = losses.std(axis=0)
se_loss = std_loss / np.sqrt(losses.shape[0])
mean_acc = accs.mean(axis=0)
std_acc = accs.std(axis=0)
se_acc = std_acc / np.sqrt(accs.shape[0])

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(steps, mean_loss)
plt.fill_between(steps, mean_loss - std_loss, mean_loss + std_loss, alpha=0.3)
plt.title("Training Loss (Mean ± SD)")
plt.xlabel("Iteration")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)
plt.plot(steps, mean_acc)
plt.fill_between(steps, mean_acc - std_acc, mean_acc + std_acc, alpha=0.3)
plt.title("Training Accuracy (Mean ± SD)")
plt.xlabel("Iteration")
plt.ylabel("Accuracy")

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "mean_std.png"))
plt.close()


# mean ± SE
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(steps, mean_loss)
plt.fill_between(steps, mean_loss - se_loss, mean_loss + se_loss, alpha=0.3)
plt.title("Training Loss (Mean ± SE)")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.subplot(1, 2, 2)
plt.plot(steps, mean_acc)
plt.fill_between(steps, mean_acc - se_acc, mean_acc + se_acc, alpha=0.3)
plt.title("Training Accuracy (Mean ± SE)")
plt.xlabel("Iteration")
plt.ylabel("Accuracy")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "mean_se.png"))
plt.close()


# all runs
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
for i in range(5):
    plt.plot(steps, losses[i], label=f"run{i}")
plt.title("Training Loss (All Runs)")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.legend()
plt.subplot(1, 2, 2)
for i in range(5):
    plt.plot(steps, accs[i], label=f"run{i}")
plt.title("Training Accuracy (All Runs)")
plt.xlabel("Iteration")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "all_runs.png"))
plt.close()

print("Plots saved to plots/")
