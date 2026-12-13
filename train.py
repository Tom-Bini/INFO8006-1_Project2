import pickle
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt

from architecture import PacmanNetwork
from data import PacmanDataset

FULL_TRAIN = True


# GRAPH
def plot_history(history, path="training_curves.png"):
    epochs = range(1, len(history["val_acc"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))

    ax_loss.plot(epochs, history["train_loss"], label="train")
    ax_loss.plot(epochs, history["val_loss"], label="validation")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Loss")
    ax_loss.legend()
    ax_loss.grid()

    ax_acc.plot(epochs, history["val_acc"], color="green")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_title("Accuracy de validation")
    ax_acc.grid()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Courbes enregistrées dans {path}")


class Pipeline(nn.Module):
    def __init__(self, path):
        """
        Initialize your training pipeline.

        Arguments:
            path: The file path to the pickled dataset.
        """
        super().__init__()

        self.path = path
        self.dataset = PacmanDataset(self.path)
        self.model = PacmanNetwork()

        self.criterion = self.model.criterion
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    def train(self):
        print("Beginning of the training of your network...")

        batch_size = 256
        epochs = 64

        train_set, val_set = self.split_by_layout()
        if FULL_TRAIN:
            train_set = self.dataset

        loader_train = DataLoader(
            train_set, batch_size=batch_size, shuffle=True)
        # The shuffle argument allow to have varying batch
        # at every cycling on the dataloader.
        # The network will not receive the same sequence of batches from one
        # epoch to the other
        loader_eval = DataLoader(val_set, batch_size=batch_size)

        # Keep track of the loss at every steps to display it
        losses = []
        history = {"train_loss": [], "val_loss": [], "val_acc": []}

        for epoch in range(epochs):
            # set in train mode. Useful for training specific behaviors.
            self.model.train()
            epoch_losses = []
            for x, y in loader_train:
                logits = self.model(x)
                loss = self.criterion(logits, y)

                # Empty previous gradient values of tracked parameters by
                # setting them to zero
                self.optimizer.zero_grad()

                # This will update gradient values for every tracked parameters
                loss.backward()

                # Update the parameters values from the computed gradient using
                # the selected optimization algorithm (here, Adam)
                self.optimizer.step()

                losses.append(loss.item())
                epoch_losses.append(loss.item())
            train_loss = sum(epoch_losses) / len(epoch_losses)

            self.model.eval()  # set in eval mode
            correct = 0
            total = 0
            val_loss_sum = 0.0
            with torch.no_grad():
                for x, y in loader_eval:
                    logits = self.model(x)             # (B, 4)
                    # GRAPH
                    val_loss_sum += self.criterion(logits,
                                                   y).item() * y.size(0)
                    correct += (logits.argmax(dim=1) == y).sum().item()
                    total += y.size(0)
            val_loss = val_loss_sum / total
            val_acc = correct / total

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            print(f"Epoch {epoch + 1}/{epochs} - loss: {train_loss:.4f} - "
                  f"val loss: {val_loss:.4f} - val acc: {val_acc:.3f}")
            title = f"training_curves_{epochs}epoch"

        plot_history(history, path=title)
        torch.save(self.model.state_dict(), "pacman_model.pth")
        print("Model saved !")

    def split_by_layout(self, val_ratio=0.2, seed=0):
        layouts = self.dataset.layouts
        ids = sorted(set(layouts))
        random.Random(seed).shuffle(ids)
        n_val = max(1, int(val_ratio * len(ids)))
        val_ids = set(ids[:n_val])

        train_idx = [i for i, l in enumerate(layouts) if l not in val_ids]
        val_idx = [i for i, l in enumerate(layouts) if l in val_ids]
        return Subset(self.dataset, train_idx), Subset(self.dataset, val_idx)


if __name__ == "__main__":
    pipeline = Pipeline(path="datasets/pacman_dataset.pkl")
    pipeline.train()
