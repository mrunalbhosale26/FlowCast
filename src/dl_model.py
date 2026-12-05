
import copy
import torch
import torch.nn as nn
import numpy as np


class TrafficLSTM(nn.Module):

    def __init__(self, input_size=96, hidden_size=64, dropout=0.2):
        super(TrafficLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_output, _ = self.lstm(x)

        last_output = lstm_output[:, -1, :]
        last_output = self.dropout(last_output)

        prediction = self.output_layer(last_output)

        return prediction.squeeze(1)


def train_model(
    model,
    train_loader,
    validation_loader,
    epochs=80,
    learning_rate=0.001,
    patience=7,
    device="cpu"
):

    model.to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=0.00001
    )

    history = {
        "training_loss": [],
        "validation_loss": []
    }

    best_validation_loss = float("inf")
    best_model_weights = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(epochs):

        model.train()
        total_training_loss = 0.0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

            loss.backward()
            optimizer.step()

            total_training_loss += loss.item() * X_batch.size(0)

        training_loss = total_training_loss / len(train_loader.dataset)

        model.eval()
        total_validation_loss = 0.0

        with torch.no_grad():
            for X_batch, y_batch in validation_loader:

                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)

                total_validation_loss += loss.item() * X_batch.size(0)

        validation_loss = (
            total_validation_loss / len(validation_loader.dataset)
        )

        scheduler.step(validation_loss)

        history["training_loss"].append(training_loss)
        history["validation_loss"].append(validation_loss)

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Training Loss: {training_loss:.4f} "
            f"Validation Loss: {validation_loss:.4f}"
        )

        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break

    model.load_state_dict(best_model_weights)

    print("\nTraining completed.")
    print("Best validation loss:", round(best_validation_loss, 4))

    return model, history


def predict(model, X, device="cpu"):

    model.to(device)
    model.eval()

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        predictions = model(X_tensor).cpu().numpy()

    return predictions


def load_model(model_path, device="cpu"):

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model = TrafficLSTM(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        dropout=checkpoint["dropout"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint
