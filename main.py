import os
import argparse
import copy
import sys
import json
from datetime import datetime
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import joblib

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
np.random.seed(42)

class WineDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]

class TabularTransformer(nn.Module):
    def __init__(
        self,
        num_features: int,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout_rate: float = 0.2
    ) -> None:
        super().__init__()
        self.value_embedding = nn.Linear(1, embed_dim)
        self.feature_embedding = nn.Embedding(num_features, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dropout=dropout_rate,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout_rate)
        self.output_layer = nn.Linear(embed_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        num_features = x.size(1)

        value_embeddings = self.value_embedding(x.unsqueeze(-1))
        feature_ids = torch.arange(num_features, device=x.device).unsqueeze(0).expand(batch_size, -1)
        feature_embeddings = self.feature_embedding(feature_ids)

        x = value_embeddings + feature_embeddings
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.dropout(x)
        return self.output_layer(x)

def train_model(
    data_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    embed_dim: int,
    num_heads: int,
    num_layers: int,
    dropout: float,
    model_name: Optional[str],
    patience: int,
    val_size: float = 0.2
) -> None:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Directory not found: {data_dir}")

    run_dir = os.path.join("runs", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(run_dir, exist_ok=True)

    # Load data
    X_train = pd.read_csv(os.path.join(data_dir, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(data_dir, "y_train.csv")).values.ravel()

    # Scale features and target
    x_scaler = StandardScaler()
    X_train_scaled = x_scaler.fit_transform(X_train)

    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    # Split into train and validation
    X_train, X_val, y_train_scaled, y_val_scaled = train_test_split(
        X_train_scaled, y_train_scaled, test_size=val_size, random_state=42
    )

    train_dataset = WineDataset(X_train, y_train_scaled)
    val_dataset = WineDataset(X_val, y_val_scaled)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        num_workers=4
    )

    # Initialize model
    model = TabularTransformer(
        num_features=X_train.shape[1],
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout_rate=dropout
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_losses = []
    val_losses = []
    best_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    try:
        for epoch in range(epochs):
            # Training
            model.train()
            total_train_loss = 0.0
            for x_batch, y_batch in train_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                predictions = model(x_batch).squeeze()
                loss = criterion(predictions, y_batch)
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item()

            # Validation
            model.eval()
            total_val_loss = 0.0
            with torch.no_grad():
                for x_batch, y_batch in val_loader:
                    x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                    predictions = model(x_batch).squeeze()
                    loss = criterion(predictions, y_batch)
                    total_val_loss += loss.item()

            train_loss = total_train_loss / len(train_loader)
            val_loss = total_val_loss / len(val_loader)
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(f"Epoch {epoch+1}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

            # Early stopping
            if val_loss < best_loss:
                best_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"Early stopping after {patience} epochs without improvement.")
                break

        # Restore best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        # Save model
        if model_name:
            os.makedirs("models", exist_ok=True)
            model_state_to_save = best_model_state if best_model_state is not None else model.state_dict()
            torch.save({
                "model_state_dict": model_state_to_save,
                "x_scaler_path": f"models/{model_name}_x_scaler.pkl",
                "y_scaler_path": f"models/{model_name}_y_scaler.pkl",
                "num_features": X_train.shape[1],
                "embed_dim": embed_dim,
                "num_heads": num_heads,
                "num_layers": num_layers,
                "dropout": dropout
            }, f"models/{model_name}.pth")

            joblib.dump(x_scaler, f"models/{model_name}_x_scaler.pkl")
            joblib.dump(y_scaler, f"models/{model_name}_y_scaler.pkl")
            print(f"Model saved to models/{model_name}.pth")

        # Save logs
        with open(os.path.join(run_dir, "training.log"), "w") as f:
            for i, (train_loss, val_loss) in enumerate(zip(train_losses, val_losses)):
                f.write(f"{i+1};{train_loss};{val_loss}\n")

        results: Dict[str, Any] = {
            "epochs": len(train_losses),
            "batch_size": batch_size,
            "learning_rate": lr,
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "dropout": dropout,
            "final_train_loss": train_losses[-1],
            "final_val_loss": val_losses[-1],
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "model_name": model_name,
            "device": str(device)
        }

        with open(os.path.join(run_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=4)

        # Plot
        plt.figure(figsize=(10, 5))
        plt.plot(train_losses, label="train")
        plt.plot(val_losses, label="val")
        plt.xlabel("Epoch")
        plt.ylabel("MSE")
        plt.title("Training and Validation Loss")
        plt.grid(True)
        plt.legend()
        plt.savefig(os.path.join(run_dir, "plotError.png"))
        plt.close()

        print(f"Run saved in: {run_dir}")

    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def evaluate_model(data_dir: str, model_name: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_path = os.path.join("models", f"{model_name}.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)

    x_scaler = joblib.load(checkpoint["x_scaler_path"])
    y_scaler = joblib.load(checkpoint["y_scaler_path"])

    model = TabularTransformer(
        num_features=checkpoint["num_features"],
        embed_dim=checkpoint["embed_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"],
        dropout_rate=checkpoint["dropout"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    X_test = pd.read_csv(os.path.join(data_dir, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(data_dir, "y_test.csv")).values.ravel()

    X_test_scaled = x_scaler.transform(X_test)
    y_test_scaled = y_scaler.transform(y_test.reshape(-1, 1)).ravel()

    test_dataset = WineDataset(X_test_scaled, y_test_scaled)
    test_loader = DataLoader(test_dataset, batch_size=256, num_workers=4)

    criterion = nn.MSELoss()
    total_loss = 0.0

    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            preds = model(x_batch).squeeze()
            loss = criterion(preds, y_batch)
            total_loss += loss.item()

    mse = total_loss / len(test_loader)
    print(f"Model: {model_name}")
    print(f"Test MSE: {mse:.4f}")

    os.makedirs("results", exist_ok=True)
    result = {
        "model_name": model_name,
        "test_mse": float(mse),
        "data_dir": data_dir,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device)
    }

    with open(f"results/{model_name}_eval.json", "w") as f:
        json.dump(result, f, indent=4)
    print(f"Saved to results/{model_name}_eval.json")

def split_dataset(input_file: str, output_dir: str, test_size: float) -> None:

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"File not found: {input_file}")

    os.makedirs(output_dir, exist_ok=True)
    print(f"Loading: {input_file}")

    try:
        df = pd.read_csv(input_file, sep=";")
    except:
        try:
            df = pd.read_csv(input_file, sep=",")
        except Exception as e:
            raise ValueError(f"Failed to read CSV: {e}")

    if "quality" not in df.columns:
        raise ValueError("No column 'quality' found. Check your CSV file.")

    X = df.drop("quality", axis=1)
    y = df["quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    X_train.to_csv(os.path.join(output_dir, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(output_dir, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(output_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(output_dir, "y_test.csv"), index=False)

    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"Saved in: {output_dir}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Wine Quality Transformer")
    parser.add_argument(
        "command",
        choices=["split", "train", "evaluate"],
        help="Operation: split, train, or evaluate."
    )
    parser.add_argument("data_dir", help="Directory containing input/output files.")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Size of test group (for split). Default: 0.2."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs. Default: 10."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size. Default: 32."
    )
    parser.add_argument(
        "--model-load",
        type=str,
        help="Model name to load (for evaluate)."
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate. Default: 0.001."
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=2,
        help="Early stopping patience. Default: 2."
    )
    parser.add_argument(
        "--input",
        type=str,
        help="CSV path (for split)."
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=64,
        help="Embedding dimension. Default: 64."
    )
    parser.add_argument(
        "--num-heads",
        type=int,
        default=4,
        help="Number of attention heads. Default: 4."
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=3,
        help="Number of transformer layers. Default: 3."
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout rate. Default: 0.2."
    )
    parser.add_argument(
        "--model-save",
        type=str,
        default=None,
        help="Name of model to save (for train)."
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.2,
        help="Fraction of training data to use for validation. Default: 0.2."
    )

    try:
        args = parser.parse_args()
        if args.command == "split":
            if args.input is None:
                parser.error("For split, --input is required.")
            split_dataset(args.input, args.data_dir, args.test_size)
        elif args.command == "train":
            train_model(
                data_dir=args.data_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                patience=args.patience,
                embed_dim=args.embed_dim,
                num_heads=args.num_heads,
                num_layers=args.num_layers,
                dropout=args.dropout,
                model_name=args.model_save,
                val_size=args.val_size
            )
        elif args.command == "evaluate":
            if args.model_load is None:
                parser.error("For evaluate, --model-load is required.")
            evaluate_model(args.data_dir, args.model_load)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()