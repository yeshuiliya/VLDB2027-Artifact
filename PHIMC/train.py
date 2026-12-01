"""Train per-view autoencoders and cluster their concatenated embeddings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from tqdm import tqdm

from common import DEVICE, normalize, set_seed
from data import DATA_ROOT, list_datasets, load_generic_mat
from net import Autoencoder
from scores import evaluate


METRICS = ("ACC", "NMI", "PUR", "Fscore", "Precision", "Recall", "ARI")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Out-Scene")
    parser.add_argument("--seeds", type=int, nargs="+", default=[4])
    parser.add_argument("--epochs", type=positive_int, default=100)
    parser.add_argument("--batch_size", type=positive_int, default=512)
    parser.add_argument("--feature_dim", type=positive_int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--data_root", default=DATA_ROOT)
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    parser.add_argument("--list", action="store_true")
    return parser.parse_args()


def train_view(features, view, args):
    x = torch.as_tensor(features, dtype=torch.float32, device=DEVICE)
    model = Autoencoder(x.shape[1], args.feature_dim).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    progress = tqdm(range(args.epochs), desc=f"View {view}")
    for _ in progress:
        for indices in torch.randperm(len(x), device=DEVICE).split(args.batch_size):
            batch = x[indices]
            optimizer.zero_grad()
            loss = F.mse_loss(model(batch), batch)
            loss.backward()
            optimizer.step()
        progress.set_postfix(recon=f"{loss.item():.5f}")

    model.eval()
    with torch.no_grad():
        return model.encoder(x).cpu().numpy()


def main():
    args = parse_args()
    if args.list:
        for name in list_datasets(args.data_root):
            print(name)
        return

    views, labels = load_generic_mat(args.dataset, args.data_root)
    if any(len(features) != len(labels) for features in views):
        raise ValueError("Each view must have one row per label.")
    dataset = Path(args.dataset).stem
    n_clusters = np.unique(labels).size
    output = args.output_dir / dataset
    output.mkdir(parents=True, exist_ok=True)
    print(f"{dataset}: {len(labels)} samples, {len(views)} views, {n_clusters} clusters, device={DEVICE}")

    detail = []
    final = []
    for seed in args.seeds:
        set_seed(seed)
        embeddings, normalized = [], []
        for view, features in enumerate(views, 1):
            embedding = train_view(features, view, args)
            embeddings.append(embedding)
            normalized.append(normalize(embedding))
            fused = np.concatenate(normalized, axis=1)
            kmeans = KMeans(n_clusters=n_clusters, n_init=30, max_iter=500, random_state=42)
            predictions = kmeans.fit_predict(normalize(fused))
            metrics = dict(zip(METRICS, evaluate(labels, predictions)))
            detail.append({"seed": seed, "view": view, **metrics})
            print(f"seed={seed} view={view} ACC={metrics['ACC']:.2%} ARI={metrics['ARI']:.2%}")

        final.append(metrics)
        np.savez(output / f"{seed}.npz", labels=labels, fused=fused,
                 **{f"z_{index}": z for index, z in enumerate(embeddings)})

    pd.DataFrame(detail).to_csv(output / "detail.csv", index=False)
    scores = pd.DataFrame(final)
    summary = pd.DataFrame({"Mean": scores.mean(), "Std": scores.std(ddof=0)})
    summary.rename_axis("Metric").to_csv(output / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
