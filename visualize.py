import sys
import os

# Add ../ to Python path so models/, datasets/, utils/ can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns

from models.fusion_model import FusionGATVAE
from datasets.sharded_dataset import ShardedHighDDataset
from utils.sharded_checkpoint import load_sharded_checkpoint


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ===================== PLOTS ===================== #
def plot_trajectory(original, reconstructed, fname="trajectory.png"):
    plt.figure(figsize=(6, 6))
    plt.plot(original[:, 0], original[:, 1], label="Original")
    plt.plot(reconstructed[:, 0], reconstructed[:, 1], label="Reconstructed")
    plt.legend()
    plt.title("Trajectory vs Reconstruction")
    plt.savefig(fname)
    plt.close()


def plot_latent(latents, fname="latent_space.png"):
    pca = PCA(n_components=2)
    z2d = pca.fit_transform(latents)

    plt.figure(figsize=(6, 6))
    plt.scatter(z2d[:, 0], z2d[:, 1], s=5, alpha=0.6)
    plt.title("Latent Space PCA")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.savefig(fname)
    plt.close()


def plot_attention(att, fname="attention.png"):
    sns.heatmap(att, cmap="viridis")
    plt.title("GAT Attention Map")
    plt.savefig(fname)
    plt.close()


# ===================== MAIN SCRIPT ===================== #
def main():

    print("📂 Loading sample dataset...")
    dataset = ShardedHighDDataset("../data/shards")
    sample = dataset[0]
    sample = torch.tensor(sample, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    print("🧠 Loading trained FusionGATVAE model...")
    model = FusionGATVAE(
        input_dim=64,
        fusion_dim=128,
        gat_hidden_dim=64,
        latent_dim=32
    ).to(DEVICE)

    model, _, _ = load_sharded_checkpoint("../checkpoints/epoch_10.pt", model, None)
    model.eval()

    print("🚀 Running inference...")
    with torch.no_grad():
        recon, mu, logvar, att = model(sample, return_attention=True)

    original_np = sample.squeeze(0).cpu().numpy()
    recon_np = recon.squeeze(0).cpu().numpy()
    latents_np = mu.cpu().numpy()
    att_np = att.squeeze(0).cpu().numpy()

    print("📊 Saving visualizations...")
    plot_trajectory(original_np, recon_np)
    plot_latent(latents_np)
    plot_attention(att_np)

    print("\n🎉 Visualization complete!")
    print("Saved files:")
    print(" - trajectory.png")
    print(" - latent_space.png")
    print(" - attention.png")


if __name__ == "__main__":
    main()
