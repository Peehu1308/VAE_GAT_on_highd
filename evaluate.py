import os
import glob
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import precision_score, recall_score, accuracy_score, confusion_matrix

from src.models.fusion_model import FusionGATVAE
from src.datasets.sharded_dataset import ShardedHighDDataset
from src.utils.sharded_checkpoint import load_sharded_checkpoint

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def compute_ADE_FDE(pred, gt):
    diff = torch.norm(pred - gt, dim=-1)  # [B, T]
    ade = diff.mean().item()
    fde = diff[:, -1].mean().item()
    return ade, fde

# ---- Find latest checkpoint ----
def get_latest_index_file(checkpoint_dir):
    files = glob.glob(os.path.join(checkpoint_dir, "ckpt_epoch*_index.json"))
    files.sort()
    return files[-1] if files else None

def evaluate(cfg, checkpoint_dir):
    print("🔍 Loading test dataset...")
    test_dataset = ShardedHighDDataset(cfg['data']['path'], coord_scale=cfg['data'].get('coord_scale', 1.0))
    test_loader = DataLoader(test_dataset, batch_size=cfg['training']['batch_size'], shuffle=False, drop_last=False)

    print("🔍 Loading model...")
    model_cfg = cfg['model']
    model = FusionGATVAE(
        traj_past_steps=model_cfg['traj_past_steps'],
        traj_future_steps=model_cfg['traj_future_steps'],
        coord_dim=model_cfg['coord_dim'],
        fusion_dim=model_cfg['fusion_dim'],
        gat_hidden_dim=model_cfg['gat_hidden_dim'],
        latent_dim=model_cfg['latent_dim']
    ).to(DEVICE)

    index_path = get_latest_index_file(checkpoint_dir)
    if index_path is None:
        print("❌ No checkpoint index file found in:", checkpoint_dir)
        return

    # Load weights into model in-place
    load_sharded_checkpoint(index_path=index_path, model=model, optimizer=None)

    model.eval()

    all_latents, all_preds, all_targets = [], [], []
    ade_list, fde_list = [], []

    print("🚀 Running inference...")
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            past = batch['past'].to(DEVICE)
            future = batch['future'].to(DEVICE)
            neighbors = batch['neighbors'].to(DEVICE)
            adj = batch['adj'].to(DEVICE)

            recon, mu, logvar = model(past, neighbors, adj)

            ade, fde = compute_ADE_FDE(recon, future)
            ade_list.append(ade)
            fde_list.append(fde)

            all_latents.append(mu.cpu().numpy())
            all_preds.append(recon.cpu().numpy())
            all_targets.append(future.cpu().numpy())

            if (i + 1) % 100 == 0:
                print(f"Processed {i+1} batches (Current ADE: {ade:.4f}, FDE: {fde:.4f})")


    print("\n===== 📊 Evaluation Summary =====")
    print(f"Avg ADE: {np.mean(ade_list):.4f}")
    print(f"Avg FDE: {np.mean(fde_list):.4f}")
    print("=================================\n")

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    plt.figure(figsize=(6, 6))
    for i in range(min(20, len(preds))):
        plt.plot(targets[i, :, 0], targets[i, :, 1], 'g-', label="GT" if i == 0 else "")
        plt.plot(preds[i, :, 0], preds[i, :, 1], 'r--', label="Pred" if i == 0 else "")
    plt.legend()
    plt.title("Predicted vs Actual Trajectories")
    plt.savefig("trajectories.png")
    plt.close()
    print("Trajectory plot saved ➜ trajectories.png")

    all_latents = np.concatenate(all_latents, axis=0)
    pca = PCA(n_components=2)
    z2 = pca.fit_transform(all_latents)

    plt.figure(figsize=(6, 6))
    plt.scatter(z2[:, 0], z2[:, 1], s=3, alpha=0.5)
    plt.title("Latent Space (PCA)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.savefig("latent_space.png")
    plt.close()
    print("Latent space saved ➜ latent_space.png")

    print("🎉 Evaluation completed!")

if __name__ == "__main__":
    cfg = {
        "data": {
            "path": "./data/shards",
            "coord_scale": 0.01
        },
        "training": {
            "batch_size": 32
        },
        "model": {
            "traj_past_steps": 8,
            "traj_future_steps": 12,
            "coord_dim": 2,
            "fusion_dim": 128,
            "gat_hidden_dim": 64,
            "latent_dim": 32
        }
    }
    evaluate(cfg, "./checkpoints")
