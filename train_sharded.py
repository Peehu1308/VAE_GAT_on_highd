import os
import torch
from torch.utils.data import DataLoader
from src.datasets.sharded_dataset import ShardedHighDDataset
from src.models.fusion_model import FusionGATVAE
from src.utils.sharded_checkpoint import save_sharded_checkpoint

def elbo_loss(recon, target, mu, logvar, kl_weight: float = 1.0):
    # Reconstruction MSE
    mse = torch.nn.functional.mse_loss(recon, target, reduction='mean')
    # KL divergence (per batch)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / target.size(0)
    # Weighted ELBO
    return mse + kl_weight * kl, mse, kl

def train(cfg):
    # -----------------------------
    # Load dataset
    # -----------------------------
    dataset = ShardedHighDDataset(
        cfg['data']['path'],
        coord_scale=cfg['data'].get('coord_scale', 1.0)
    )
    dataloader = DataLoader(
        dataset,
        batch_size=cfg['training']['batch_size'],
        num_workers=cfg['training'].get('num_workers', 0)
    )

    # -----------------------------
    # Model initialization
    # -----------------------------
    model_cfg = cfg['model']
    model = FusionGATVAE(
        traj_past_steps=int(model_cfg['traj_past_steps']),
        traj_future_steps=int(model_cfg['traj_future_steps']),
        coord_dim=int(model_cfg['coord_dim']),
        fusion_dim=int(model_cfg['fusion_dim']),
        gat_hidden_dim=int(model_cfg['gat_hidden_dim']),
        latent_dim=int(model_cfg['latent_dim'])
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['training']['lr'])

    num_epochs = cfg['training']['epochs']
    checkpoint_dir = cfg['training']['checkpoint_dir']
    os.makedirs(checkpoint_dir, exist_ok=True)

    print("Model configuration:")
    print(f"traj_past_steps: {model_cfg['traj_past_steps']}")
    print(f"traj_future_steps: {model_cfg['traj_future_steps']}")
    print(f"coord_dim: {model_cfg['coord_dim']}")
    print(f"fusion_dim: {model_cfg['fusion_dim']}")
    print(f"gat_hidden_dim: {model_cfg['gat_hidden_dim']}")
    print(f"latent_dim: {model_cfg['latent_dim']}")
    print(f"coord_scale: {cfg['data'].get('coord_scale', 1.0)}")

    global_step = 0

    for epoch in range(num_epochs):
        # KL warmup: ramp from small to 1.0 over first few epochs
        kl_weight = min(1.0, (epoch + 1) / float(cfg['training'].get('kl_warmup_epochs', 5)))

        model.train()
        running_loss, running_mse, running_kl = 0.0, 0.0, 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(dataloader):
            past = batch['past'].to(device)
            future = batch['future'].to(device)
            neighbors = batch['neighbors'].to(device)
            adj = batch['adj'].to(device)

            optimizer.zero_grad()
            recon, mu, logvar = model(past, neighbors, adj)
            loss, mse, kl = elbo_loss(recon, future, mu, logvar, kl_weight=kl_weight)
            loss.backward()

            # ✅ Gradient clipping to prevent explosions
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()

            # NaN detection and debug
            if torch.isnan(loss) or torch.isnan(mse) or torch.isnan(kl):
                print(f"NaN detected at Epoch {epoch+1}, Step {global_step}: "
                      f"loss={loss.item() if not torch.isnan(loss) else 'NaN'}, "
                      f"mse={mse.item() if not torch.isnan(mse) else 'NaN'}, "
                      f"kl={kl.item() if not torch.isnan(kl) else 'NaN'}")
                print("Debug stats:",
                      f"mu_mean={mu.mean().item():.4f}, mu_std={mu.std().item():.4f}, "
                      f"logvar_mean={logvar.mean().item():.4f}, logvar_std={logvar.std().item():.4f}")
                # Optionally break or continue with reduced lr
                break

            running_loss += loss.item()
            running_mse += mse.item()
            running_kl += kl.item()
            num_batches += 1
            global_step += 1


            if global_step % cfg['training'].get('log_every', 100) == 0:
                print(f"[Epoch {epoch+1}/{num_epochs}, Step {global_step}] "
                      f"Loss: {loss.item():.4f}, Recon: {mse.item():.4f}, KL({kl_weight:.2f}): {kl.item():.4f}")

        avg_loss = running_loss / max(1, num_batches)
        avg_mse = running_mse / max(1, num_batches)
        avg_kl = running_kl / max(1, num_batches)
        print(f"Epoch [{epoch+1}/{num_epochs}] Summary -> "
              f"Loss: {avg_loss:.4f}, Recon: {avg_mse:.4f}, KL({kl_weight:.2f}): {avg_kl:.4f}")

        save_sharded_checkpoint(
            model=model,
            optimizer=optimizer,
            step=global_step,
            epoch=epoch,
            out_dir=checkpoint_dir
        )
  
    print("Training finished.")

if __name__ == "__main__":
    cfg = {
        "data": {
            "path": "./data/shards",
            # Scale coordinates to stabilize MSE (e.g., meters -> smaller range)
            "coord_scale": 0.01
        },
        "training": {
            "batch_size": 32,
            # Lower LR to avoid blowing up with KL
            "lr": 1e-4,
            "epochs": 10,
            "checkpoint_dir": "./checkpoints",
            "num_workers": 0,
            "log_every": 100,
            # KL warmup over first N epochs
            "kl_warmup_epochs": 5
        },
        "model": {
            "traj_past_steps": 8,     # past length
            "traj_future_steps": 12,  # future length
            "coord_dim": 2,           # x,y
            "fusion_dim": 128,
            "gat_hidden_dim": 64,
            "latent_dim": 32
        }
    }

    os.makedirs(cfg['training']['checkpoint_dir'], exist_ok=True)
    train(cfg)
