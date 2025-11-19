import torch
from src.models.fusion_model import FusionGATVAE
from src.utils.sharded_checkpoint import load_sharded_checkpoint
from src.datasets.sharded_dataset import ShardedHighDDataset
from torch.utils.data import DataLoader
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -----------------------------------------
# LOAD THE SAME CONFIG USED DURING TRAINING
# -----------------------------------------
cfg = {
    't_future': 12,
    'model': {
        'temp_hid': 64,
        'gat_hid': 64,
        'node_feat_dim': 4,
        'latent': 32,
        'out_dim': 24,   # 12 future frames * 2
    }
}

# -----------------------------------------
# LOAD THE TRAINED MODEL
# -----------------------------------------
model = FusionGATVAE(cfg['model']).to(device)

index_path = 'checkpoints/ckpt_epoch003_index.json'  # <- change to your latest index file
epoch, step = load_sharded_checkpoint(model, None, index_path, map_location=device)

print(f"Loaded model epoch={epoch}, step={step}")
model.eval()

# -----------------------------------------
# LOAD SHARDED DATASET
# -----------------------------------------
ds = ShardedHighDDataset('data/highd/shards', shuffle_shards=False)
dl = DataLoader(ds, batch_size=64, num_workers=4)

# -----------------------------------------
# INFERENCE
# -----------------------------------------
all_preds = []

with torch.no_grad():
    for sample in dl:
        past = sample['past'].to(device)

        # placeholder fallback if your data has no neighbors/adj yet
        B = past.size(0)
        neighbors = sample.get('neighbors',
             torch.zeros(B, 6, cfg['t_future'], 2)).to(device)

        adj = sample.get('adj',
             torch.zeros(B, neighbors.size(1)+1, neighbors.size(1)+1)).to(device)

        out, mu, logvar = model(past, neighbors, adj)

        preds = out.view(out.size(0), cfg['t_future'], 2).cpu()
        all_preds.append(preds)

all_preds = torch.cat(all_preds, dim=0)

# -----------------------------------------
# SAVE OUTPUT
# -----------------------------------------
os.makedirs("predictions", exist_ok=True)
torch.save(all_preds, "predictions/preds_inference.pt")

print("Saved predictions to predictions/preds_inference.pt")
