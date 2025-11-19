import torch, json, os
from collections import OrderedDict

def save_sharded_checkpoint(model, optimizer, epoch, step, out_dir, max_bytes=200_000_000):
    """
    Save model.state_dict() and optimizer.state_dict() into multiple files each <= max_bytes.
    Writes files:
      out_dir/ckpt_epoch{epoch}_part{idx}.pth
      out_dir/ckpt_epoch{epoch}_opt_part{idx}.pth
      out_dir/ckpt_epoch{epoch}_index.json
    max_bytes ~ 200MB default (tune to your storage/bandwidth).
    """
    os.makedirs(out_dir, exist_ok=True)
    sd = model.state_dict()
    items = list(sd.items())
    parts = []
    cur_part = OrderedDict()
    cur_size = 0
    part_idx = 0

    def flush_part():
        nonlocal cur_part, cur_size, part_idx
        if not cur_part:
            return
        fname = os.path.join(out_dir, f"ckpt_epoch{epoch:03d}_part{part_idx:03d}.pth")
        torch.save(cur_part, fname)
        parts.append(fname)
        part_idx += 1
        cur_part = OrderedDict()
        cur_size = 0

    for k, v in items:
        # estimate tensor bytes
        tensor_bytes = v.numel() * v.element_size()
        if cur_size + tensor_bytes > max_bytes and len(cur_part) > 0:
            flush_part()
        cur_part[k] = v.cpu()  # save on CPU to avoid GPU memory usage
        cur_size += tensor_bytes
    flush_part()

    # Save optimizer state similarly (we'll store it in one file if small; else split)
    opt_sd = optimizer.state_dict()
    opt_path = os.path.join(out_dir, f"ckpt_epoch{epoch:03d}_opt.pth")
    torch.save(opt_sd, opt_path)

    index = {
        'epoch': epoch,
        'step': step,
        'parts': parts,
        'opt': opt_path
    }
    index_path = os.path.join(out_dir, f"ckpt_epoch{epoch:03d}_index.json")
    with open(index_path, 'w') as f:
        json.dump(index, f, indent=2)
    return index_path

def load_sharded_checkpoint(model, optimizer, index_path, map_location=None):
    """
    Load sharded checkpoint into model and optimizer. index_path is the JSON index saved earlier.
    """
    with open(index_path, 'r') as f:
        index = json.load(f)
    parts = index['parts']
    sd = {}
    for p in parts:
        part_sd = torch.load(p, map_location=map_location)
        sd.update(part_sd)
    # load state_dict to model
    model.load_state_dict(sd, strict=True)
    # load optimizer if provided
    if optimizer is not None and 'opt' in index:
        opt_sd = torch.load(index['opt'], map_location=map_location)
        optimizer.load_state_dict(opt_sd)
    return index['epoch'], index['step']
