import torch
import torch.nn as nn

class FusionGATVAE(nn.Module):
    """
    Fusion GAT + VAE skeleton:
    - Encodes past trajectory [B, T_past, C]
    - Reparameterizes latent space
    - Decodes to future trajectory [B, T_future, C]
    """

    def __init__(self, traj_past_steps, traj_future_steps, coord_dim,
                 fusion_dim, gat_hidden_dim, latent_dim):
        super().__init__()
        input_dim = traj_past_steps * coord_dim   # encode past
        output_dim = traj_future_steps * coord_dim  # decode future

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, latent_dim * 2)  # outputs [mu | logvar]
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, output_dim)
        )

        self.traj_future_steps = traj_future_steps
        self.coord_dim = coord_dim

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, past, neighbors, adj):
        B, T, C = past.shape
        x = past.view(B, T * C)  # flatten past
        enc_out = self.encoder(x)
        mu, logvar = torch.chunk(enc_out, 2, dim=-1)

        z = self.reparameterize(mu, logvar)
        recon_flat = self.decoder(z)
        recon = recon_flat.view(B, self.traj_future_steps, self.coord_dim)

        return recon, mu, logvar
