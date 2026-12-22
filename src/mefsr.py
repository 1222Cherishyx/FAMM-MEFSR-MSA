import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticReconstructionDecoder(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.W1 = nn.Linear(input_dim, hidden_dim)
        self.W2 = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, z):
        return self.W2(self.dropout(self.activation(self.W1(z))))


class MEFSR(nn.Module):
    
    def __init__(self, fused_dim=256, rec_hidden_dim=512,
                 clip_dim=512, proj_dim=256,
                 lambda_align=0.5, lambda_detail=0.5, dropout=0.1):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, fused_dim)
        )

        self.decoder_align = SemanticReconstructionDecoder(
            input_dim=fused_dim,
            hidden_dim=rec_hidden_dim,
            output_dim=clip_dim * 4,
            dropout=dropout
        )

        self.decoder_detail = SemanticReconstructionDecoder(
            input_dim=fused_dim,
            hidden_dim=rec_hidden_dim,
            output_dim=proj_dim * 3,
            dropout=dropout
        )

        self.f_rec_proj = nn.Linear(proj_dim * 3, proj_dim)

        self.lambda_align = lambda_align
        self.lambda_detail = lambda_detail

    def forward(self, fused_feature):

        z = self.mlp(fused_feature) 

        rec_align = self.decoder_align(z)   
        rec_detail = self.decoder_detail(z) 

        F_rec = self.f_rec_proj(rec_detail) 

        return z, rec_align, rec_detail, F_rec

    def compute_reconstruction_loss(self, rec_align, rec_detail,
                                    clip_concat_features, original_concat_features):
        
        loss_align = F.mse_loss(rec_align, clip_concat_features)

        loss_detail = F.mse_loss(rec_detail, original_concat_features)

        loss_ssl = self.lambda_align * loss_align + self.lambda_detail * loss_detail

        return loss_align, loss_detail, loss_ssl
