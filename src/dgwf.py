import torch
import torch.nn as nn
import torch.nn.functional as F

class DGWF(nn.Module):

    def __init__(self, proj_dim=256, clip_dim=512):
        super().__init__()

        self.audio_proj_to_text = nn.Linear(proj_dim, clip_dim)

        self.audio_proj_to_image = nn.Linear(proj_dim, clip_dim)

        self.proj_dim = proj_dim
        self.clip_dim = clip_dim

    def compute_cosine_similarity(self, feat1, feat2):
        feat1_norm = F.normalize(feat1, p=2, dim=-1)
        feat2_norm = F.normalize(feat2, p=2, dim=-1)
        sim = (feat1_norm * feat2_norm).sum(dim=-1) 
        return sim

    def forward(self, t_L, v_L, a_L, clip_txt=None, clip_vis=None):
        
        if t_L.dim() == 3:
            t_global = t_L.mean(dim=1) 
        else:
            t_global = t_L

        if v_L.dim() == 3:
            v_global = v_L.mean(dim=1)
        else:
            v_global = v_L

        if a_L.dim() == 3:
            a_global = a_L.mean(dim=1)
        else:
            a_global = a_L

        a_proj_t = self.audio_proj_to_text(a_global)  
        a_proj_v = self.audio_proj_to_image(a_global) 

        if clip_txt is not None and clip_vis is not None:
          
            s_tv = self.compute_cosine_similarity(clip_txt, clip_vis)

            s_ta = self.compute_cosine_similarity(clip_txt, a_proj_t)

            s_va = self.compute_cosine_similarity(clip_vis, a_proj_v)
        else:

            s_tv = self.compute_cosine_similarity(t_global, v_global)
            s_ta = self.compute_cosine_similarity(t_global, a_global)
            s_va = self.compute_cosine_similarity(v_global, a_global)

        w_t = (s_tv + s_ta) / 2.0  
        w_v = (s_tv + s_va) / 2.0  
        w_a = (s_ta + s_va) / 2.0  

        w_t = w_t.unsqueeze(-1)  
        w_v = w_v.unsqueeze(-1)
        w_a = w_a.unsqueeze(-1)


        weights = torch.cat([w_t, w_v, w_a], dim=-1)  
        weights_norm = F.softmax(weights, dim=-1)  

        w_t_prime = weights_norm[:, 0:1]  
        w_v_prime = weights_norm[:, 1:2] 
        w_a_prime = weights_norm[:, 2:3]  

        fused = w_t_prime * t_global + w_v_prime * v_global + w_a_prime * a_global

        return fused, weights_norm, a_proj_t, a_proj_v
