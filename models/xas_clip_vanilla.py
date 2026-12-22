import torch
import torch.nn.functional as F

from models.xas_siglip import XASSigLIPOfficial


class XASCLIP(XASSigLIPOfficial):
    """
    CLIP-style symmetric InfoNCE loss.
    Keep the same encoder/projection/logit pipeline as official SigLIP,
    and only replace the objective for fair ablation.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # CLIP loss is shift-invariant; disable bias learning to reduce drift.
        self.logit_bias.requires_grad = False

    def get_loss(
        self,
        struct_embed,
        spec_embed,
        use_learnable_temp_bias: bool = True,
    ):
        # Use temperature-scaled cosine logits without additive bias for CLIP InfoNCE.
        struct_embed = torch.nan_to_num(struct_embed.float(), nan=0.0, posinf=0.0, neginf=0.0)
        spec_embed = torch.nan_to_num(spec_embed.float(), nan=0.0, posinf=0.0, neginf=0.0)
        scale = self.logit_scale.exp().float().clamp(min=self.logit_scale_min, max=self.logit_scale_max)
        logits = torch.matmul(struct_embed, spec_embed.t()) * scale
        batch_size = logits.shape[0]
        labels = torch.arange(batch_size, device=logits.device)
        loss_s2p = F.cross_entropy(logits, labels)
        loss_p2s = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_s2p + loss_p2s)

