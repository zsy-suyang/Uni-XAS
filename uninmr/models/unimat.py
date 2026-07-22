# /internfs/zsy/proj/SPT_rc2/uninmr/models/unimat.py

import logging
import torch
import torch.nn as nn
from unicore import utils
from unicore.models import BaseUnicoreModel, register_model, register_model_architecture
from unicore.modules import LayerNorm, init_bert_params
from .transformer_encoder_with_pair import TransformerEncoderWithPair
from .GK import NonLinearHead, GKLayer

logger = logging.getLogger(__name__)

@register_model("unimat")
class UniMatModel(BaseUnicoreModel):
    @staticmethod
    def add_args(parser):
        """保留架构参数，删除 Loss 相关参数"""
        parser.add_argument("--encoder-layers", type=int, metavar="L")
        parser.add_argument("--encoder-embed-dim", type=int, metavar="H")
        parser.add_argument("--encoder-ffn-embed-dim", type=int, metavar="F")
        parser.add_argument("--encoder-attention-heads", type=int, metavar="A")
        parser.add_argument("--activation-fn", choices=utils.get_available_activation_fns())
        parser.add_argument("--pooler-activation-fn", choices=utils.get_available_activation_fns())
        parser.add_argument("--emb-dropout", type=float, metavar="D")
        parser.add_argument("--dropout", type=float, metavar="D")
        parser.add_argument("--attention-dropout", type=float, metavar="D")
        parser.add_argument("--activation-dropout", type=float, metavar="D")
        parser.add_argument("--pooler-dropout", type=float, metavar="D")
        parser.add_argument("--max-seq-len", type=int)
        parser.add_argument("--post-ln", type=bool)
        parser.add_argument("--gaussian-kernel", action="store_true")

    def __init__(self, args, dictionary):
        super().__init__()
        base_architecture(args)
        self.args = args
        self.padding_idx = dictionary.pad()
        
        # 1. Embedding
        self.embed_tokens = nn.Embedding(len(dictionary), args.encoder_embed_dim, self.padding_idx)
        
        # 2. Encoder Backbone
        self.encoder = TransformerEncoderWithPair(
            encoder_layers=args.encoder_layers,
            embed_dim=args.encoder_embed_dim,
            ffn_embed_dim=args.encoder_ffn_embed_dim,
            attention_heads=args.encoder_attention_heads,
            emb_dropout=args.emb_dropout,
            dropout=args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.activation_dropout,
            max_seq_len=args.max_seq_len,
            activation_fn=args.activation_fn,
            no_final_head_layer_norm=False, # 简化: 始终使用 LayerNorm
        )

        # 3. 3D Encoding (Gaussian Kernel)
        K = 128
        n_edge_type = len(dictionary) * len(dictionary)
        self.gbf_proj = NonLinearHead(K, args.encoder_attention_heads, args.activation_fn)
        self.gbf = GKLayer(K, n_edge_type, grid_feat=16, mode="gaussian")

        # --- 删除所有 Heads (LM, Dist, Coord, Classify) ---
        self.apply(init_bert_params)

    @classmethod
    def build_model(cls, args, task):
        return cls(args, task.dictionary)

    def forward(
        self,
        src_tokens,
        src_distance,
        src_edge_type,
        **kwargs
    ):
        """
        纯净版 Forward：只提取特征
        """
        padding_mask = src_tokens.eq(self.padding_idx)
        if not padding_mask.any(): padding_mask = None
            
        x = self.embed_tokens(src_tokens)

        # 计算 3D Attention Bias
        def get_dist_features(dist, et):
            n_node = et.size(-1)
            gbf_feature = self.gbf(dist, et)
            
            # 确保精度匹配 (混合精度训练时的常见坑)
            dtype = self.gbf_proj.linear1.weight.dtype
            if gbf_feature.dtype != dtype:
                gbf_feature = gbf_feature.to(dtype)
            
            gbf_result = self.gbf_proj(gbf_feature)
            graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous()
            graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
            return graph_attn_bias
        
        graph_attn_bias = get_dist_features(src_distance, src_edge_type)
        
        # Encoder Forward
        # Returns: (encoder_rep, encoder_pair_rep, ...)
        encoder_rep, _, _, _, _ = self.encoder(
            x, 
            padding_mask=padding_mask, 
            attn_mask=graph_attn_bias
        )
        
        # 返回序列特征 [Batch, SeqLen, Dim]
        return encoder_rep

# --- 架构注册 (保持不变以匹配权重) ---
@register_model_architecture("unimat", "unimat")
def base_architecture(args):
    args.encoder_layers = getattr(args, "encoder_layers", 8)
    args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 512)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 2048)
    args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 64)
    args.dropout = getattr(args, "dropout", 0.1)
    args.emb_dropout = getattr(args, "emb_dropout", 0.1)
    args.attention_dropout = getattr(args, "attention_dropout", 0.1)
    args.activation_dropout = getattr(args, "activation_dropout", 0.0)
    args.pooler_dropout = getattr(args, "pooler_dropout", 0.0)
    args.max_seq_len = getattr(args, "max_seq_len", 1024)
    args.activation_fn = getattr(args, "activation_fn", "gelu")
    args.pooler_activation_fn = getattr(args, "pooler_activation_fn", "tanh")
    args.gaussian_kernel = getattr(args, "gaussian_kernel", True)

@register_model_architecture("unimat", "unimol_large")
def unimol_large_architecture(args):
    base_architecture(args)
    args.encoder_layers = 15