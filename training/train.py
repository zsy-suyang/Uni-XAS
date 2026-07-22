import os
import csv
import json
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributed as dist
import numpy as np
from scipy.optimize import linear_sum_assignment
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from tensorboardX import SummaryWriter
from tqdm import tqdm
from datetime import datetime
from ase.data import chemical_symbols

# 引入模型
from models.structure_encoder import SPTStructureEncoder
from models.spec_encoder import SPTSpecEncoder
from models.xas_siglip import XASSigLIPOfficial   # ablation: siglip
from models.xas_siglip2 import XASSigLIP2         # ablation: siglip2-style stronger baseline
from models.xas_clip_vanilla import XASCLIP       # ablation: clip (InfoNCE)
from models.xas_lip_core import XASLip            # ours: xaslip
from models.forward_rag import XASForwardRAG, XASForwardDirect, compute_intensity_stats
from models.inverse_diffusion import XASInverseDiffusion

def write_scalars(writer, scalars, names, n_iter, tag=None):
    if writer is None:
        return
    for scalar, name in zip(scalars, names):
        if tag is not None:
            name = '/'.join([tag, name])
        writer.add_scalar(name, scalar, n_iter)

def move_to_cuda(sample, device):
    """递归将 Unicore 的嵌套字典数据移动到 GPU"""
    if len(sample) == 0: return {}
    def _move_to_device(obj):
        if torch.is_tensor(obj): return obj.to(device)
        elif isinstance(obj, dict): return {k: _move_to_device(v) for k, v in obj.items()}
        elif isinstance(obj, list): return [_move_to_device(v) for v in obj]
        else: return obj
    return _move_to_device(sample)


def parse_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "yes", "y", "on", "ture"}:
            return True
        if v in {"0", "false", "no", "n", "off"}:
            return False
    if value is None:
        return bool(default)
    return bool(value)


def load_element_energy_dict(csv_path: str):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Energy csv not found: {csv_path}")
    mapping = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ele = str(row.get("Element", "")).strip()
            if not ele:
                continue
            mapping[ele] = (float(row["Min_X"]), float(row["Max_X"]))
    if len(mapping) == 0:
        raise ValueError(f"No valid energy rows in csv: {csv_path}")
    return mapping

class UnifiedTrainer:
    def __init__(
        self,
        config,
        device,
        train_loader,
        valid_loader,
        struct_enc_instance=None,
        distributed=False,
        rank=0,
        world_size=1,
        local_rank=0,
    ):
        self.config = config
        self.args = config['train'] 
        self.device = device
        self.mode = config['mode']
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.distributed = distributed
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.is_main_process = (self.rank == 0)
        self.model_ddp = None
        
        self.struct_enc_instance = struct_enc_instance
        
        self.save_folder = config['paths']['checkpoint_dir']
        self.log_dir = config['paths']['log_dir']
        self.forward_energy_dict = None
        if self.mode == 'forward':
            default_energy_csv = os.path.abspath(
                os.path.join(os.path.dirname(os.path.dirname(__file__)), 'datasets', 'Energy_Ele_Norm.csv')
            )
            energy_csv = str(
                self.config.get('forward_loss', {}).get(
                    'energy_csv',
                    self.config.get('paths', {}).get('energy_csv', default_energy_csv),
                )
            )
            self.forward_energy_dict = load_element_energy_dict(os.path.abspath(energy_csv))

        # Determine experiment name based on explicit clip variant.
        exp_prefix = self.mode
        if self.mode == 'clip':
            clip_cfg = config.get('clip', {})
            variant = clip_cfg.get('variant', 'siglip').lower()
            if variant == 'clip':
                exp_prefix = 'clip'
            elif variant == 'siglip':
                exp_prefix = 'siglip'
            elif variant == 'siglip2':
                exp_prefix = 'siglip2'
            elif variant == 'xaslip':
                exp_prefix = 'xaslip'
            else:
                exp_prefix = f"clip_{variant}"

        exp_tag = self._build_experiment_tag()
        self.exp_name = f"{exp_prefix}_{datetime.now().strftime('%Y%m%d_%H%M')}"
        if exp_tag:
            self.exp_name = f"{self.exp_name}={exp_tag}"
        
        self.init_writer()
        self.log_txt_path = os.path.join(self.save_folder, self.exp_name, 'result.txt')
        
        # --- 1. 初始化模型 ---
        self._init_models()
        self.model.to(self.device)
        
        # --- 2. 构建检索库 ---
        # Direct baselines (retrieval_enabled=False) have no bank; skip them.
        need_bank = (
            self.mode in ['forward', 'inverse']
            and isinstance(self.model, (XASForwardRAG, XASInverseDiffusion))
            and bool(getattr(self.model, "retrieval_enabled", True))
        )
        if need_bank:
            self._build_bank()

        if self.distributed:
            # Keep DDP fast by default for all modes; enable unused-parameter
            # detection only when explicitly requested in config.
            ddp_find_unused_cfg = self.config.get('train', {}).get('ddp_find_unused_parameters', False)
            ddp_find_unused = parse_bool(ddp_find_unused_cfg, default=False)

            if self.is_main_process:
                print(f"[Trainer] DDP find_unused_parameters={ddp_find_unused}")
            self.model_ddp = DDP(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=ddp_find_unused,
            )

        # --- 3. 优化器设置 ---
        self.lr = float(self.args['lr'])
        wd = float(self.args['weight_decay'])
        decay_params = []
        no_decay_params = []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            # Keep CLIP temperature/bias and bias/LayerNorm-like params out of weight decay.
            if (
                name.endswith("bias")
                or ("logit_scale" in name)
                or ("logit_bias" in name)
                or p.ndim == 1
            ):
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        self.optimizer = optim.AdamW(
            [
                {"params": decay_params, "weight_decay": wd},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=self.lr,
        )
        self.scaler = GradScaler()
        
        self.criterion = nn.MSELoss()

        # --- 5. 学习率调度 ---
        self.max_epochs = self.args['epochs']
        try: 
            self.steps_per_epoch = len(train_loader)
        except: 
            self.steps_per_epoch = 1000 
            
        self.max_iter = self.max_epochs * self.steps_per_epoch
        warmup_ratio = float(self.config.get('train', {}).get('warmup_ratio', 0.05))
        warmup_ratio = min(max(warmup_ratio, 0.0), 0.95)
        self.warmup_steps = int(self.max_iter * warmup_ratio)
        self.global_step = 0

        self.best_records = {
                'loss': float('inf'),
                'score': float('-inf'),
                'inverse_metric_best': float('inf'),       # 用于 Fast-Valid
                'inverse_metric_full_best': float('inf'),  # 🟢 新增：用于 Full-Valid
                'inverse_metric_key': None,
            }

    @staticmethod
    def _sanitize_tag(raw_tag: str) -> str:
        # Keep experiment tags filesystem-safe and shell-friendly.
        return re.sub(r"[^A-Za-z0-9_+.-]", "-", str(raw_tag)).strip("-")

    def _append_unique_tag(self, tags, tag):
        t = self._sanitize_tag(tag)
        if t and t not in tags:
            tags.append(t)

    @staticmethod
    def _resolve_required_file(path_like, field_name: str) -> str:
        if path_like is None or str(path_like).strip() == "":
            raise ValueError(f"Missing required config field: {field_name}")
        resolved = os.path.abspath(os.path.expanduser(str(path_like)))
        if not os.path.isfile(resolved):
            raise FileNotFoundError(
                f"Required file for {field_name} not found: {resolved}"
            )
        return resolved

    @staticmethod
    def _strip_module_prefix(state_dict):
        if not isinstance(state_dict, dict) or len(state_dict) == 0:
            return state_dict
        keys = list(state_dict.keys())
        if all(k.startswith("module.") for k in keys):
            return {k[len("module."):]: v for k, v in state_dict.items()}
        return state_dict

    def _load_clip_backbone_strict(self, temp_clip, raw_state_dict, ckpt_path: str):
        state_dict = self._strip_module_prefix(raw_state_dict)
        model_state = temp_clip.state_dict()
        compatible = {}
        mismatched = []
        for k, v in state_dict.items():
            if k in model_state:
                if torch.is_tensor(v) and torch.is_tensor(model_state[k]) and model_state[k].shape == v.shape:
                    compatible[k] = v
                else:
                    mismatched.append(k)
        missing, unexpected = temp_clip.load_state_dict(compatible, strict=False)

        critical_prefixes = (
            "structure_encoder.",
            "spec_encoder.",
            "struct_proj.",
            "spec_proj.",
        )
        missing_report = []
        for prefix in critical_prefixes:
            target_keys = [k for k in model_state.keys() if k.startswith(prefix)]
            if len(target_keys) == 0:
                continue
            loaded_keys = [k for k in compatible.keys() if k.startswith(prefix)]
            ratio = len(loaded_keys) / float(len(target_keys))
            if ratio < 0.95:
                missing_report.append((prefix, len(loaded_keys), len(target_keys), ratio))

        if len(missing_report) > 0:
            detail = ", ".join(
                f"{p} {n}/{t} ({r:.1%})" for p, n, t, r in missing_report
            )
            raise RuntimeError(
                f"CLIP checkpoint load failed (insufficient critical coverage): {detail}. "
                f"checkpoint={ckpt_path}"
            )

        if self.is_main_process:
            print(
                f"[CLIP-Load] checkpoint={ckpt_path} | compatible={len(compatible)} "
                f"missing={len(missing)} unexpected={len(unexpected)} mismatched={len(mismatched)}"
            )

    def _build_experiment_tag(self):
        tags = []
        clip_cfg = self.config.get('clip', {})
        spec_cfg = self.config.get('spectrum', {})

        if self.mode == 'clip':
            variant = str(clip_cfg.get('variant', 'siglip')).lower()
            variant_alias = {
                'siglip2': 'S2',
                'xaslip': 'XASLip',
                'siglip': 'S1',
                'clip': 'CLIP',
            }.get(variant, variant.upper())
            self._append_unique_tag(tags, variant_alias)

            if bool(spec_cfg.get('physics_aware', False)):
                self._append_unique_tag(tags, 'PA')


        elif self.mode == 'forward':
            rag_cfg = self.config.get('rag', {})
            retrieval_enabled = parse_bool(rag_cfg.get('retrieval_enabled', True), default=True)
            intensity_decompose = parse_bool(rag_cfg.get('intensity_decompose', False), default=False)
            retrieved_intensity_prior = parse_bool(rag_cfg.get('retrieved_intensity_prior', False), default=False)
            finetune_backbone = parse_bool(rag_cfg.get('finetune_backbone', False), default=False)
            self._append_unique_tag(tags, 'RAG' if retrieval_enabled else 'Direct')
            if retrieval_enabled and parse_bool(self.config.get('forward_align', {}).get('enabled', False), default=False):
                self._append_unique_tag(tags, 'align')
            if parse_bool(self.config.get('physics_local', {}).get('enabled', False), default=False):
                self._append_unique_tag(tags, 'PhysLocal')
            if retrieval_enabled and intensity_decompose:
                self._append_unique_tag(tags, 'Idec')
            if retrieval_enabled and retrieved_intensity_prior:
                self._append_unique_tag(tags, 'Iprior')
            if retrieval_enabled and finetune_backbone:
                self._append_unique_tag(tags, 'FT')

            if retrieval_enabled:
                split_heads = intensity_decompose or parse_bool(rag_cfg.get('decoder_split_heads', True), default=True)
            else:
                split_heads = parse_bool(self.config.get('forward_direct', {}).get('split_heads', True), default=True)
            self._append_unique_tag(tags, 'DH' if split_heads else 'SH')

            # Variant tag is meaningful only for retrieval-enabled forward mode
            # where CLIP checkpoint/encoders are actually used.
            if retrieval_enabled:
                variant = str(clip_cfg.get('variant', 'siglip')).lower()
                if variant in ('siglip2', 'xaslip'):
                    self._append_unique_tag(tags, 'S2')
                elif variant == 'siglip':
                    self._append_unique_tag(tags, 'S1')
        elif self.mode == 'inverse':
            inv_cfg = self.config.get('inverse', {})
            retrieval_enabled = parse_bool(inv_cfg.get('retrieval_enabled', True), default=True)
            pr_flow_enabled = parse_bool(inv_cfg.get('pr_flow_enabled', True), default=True)
            self._append_unique_tag(tags, 'RAG' if retrieval_enabled else 'Direct')
            if not pr_flow_enabled:
                self._append_unique_tag(tags, 'noPR')

            if retrieval_enabled:
                variant = str(clip_cfg.get('variant', 'siglip')).lower()
                if variant in ('siglip2', 'xaslip'):
                    self._append_unique_tag(tags, 'S2')
                elif variant == 'siglip':
                    self._append_unique_tag(tags, 'S1')

        # Optional manual suffix in config:
        # experiment:
        #   name_tag: "custom+tag"
        manual_tag = str(self.config.get('experiment', {}).get('name_tag', '')).strip()
        if manual_tag:
            for part in manual_tag.split('+'):
                self._append_unique_tag(tags, part)

        return '+'.join(tags)

    def _init_models(self):
        if self.is_main_process:
            print(f"[Trainer] Initializing models for mode: {self.mode}...")
        clip_variant = str(self.config.get('clip', {}).get('variant', 'siglip')).lower()
        clip_cfg = self.config.get('clip', {})
        if clip_variant == 'siglip':
            clip_model_cls = XASSigLIPOfficial   # ablation: SigLIP pairwise sigmoid
        elif clip_variant == 'siglip2':
            clip_model_cls = XASSigLIP2          # ablation: SigLIP2-style baseline
        elif clip_variant == 'xaslip':
            clip_model_cls = XASLip              # ours: SigLIP2 fallback + optional hard-negative focus
        else:
            clip_model_cls = XASCLIP             # ablation: symmetric InfoNCE (clip)
        if self.is_main_process:
            print(f"[Trainer] CLIP variant: {clip_variant}")
        
        # 1. Structure Encoder (Uni-Mol)
        if self.struct_enc_instance:
            struct_enc = self.struct_enc_instance
        else:
            if self.is_main_process:
                print("Initializing new SPTStructureEncoder instance...")
            struct_enc = SPTStructureEncoder(self.config)

        # 2. Spectrum Encoder (SPT)
        # Not needed for Forward-A (direct, retrieval disabled).
        rag_cfg = self.config.get('rag', {})
        is_forward_direct = self.mode == 'forward' and not parse_bool(rag_cfg.get('retrieval_enabled', True), default=True)
        need_spec_encoder = (
            self.mode == 'clip'
            or self.mode == 'inverse'
            or (self.mode == 'forward' and not is_forward_direct)
        )
        spec_enc = None
        if need_spec_encoder:
            spec_enc = SPTSpecEncoder(
                input_dim=self.config['spectrum']['input_dim'],
                seq_len=self.config['spectrum']['seq_len'],
                embed_dim=self.config['model']['embed_dim'],
                d_model=self.config['spectrum']['d_model'],
                d_ff=self.config['spectrum']['d_ff'],
                num_layers=self.config['spectrum']['num_layers'],
                physics_aware=bool(self.config.get('spectrum', {}).get('physics_aware', False)),
                edge_pool_window=int(self.config.get('spectrum', {}).get('edge_pool_window', 9)),
            )

        # Variant-specific optional kwargs.
        _siglip2_keys = (
            'map_heads', 'map_mix', 'locca_weight',
        )
        if clip_variant in ('siglip2', 'xaslip'):
            variant_kwargs = {k: clip_cfg[k] for k in _siglip2_keys if k in clip_cfg}
        else:
            variant_kwargs = {}

        # 3. 组装模型
        if self.mode == 'clip':
            self.model = clip_model_cls(
                structure_encoder=struct_enc,
                spec_encoder=spec_enc,
                embed_dim=self.config['model']['embed_dim'],
                projection_dim=self.config['clip']['projection_dim'],
                init_scale=self.config['clip']['init_scale'],
                init_bias=self.config['clip']['init_bias'],
                logit_scale_max=float(clip_cfg.get('logit_scale_max', 100.0)),
                logit_scale_min=float(clip_cfg.get('logit_scale_min', 1e-3)),
                **variant_kwargs,
            )
        elif self.mode in ['forward', 'inverse']:
            task_cfg = self.config.get('rag', {}) if self.mode == 'forward' else self.config.get('inverse', {})
            spec_len = self.config['spectrum']['seq_len']
            local_cfg = self.config.get('physics_local', {})

            # ── Ablation A: Direct MLP — no CLIP pre-training, no retrieval ────────────
            # Activated by setting  rag.retrieval_enabled: false  in the config.
            if self.mode == 'forward' and not parse_bool(task_cfg.get('retrieval_enabled', True), default=True):
                direct_cfg = self.config.get('forward_direct', {})
                if self.is_main_process:
                    print(">>> [Forward-A] retrieval_enabled=False → XASForwardDirect (no CLIP, no bank).")
                self.model = XASForwardDirect(
                    structure_encoder=struct_enc,
                    encoder_embed_dim=self.config['model']['embed_dim'],
                    spec_dim=spec_len,
                    hidden_dim=int(direct_cfg.get('hidden_dim', self.config['model']['embed_dim'])),
                    dropout=float(direct_cfg.get('dropout', 0.0)),
                    finetune_backbone=parse_bool(direct_cfg.get('finetune_backbone', True), default=True),
                    split_heads=parse_bool(direct_cfg.get('split_heads', True), default=True),
                    local_physics_enabled=parse_bool(local_cfg.get('enabled', False), default=False),
                    local_channel_gate=parse_bool(local_cfg.get('channel_gate', False), default=False),
                    local_hidden_dim=int(local_cfg.get('hidden_dim', 256)),
                    local_num_layers=int(local_cfg.get('num_layers', 4)),
                    local_cutoff=float(local_cfg.get('cutoff', 8.0)),
                    local_max_neighbors=int(local_cfg.get('max_neighbors', 12)),
                    local_max_atoms=int(local_cfg.get('max_local_atoms', 96)),
                    local_num_rbf=int(local_cfg.get('num_rbf', 64)),
                    local_dropout=float(local_cfg.get('dropout', 0.1)),
                    local_fusion_bias=float(local_cfg.get('fusion_bias', -2.0)),
                )

            # ── Ablation B / C: RAG with CLIP-fine-tuned encoder ────────────────────────
            else:
                if self.is_main_process:
                    print(f">>> Loading Pre-trained CLIP Weights for {self.mode}...")
                clip_ckpt_raw = task_cfg.get('clip_checkpoint', self.config.get('rag', {}).get('clip_checkpoint', None))
                clip_ckpt = self._resolve_required_file(
                    clip_ckpt_raw,
                    f"{self.mode}.clip_checkpoint",
                )
                if self.is_main_process:
                    print(f"Loading CLIP from: {clip_ckpt}")

                checkpoint = torch.load(clip_ckpt, map_location='cpu')
                state_dict = checkpoint.get('model_state_dict', checkpoint.get('model', checkpoint))

                temp_clip = clip_model_cls(
                    structure_encoder=struct_enc,
                    spec_encoder=spec_enc,
                    embed_dim=self.config['model']['embed_dim'],
                    projection_dim=self.config['clip']['projection_dim'],
                    init_scale=self.config['clip']['init_scale'],
                    init_bias=self.config['clip']['init_bias'],
                    logit_scale_max=float(clip_cfg.get('logit_scale_max', 100.0)),
                    logit_scale_min=float(clip_cfg.get('logit_scale_min', 1e-3)),
                    **variant_kwargs,
                )
                self._load_clip_backbone_strict(temp_clip, state_dict, ckpt_path=clip_ckpt)
                struct_enc = temp_clip.structure_encoder
                spec_enc = temp_clip.spec_encoder
                struct_proj = temp_clip.struct_proj
                spec_proj = temp_clip.spec_proj
                del temp_clip
                if self.is_main_process:
                    print(">>> CLIP Weights Loaded Successfully.")

                if self.mode == 'forward':
                    top_k = task_cfg.get('top_k', 5)
                    self.model = XASForwardRAG(
                        struct_enc,
                        spec_enc,
                        struct_proj,
                        spec_proj,
                        embed_dim=self.config['clip']['projection_dim'],
                        top_k=top_k,
                        spec_dim=spec_len,
                        finetune_backbone=parse_bool(task_cfg.get('finetune_backbone', False), default=False),
                        decoder_num_layers=int(task_cfg.get('decoder_num_layers', 4)),
                        decoder_num_heads=int(task_cfg.get('decoder_num_heads', 8)),
                        decoder_dropout=float(task_cfg.get('decoder_dropout', 0.1)),
                        decoder_split_heads=parse_bool(task_cfg.get('decoder_split_heads', True), default=True),
                        decoder_decompose_intensity=parse_bool(task_cfg.get('intensity_decompose', False), default=False),
                        retrieved_intensity_prior=parse_bool(task_cfg.get('retrieved_intensity_prior', False), default=False),
                        retrieved_intensity_prior_scale=float(task_cfg.get('retrieved_intensity_prior_scale', 1.0)),
                        intensity_gain_init=float(task_cfg.get('intensity_gain_init', 1.0)),
                        decoder_raw_query_residual=parse_bool(task_cfg.get('decoder_raw_query_residual', True), default=True),
                        retrieved_score_temperature=float(task_cfg.get('retrieved_score_temperature', 0.1)),
                        local_physics_enabled=parse_bool(local_cfg.get('enabled', False), default=False),
                        local_channel_gate=parse_bool(local_cfg.get('channel_gate', False), default=False),
                        local_hidden_dim=int(local_cfg.get('hidden_dim', 256)),
                        local_num_layers=int(local_cfg.get('num_layers', 4)),
                        local_cutoff=float(local_cfg.get('cutoff', 8.0)),
                        local_max_neighbors=int(local_cfg.get('max_neighbors', 12)),
                        local_max_atoms=int(local_cfg.get('max_local_atoms', 96)),
                        local_num_rbf=int(local_cfg.get('num_rbf', 64)),
                        local_dropout=float(local_cfg.get('dropout', 0.1)),
                        local_fusion_bias=float(local_cfg.get('fusion_bias', -2.0)),
                    )
                else:
                    inv_cfg = self.config.get('inverse', {})
                    pad_idx = struct_enc.task.dictionary.pad()
                    inv_retrieval_enabled = parse_bool(inv_cfg.get('retrieval_enabled', True), default=True)
                    inv_pr_flow_enabled = parse_bool(inv_cfg.get('pr_flow_enabled', True), default=True)
                    if self.is_main_process:
                        if inv_retrieval_enabled and inv_pr_flow_enabled:
                            print(">>> [Inverse-C] retrieval_enabled=True, pr_flow_enabled=True → full PR-Flow inverse model.")
                        elif inv_retrieval_enabled and (not inv_pr_flow_enabled):
                            print(">>> [Inverse-B] retrieval_enabled=True, pr_flow_enabled=False → retrieval ablation without permutation rectification.")
                        else:
                            print(">>> [Inverse-A] retrieval_enabled=False, pr_flow_enabled=False/optional → direct inverse baseline without retrieval.")
                    self.model = XASInverseDiffusion(
                        structure_encoder=struct_enc,
                        spec_encoder=spec_enc,
                        struct_proj=struct_proj,
                        spec_proj=spec_proj,
                        embed_dim=self.config['clip']['projection_dim'],
                        top_k=inv_cfg.get('top_k', 8),
                        retrieval_enabled=inv_retrieval_enabled,
                        pr_flow_enabled=inv_pr_flow_enabled,
                        direct_cond_k=inv_cfg.get('direct_cond_k', 1),
                        spec_dim=spec_len,
                        num_atom_types=len(struct_enc.task.dictionary),
                        pad_idx=pad_idx,
                        latent_len=inv_cfg.get('latent_len', 16),
                        d_latent=inv_cfg.get('d_latent', 256),
                        latent_layers=inv_cfg.get('latent_layers', 4),
                        decoder_layers=inv_cfg.get('decoder_layers', 8),
                        decoder_heads=inv_cfg.get('decoder_heads', 8),
                        num_rbf=inv_cfg.get('num_rbf', 64),
                        rbf_r_max=float(inv_cfg.get('rbf_r_max', 10.0)),
                        coord_update_freq=inv_cfg.get('coord_update_freq', 2),
                        sigma_min=float(inv_cfg.get('sigma_min', 1e-4)),
                        denoise_layers=inv_cfg.get('denoise_layers', 6),
                        diffusion_steps=inv_cfg.get('diffusion_steps', 1000),
                        beta_start=inv_cfg.get('beta_start', 1e-4),
                        beta_end=inv_cfg.get('beta_end', 2e-2),
                        x1_weight=float(inv_cfg.get('x1_weight', 0.0)),
                        retrieval_conf_threshold=float(inv_cfg.get('retrieval_conf_threshold', -1.0)),
                        retrieval_softmax_temp=float(inv_cfg.get('retrieval_softmax_temp', 1.0)),
                        cond_drop_prob=float(inv_cfg.get('cond_drop_prob', 0.0)),
                        cfg_scale=float(inv_cfg.get('cfg_scale', 1.0)),
                        cfg_ramp=parse_bool(inv_cfg.get('cfg_ramp', True), default=True),
                        x0_weight=float(inv_cfg.get('x0_weight', 0.0)),
                        radial_weight=float(inv_cfg.get('radial_weight', 0.0)),
                        aux_loss_snr_weight=parse_bool(inv_cfg.get('aux_loss_snr_weight', True), default=True),
                        pred_target=str(inv_cfg.get('pred_target', 'eps')),
                        sample_max_coord_norm=float(inv_cfg.get('sample_max_coord_norm', 10.0)),
                        sample_noise_scale=float(inv_cfg.get('sample_noise_scale', 0.0)),
                    )

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _build_bank(self):
        """构建检索库：forward 用光谱库，inverse 用结构库。

        Distributed behavior:
        - Each rank encodes its own shard (no duplicated full-dataset encoding).
        - Then all ranks all-gather local shards into the same full bank tensor.
        - This keeps retrieval semantics identical across single/multi-GPU.
        """
        bank_name = "Spectrum" if self.mode == "forward" else "Structure"
        if self.is_main_process:
            print(f">>> Building {bank_name} Retrieval Bank (Accelerated)...")
        self.model.eval()
        local_bank_list = []
        bank_id_list = []
        bank_stat_list = []
        # Baseline forward-RAG bank only stores spectrum embeddings.
        
        # 1. 获取 Task 实例
        task = self.model.structure_encoder.task
        
        # 2. 临时创建一个高吞吐量的 Batch Iterator
        # 推理时显存占用极低，但不要开太大导致 OOM
        bank_cfg = self.config.get('rag', {}) if self.mode == 'forward' else self.config.get('inverse', {})
        infer_batch_size = int(bank_cfg.get('bank_batch_size', 256))
        infer_batch_size = max(1, infer_batch_size)
        if self.is_main_process:
            print(f"--> Using Inference Batch Size: {infer_batch_size}")
        
        batch_iterator = task.get_batch_iterator(
            dataset=task.datasets['train'], 
            batch_size=infer_batch_size,
            ignore_invalid_inputs=True,
            required_batch_size_multiple=1,
            seed=42,
            num_workers=int(self.config.get('train', {}).get('num_workers', 8)),
            num_shards=self.world_size if self.distributed else 1,
            shard_id=self.rank if self.distributed else 0,
        ).next_epoch_itr(shuffle=False) 
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(batch_iterator, desc="Encoding Bank", disable=not self.is_main_process), start=1):
                batch = move_to_cuda(batch, self.device)
                if not isinstance(batch, dict):
                    raise RuntimeError(
                        f"[Bank] Invalid batch type at idx={batch_idx}, rank={self.rank}: {type(batch)}"
                    )
                if len(batch) == 0:
                    # Known UniNMR shard-tail behavior on some ranks in distributed mode.
                    # Treat as end-of-shard sentinel and stop this rank's encoding loop.
                    print(f"[Bank] Empty shard-tail batch encountered at idx={batch_idx}, rank={self.rank}; stop this shard.")
                    break
                if 'net_input' not in batch:
                    raise RuntimeError(
                        f"[Bank] Missing net_input at idx={batch_idx}, rank={self.rank}. keys={list(batch.keys())}"
                    )

                target_dict = batch.get('target', {})
                if not isinstance(target_dict, dict):
                    raise RuntimeError(
                        f"[Bank] Missing/invalid target dict at idx={batch_idx}, rank={self.rank}. keys={list(batch.keys())}"
                    )
                sample_idx = target_dict.get('sample_idx', None)
                if sample_idx is None or (not torch.is_tensor(sample_idx)):
                    raise RuntimeError(
                        f"[Bank] Missing target.sample_idx at idx={batch_idx}, rank={self.rank}. target_keys={list(target_dict.keys())}"
                    )
                
                with autocast():
                    if self.mode == 'forward':
                        spec_target = target_dict.get('finetune_target', None)
                        if spec_target is None:
                            raise RuntimeError(
                                f"[Bank] Missing target.finetune_target at idx={batch_idx}, rank={self.rank}. "
                                f"target_keys={list(target_dict.keys())}"
                            )
                        if spec_target.dim() == 3 and spec_target.size(-1) == 1:
                            spec_target = spec_target.squeeze(-1)
                        bank_feat = self.model.encode_spectrum_embedding(spec_target)
                        if isinstance(self.model, XASForwardRAG) and bool(getattr(self.model, "use_retrieved_intensity_prior", False)):
                            bank_stat_list.append(compute_intensity_stats(spec_target).detach())
                    else:
                        bank_feat = self.model.encode_structure_embedding(batch)
                
                local_bank_list.append(bank_feat.detach())
                sid = sample_idx.detach().view(-1).to(self.device).long()
                if sid.numel() != bank_feat.size(0):
                    raise RuntimeError(
                        f"[Bank] sample_idx/bank_feat length mismatch at idx={batch_idx}, rank={self.rank}: "
                        f"sid={sid.numel()} feat={bank_feat.size(0)}"
                    )
                bank_id_list.append(sid)
        
        # 3. 拼接本 rank 分片，再 all-gather 到全量 bank
        if len(local_bank_list) > 0:
            local_bank = torch.cat(local_bank_list, dim=0).to(self.device)
        else:
            raise RuntimeError(
                f"[Bank] No valid bank features were encoded on rank={self.rank}. "
                "Please inspect train iterator and dataset integrity."
            )

        if self.distributed and dist.is_initialized():
            full_bank = self._concat_all_gather_no_grad(local_bank)
        else:
            full_bank = local_bank
        if self.is_main_process:
            print(f">>> Bank Built. Shape: {full_bank.shape}")

        if len(bank_id_list) == 0:
            raise RuntimeError(
                f"[Bank] No valid bank sample_idx were encoded on rank={self.rank}."
            )
        local_ids = torch.cat(bank_id_list, dim=0).to(self.device).long()
        if self.distributed and dist.is_initialized():
            bank_ids = self._concat_all_gather_no_grad(local_ids)
        else:
            bank_ids = local_ids
        if bank_ids.size(0) != full_bank.size(0):
            raise RuntimeError(
                f"[Bank] bank_ids size {tuple(bank_ids.shape)} != bank size {tuple(full_bank.shape)}. "
                "This indicates inconsistent batch construction across ranks."
            )
        if self.is_main_process:
            print(f">>> Bank IDs Built. Shape: {bank_ids.shape}")

        full_bank_stats = None
        if self.mode == 'forward' and isinstance(self.model, XASForwardRAG) and bool(getattr(self.model, "use_retrieved_intensity_prior", False)):
            if len(bank_stat_list) == 0:
                raise RuntimeError("[Bank] Retrieved intensity prior is enabled, but no bank stats were collected.")
            local_stats = torch.cat(bank_stat_list, dim=0).to(self.device)
            if self.distributed and dist.is_initialized():
                full_bank_stats = self._concat_all_gather_no_grad(local_stats)
            else:
                full_bank_stats = local_stats
            if full_bank_stats.size(0) != full_bank.size(0):
                raise RuntimeError(
                    f"[Bank] bank_intensity_stats size {tuple(full_bank_stats.shape)} != bank size {tuple(full_bank.shape)}."
                )

        # 注入模型
        if self.mode == 'forward' and isinstance(self.model, XASForwardRAG):
            self.model.set_bank(full_bank, bank_ids=bank_ids, bank_intensity_stats=full_bank_stats)
        else:
            self.model.set_bank(full_bank, bank_ids=bank_ids)

    def init_writer(self):
        if not self.is_main_process:
            self.writer = None
            return
        log_dir = os.path.join(self.log_dir, self.exp_name)
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(os.path.join(self.save_folder, self.exp_name), exist_ok=True)
        self.writer = SummaryWriter(log_dir)
        try:
            with open(os.path.join(log_dir, 'config.json'), 'w') as f:
                json.dump(self.config, f, indent=4)
        except:
            pass

    def _adjust_learning_rate(self):
        step = self.global_step
        if step < self.warmup_steps:
            lr = self.lr * float(step) / float(self.warmup_steps)
        else:
            progress = float(step - self.warmup_steps) / float(max(1, self.max_iter - self.warmup_steps))
            lr = self.lr * 0.5 * (1.0 + np.cos(np.pi * progress))
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr

    def _soft_peak_index(self, x, tau=10.0):
        # x: [B, T]
        idx = torch.arange(x.size(-1), device=x.device, dtype=x.dtype).view(1, -1)
        w = torch.softmax(x * tau, dim=-1)
        return (w * idx).sum(dim=-1)

    def _masked_coord_mse(self, pred, target, mask):
        # pred/target: [B,N,3], mask: [B,N,1]
        denom = (mask.sum() * 3.0).clamp_min(1.0)
        return (((pred - target) ** 2) * mask).sum() / denom

    def _center_coord_with_mask(self, coord, mask):
        # coord: [B,N,3], mask: [B,N,1]
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        center = (coord * mask).sum(dim=1, keepdim=True) / denom
        return (coord - center) * mask

    def _coord_mse_per_item(self, pred, target, mask):
        # pred/target: [B,N,3], mask: [B,N,1] -> [B]
        sq = ((pred - target) ** 2) * mask
        num = sq.sum(dim=(1, 2))
        den = (mask.sum(dim=(1, 2)) * 3.0).clamp_min(1.0)
        return num / den

    def _kabsch_rmsd_per_item(self, pred, target, mask):
        # pred/target: [B,N,3], mask: [B,N,1] -> [B]
        bsz = pred.size(0)
        out = pred.new_full((bsz,), float("nan"))
        valid_bool = mask.squeeze(-1) > 0.5
        for i in range(bsz):
            keep = valid_bool[i]
            p = pred[i][keep]
            q = target[i][keep]
            if p.size(0) < 3:
                continue
            p_cent = p - p.mean(dim=0, keepdim=True)
            q_cent = q - q.mean(dim=0, keepdim=True)
            h = p_cent.transpose(0, 1) @ q_cent
            try:
                u, _, vh = torch.linalg.svd(h)
            except RuntimeError:
                continue
            # Row-vector convention: points are [N,3], apply as p @ R.
            # Correct Kabsch rotation is R = U @ Vh.
            r = u @ vh
            if torch.det(r) < 0:
                u = u.clone()
                u[:, -1] *= -1.0
                r = u @ vh
            p_aligned = p_cent @ r
            out[i] = torch.sqrt(((p_aligned - q_cent) ** 2).sum(dim=-1).mean().clamp_min(0.0))
        return out

    def _kabsch_rmsd_ot_per_item(self, pred, target, atom_types, mask, max_iters: int = 4):
        # Permutation-invariant RMSD via iterative Hungarian-Kabsch (ICP-style).
        # pred/target: [B,N,3], atom_types: [B,N], mask: [B,N,1] -> [B]
        bsz = pred.size(0)
        out = pred.new_full((bsz,), float("nan"))
        valid_bool = mask.squeeze(-1) > 0.5

        for i in range(bsz):
            keep = valid_bool[i]
            p = pred[i][keep]
            q = target[i][keep]
            t = atom_types[i][keep]
            if p.size(0) < 3:
                continue

            p_cent = p - p.mean(dim=0, keepdim=True)
            q_cent = q - q.mean(dim=0, keepdim=True)
            q_match = q_cent.clone()
            p_aligned = p_cent

            # Alternate between rotation and same-type assignment.
            for _ in range(max(1, int(max_iters))):
                h = p_cent.transpose(0, 1) @ q_match
                try:
                    u, _, vh = torch.linalg.svd(h)
                except RuntimeError:
                    q_match = None
                    break
                r = u @ vh
                if torch.det(r) < 0:
                    u = u.clone()
                    u[:, -1] *= -1.0
                    r = u @ vh
                p_aligned = p_cent @ r

                new_q_match = torch.empty_like(q_cent)
                for typ in torch.unique(t):
                    idx = torch.nonzero(t.eq(typ), as_tuple=False).squeeze(-1)
                    if idx.numel() <= 1:
                        new_q_match[idx] = q_cent[idx]
                        continue
                    cost = torch.cdist(p_aligned[idx], q_cent[idx], p=2).pow(2)
                    row_ind, col_ind = linear_sum_assignment(cost.detach().cpu().numpy())
                    row_t = idx[torch.as_tensor(row_ind, device=idx.device, dtype=torch.long)]
                    col_t = idx[torch.as_tensor(col_ind, device=idx.device, dtype=torch.long)]
                    new_q_match[row_t] = q_cent[col_t]
                q_match = new_q_match

            if q_match is None:
                continue
            out[i] = torch.sqrt(((p_aligned - q_match) ** 2).sum(dim=-1).mean().clamp_min(0.0))
        return out

    def _rdf_l1_per_item(self, pred, target, mask, num_bins=64, r_max=8.0):
        # pred/target: [B,N,3], mask: [B,N,1] -> [B]
        bsz = pred.size(0)
        out = pred.new_full((bsz,), float("nan"))
        valid_bool = mask.squeeze(-1) > 0.5
        for i in range(bsz):
            keep = valid_bool[i]
            p = pred[i][keep]
            q = target[i][keep]
            if p.size(0) < 2:
                continue
            pd = torch.pdist(p, p=2)
            qd = torch.pdist(q, p=2)
            if pd.numel() == 0 or qd.numel() == 0:
                continue
            ph = torch.histc(pd, bins=int(num_bins), min=0.0, max=float(r_max))
            qh = torch.histc(qd, bins=int(num_bins), min=0.0, max=float(r_max))
            ph = ph / ph.sum().clamp_min(1.0)
            qh = qh / qh.sum().clamp_min(1.0)
            out[i] = torch.abs(ph - qh).sum()
        return out

    def _restore_e0_to_ev(self, e0_norm, absorber_ids):
        if self.forward_energy_dict is None:
            raise RuntimeError("Forward E0 loss in eV requires a loaded element-energy dictionary.")
        if absorber_ids is None or (not torch.is_tensor(absorber_ids)):
            raise RuntimeError("Missing target.absorber_group_id for forward E0 eV conversion.")

        e0_flat = e0_norm.view(-1).float()
        abs_flat = absorber_ids.view(-1).to(device=e0_norm.device, dtype=torch.long)
        if e0_flat.numel() != abs_flat.numel():
            raise RuntimeError(
                f"E0/absorber size mismatch: e0={tuple(e0_norm.shape)} absorber={tuple(absorber_ids.shape)}"
            )

        out = e0_flat.clone()
        for z in torch.unique(abs_flat).tolist():
            z = int(z)
            if z <= 0 or z >= len(chemical_symbols):
                raise ValueError(f"Invalid absorber_group_id for E0 conversion: {z}")
            sym = chemical_symbols[z]
            if sym not in self.forward_energy_dict:
                raise KeyError(f"Element '{sym}' not found in Energy_Ele_Norm.csv.")
            min_x, max_x = self.forward_energy_dict[sym]
            mask = abs_flat.eq(z)
            out[mask] = out[mask] * (max_x - min_x) + min_x
        return out.view_as(e0_norm)

    def _compute_forward_loss(self, pred_spec, target_spec, absorber_ids, forward_aux=None):
        # 129-d protocol: [E0] + [I_128]
        pred_e0, pred_i = pred_spec[:, :1], pred_spec[:, 1:]
        tgt_e0, tgt_i = target_spec[:, :1], target_spec[:, 1:]
        pred_e0_ev = self._restore_e0_to_ev(pred_e0, absorber_ids)
        tgt_e0_ev = self._restore_e0_to_ev(tgt_e0, absorber_ids)

        w_cfg = self.config.get('forward_loss', {})
        loss_type = str(w_cfg.get('type', 'auto')).lower()
        if loss_type == 'auto':
            loss_type = 'mse'

        if loss_type == 'mse':
            w_e0 = float(w_cfg.get('w_e0', 1.0))
            w_shape = float(w_cfg.get('w_shape', 1.0))
            loss_e0 = F.mse_loss(pred_e0_ev, tgt_e0_ev)
            loss_shape = F.mse_loss(pred_i, tgt_i)
            total = w_e0 * loss_e0 + w_shape * loss_shape
            zero = torch.zeros((), device=pred_spec.device, dtype=pred_spec.dtype)
            comp = {
                'loss_e0': loss_e0.detach(),
                'loss_shape': loss_shape.detach(),
                'loss_shape_norm': zero.detach(),
                'loss_gain': zero.detach(),
                'loss_bias': zero.detach(),
                'loss_grad': zero.detach(),
                'loss_peak': zero.detach(),
            }
            if isinstance(forward_aux, dict) and len(forward_aux) > 0:
                tgt_bias = tgt_i.mean(dim=-1, keepdim=True)
                tgt_centered = tgt_i - tgt_bias
                tgt_gain = tgt_centered.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                tgt_shape_norm = tgt_centered / tgt_gain

                w_shape_norm = float(w_cfg.get('w_shape_norm', 0.05))
                w_gain = float(w_cfg.get('w_gain', 0.10))
                w_bias = float(w_cfg.get('w_bias', 0.10))

                pred_shape_norm = forward_aux.get('pred_shape_norm', None)
                pred_gain = forward_aux.get('pred_gain', None)
                pred_bias = forward_aux.get('pred_bias', None)

                if pred_shape_norm is not None and w_shape_norm > 0.0:
                    loss_shape_norm = F.mse_loss(pred_shape_norm, tgt_shape_norm)
                    total = total + w_shape_norm * loss_shape_norm
                    comp['loss_shape_norm'] = loss_shape_norm.detach()
                if pred_gain is not None and w_gain > 0.0:
                    loss_gain = F.mse_loss(pred_gain, tgt_gain)
                    total = total + w_gain * loss_gain
                    comp['loss_gain'] = loss_gain.detach()
                if pred_bias is not None and w_bias > 0.0:
                    loss_bias = F.mse_loss(pred_bias, tgt_bias)
                    total = total + w_bias * loss_bias
                    comp['loss_bias'] = loss_bias.detach()
            return total, comp

        # Baseline forward uses plain MSE; keep other loss types unsupported.

        w_e0 = float(w_cfg.get('w_e0', 1.0))
        w_shape = float(w_cfg.get('w_shape', 1.0))
        w_grad = float(w_cfg.get('w_grad', 0.2))
        w_peak = float(w_cfg.get('w_peak', 0.1))

        loss_e0 = F.smooth_l1_loss(pred_e0_ev, tgt_e0_ev)
        loss_shape = F.mse_loss(pred_i, tgt_i)

        pred_grad = pred_i[:, 1:] - pred_i[:, :-1]
        tgt_grad = tgt_i[:, 1:] - tgt_i[:, :-1]
        loss_grad = F.l1_loss(pred_grad, tgt_grad)

        pred_peak_pos = self._soft_peak_index(pred_i)
        tgt_peak_pos = self._soft_peak_index(tgt_i)
        pred_peak_amp = pred_i.max(dim=-1).values
        tgt_peak_amp = tgt_i.max(dim=-1).values
        loss_peak = F.smooth_l1_loss(pred_peak_pos, tgt_peak_pos) + F.smooth_l1_loss(pred_peak_amp, tgt_peak_amp)

        total = w_e0 * loss_e0 + w_shape * loss_shape + w_grad * loss_grad + w_peak * loss_peak

        comp = {
            'loss_e0': loss_e0.detach(),
            'loss_shape': loss_shape.detach(),
            'loss_grad': loss_grad.detach(),
            'loss_peak': loss_peak.detach(),
        }
        return total, comp

    def _train_model(self):
        return self.model_ddp if self.model_ddp is not None else self.model

    def _concat_all_gather_with_local_grad(self, x):
        if (not self.distributed) or self.world_size == 1:
            return x
        x = x.contiguous()
        gathered = [torch.zeros_like(x).contiguous() for _ in range(self.world_size)]
        dist.all_gather(gathered, x.detach().contiguous())
        gathered[self.rank] = x
        return torch.cat(gathered, dim=0)

    def _concat_all_gather_no_grad(self, x):
        if (not self.distributed) or self.world_size == 1:
            return x
        x = x.contiguous()
        
        # Robust all_gather that handles different batch sizes across ranks
        local_size = torch.tensor([x.size(0)], device=x.device, dtype=torch.long)
        size_list = [torch.zeros_like(local_size) for _ in range(self.world_size)]
        dist.all_gather(size_list, local_size)
        sizes = [int(s.item()) for s in size_list]
        max_size = max(sizes)

        # Pad if necessary
        if x.size(0) < max_size:
            pad_shape = (max_size - x.size(0),) + x.shape[1:]
            pad = torch.zeros(pad_shape, device=x.device, dtype=x.dtype)
            x_pad = torch.cat([x, pad], dim=0)
        else:
            x_pad = x

        gathered = [torch.zeros_like(x_pad).contiguous() for _ in range(self.world_size)]
        dist.all_gather(gathered, x_pad)
        
        # Trim padding
        parts = [gathered[r][: sizes[r]] for r in range(self.world_size)]
        return torch.cat(parts, dim=0)

    def _compute_clip_retrieval_metrics(self, struct_emb, spec_emb, ks=(1, 5, 10), chunk_size=512):
        """
        Compute bidirectional retrieval metrics for aligned pairs:
        - S2P: structure -> spectrum
        - P2S: spectrum -> structure
        Metrics: R@K and MRR
        """
        if (not torch.isfinite(struct_emb).all()) or (not torch.isfinite(spec_emb).all()):
            return {
                "s2p_r@1": 0.0,
                "s2p_r@5": 0.0,
                "s2p_r@10": 0.0,
                "p2s_r@1": 0.0,
                "p2s_r@5": 0.0,
                "p2s_r@10": 0.0,
                "s2p_mrr": 0.0,
                "p2s_mrr": 0.0,
                "clip_nonfinite": 1.0,
            }

        n = struct_emb.size(0)
        chunk = max(1, int(chunk_size))
        s2p_rank = torch.empty(n, device=struct_emb.device, dtype=torch.float32)
        p2s_rank = torch.empty(n, device=struct_emb.device, dtype=torch.float32)

        # Memory-safe exact ranking in chunks; avoids materializing full N x N logits.
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            bsz = end - start
            local_idx = torch.arange(bsz, device=struct_emb.device)
            global_idx = torch.arange(start, end, device=struct_emb.device)

            # S2P: structure rows vs all spectrum columns
            logits_s2p = self.model.get_logits(struct_emb[start:end], spec_emb)
            pos_s2p = logits_s2p[local_idx, global_idx].unsqueeze(1)
            gt_s2p = (logits_s2p > pos_s2p).sum(dim=1)
            # Conservative tie handling: count ties as ahead (except self match).
            eq_s2p = (logits_s2p == pos_s2p).sum(dim=1) - 1
            s2p_rank[start:end] = (gt_s2p + eq_s2p + 1).float()

            # P2S: spectrum rows vs all structure columns
            logits_p2s = self.model.get_logits(spec_emb[start:end], struct_emb)
            pos_p2s = logits_p2s[local_idx, global_idx].unsqueeze(1)
            gt_p2s = (logits_p2s > pos_p2s).sum(dim=1)
            eq_p2s = (logits_p2s == pos_p2s).sum(dim=1) - 1
            p2s_rank[start:end] = (gt_p2s + eq_p2s + 1).float()

        metrics = {}
        for k in ks:
            metrics[f"s2p_r@{k}"] = (s2p_rank <= k).float().mean().item()
            metrics[f"p2s_r@{k}"] = (p2s_rank <= k).float().mean().item()

        metrics["s2p_mrr"] = (1.0 / s2p_rank.float()).mean().item()
        metrics["p2s_mrr"] = (1.0 / p2s_rank.float()).mean().item()
        return metrics

    def train_epoch(self, epoch):
        train_model = self._train_model()
        train_model.train()
        clip_variant = str(self.config.get('clip', {}).get('variant', 'siglip')).lower()
        model_ref = self.model_ddp.module if self.model_ddp is not None else self.model
        forward_align_cfg = self.config.get('forward_align', {}) if self.mode == 'forward' else {}
        forward_align_enabled = parse_bool(forward_align_cfg.get('enabled', False), default=False)
        forward_align_weight = float(forward_align_cfg.get('weight', 0.0))
        forward_align_target = str(forward_align_cfg.get('target', 'both')).lower()
        if forward_align_target not in ('both', 'struct', 'spec'):
            raise ValueError(
                f"Invalid forward_align.target={forward_align_target}; expected one of: both/struct/spec"
            )
        effective_align_weight = forward_align_weight if forward_align_enabled else 0.0
        
        if self.mode == 'forward':
            if bool(getattr(self.model, 'finetune_backbone', False)):
                # Direct and RAG forward can optionally fine-tune the structure side.
                self.model.structure_encoder.train()
            else:
                self.model.structure_encoder.eval()
            if hasattr(self.model, 'spec_encoder'):
                self.model.spec_encoder.eval()
            if hasattr(self.model, 'struct_proj'):
                if bool(getattr(self.model, 'finetune_structure_proj', False)):
                    self.model.struct_proj.train()
                else:
                    self.model.struct_proj.eval()
            if hasattr(self.model, 'spec_proj'):
                self.model.spec_proj.eval()
        elif self.mode == 'inverse':
            self.model.structure_encoder.train()
            self.model.spec_encoder.eval()
            self.model.struct_proj.eval()
            self.model.spec_proj.eval()
        
        epoch_loss = 0
        count = 0
        pbar = tqdm(self.train_loader, desc=f"Train Ep {epoch} ({self.mode})", disable=not self.is_main_process)
        warned_tail_once = False
        
        for batch_idx, batch in enumerate(pbar, start=1):
            batch = move_to_cuda(batch, self.device)

            is_dict = isinstance(batch, dict)
            is_empty = is_dict and len(batch) == 0
            has_target_local = (
                is_dict
                and isinstance(batch.get('target', None), dict)
                and ('finetune_target' in batch['target'])
            )

            # local_state: 0=valid, 1=empty-tail sentinel, 2=malformed batch
            local_state = 0 if has_target_local else (1 if is_empty else 2)
            state_min = local_state
            state_max = local_state
            if self.distributed and dist.is_initialized():
                st = torch.tensor([local_state], device=self.device, dtype=torch.int32)
                st_min = st.clone()
                st_max = st.clone()
                dist.all_reduce(st_min, op=dist.ReduceOp.MIN)
                dist.all_reduce(st_max, op=dist.ReduceOp.MAX)
                state_min = int(st_min.item())
                state_max = int(st_max.item())

            if state_max >= 2:
                if local_state >= 2:
                    keys = list(batch.keys()) if is_dict else [str(type(batch))]
                    raise RuntimeError(
                        f"[Train] Malformed batch at epoch={epoch}, batch_idx={batch_idx}, rank={self.rank}, keys={keys}"
                    )
                raise RuntimeError(
                    f"[Train] Detected malformed batch on another rank at epoch={epoch}, batch_idx={batch_idx}. "
                    "Check all ranks' data loader outputs."
                )

            if state_min == 1 and state_max == 1:
                # all ranks hit shard-tail empty sentinel
                if self.is_main_process and not warned_tail_once:
                    print(f"[Train] All ranks hit empty shard-tail batch at epoch={epoch}, batch_idx={batch_idx}; stop epoch loop.")
                    warned_tail_once = True
                break

            if state_min == 0 and state_max == 1:
                # some ranks still have a valid final batch while others already reached empty sentinel
                if self.is_main_process and not warned_tail_once:
                    print(
                        f"[Train] Mixed valid/empty shard-tail batch at epoch={epoch}, batch_idx={batch_idx}; "
                        "skip globally once to keep DDP sync."
                    )
                    warned_tail_once = True
                continue

            self.global_step += 1
            curr_lr = self._adjust_learning_rate()
            spec_target = batch['target']['finetune_target']
            
            self.optimizer.zero_grad()
            
            with autocast():
                if self.mode == 'clip':
                    loss = train_model(batch, spec_target, return_loss=True)
                    
                elif self.mode == 'forward':
                    pred_spec = train_model(batch) # [B, 129]
                    forward_aux = None
                    if hasattr(model_ref, 'get_last_forward_aux'):
                        forward_aux = model_ref.get_last_forward_aux()
                    absorber_ids = batch['target'].get('absorber_group_id', None)
                    loss, comp = self._compute_forward_loss(
                        pred_spec,
                        spec_target,
                        absorber_ids=absorber_ids,
                        forward_aux=forward_aux,
                    )
                    # Optional xaslip-aligned latent regularization for RAG forward.
                    if (
                        forward_align_enabled
                        and effective_align_weight > 0.0
                        and isinstance(model_ref, XASForwardRAG)
                    ):
                        pred_emb = model_ref.encode_spectrum_embedding(pred_spec)
                        align_terms = []
                        if forward_align_target in ('both', 'struct'):
                            with torch.no_grad():
                                struct_emb = model_ref.encode_structure_embedding(batch)
                            align_terms.append(1.0 - F.cosine_similarity(pred_emb, struct_emb, dim=-1).mean())
                        if forward_align_target in ('both', 'spec'):
                            with torch.no_grad():
                                tgt_emb = model_ref.encode_spectrum_embedding(spec_target)
                            align_terms.append(1.0 - F.cosine_similarity(pred_emb, tgt_emb, dim=-1).mean())
                        if len(align_terms) > 0:
                            loss_align = torch.stack(align_terms).mean()
                            loss = loss + effective_align_weight * loss_align
                            comp['loss_align'] = loss_align.detach()
                elif self.mode == 'inverse':
                    out = train_model(batch)
                    loss = out['loss']

            # DDP-safe non-finite handling: all ranks must make the same control-flow decision.
            finite_flag = torch.tensor(
                1 if torch.isfinite(loss).item() else 0,
                device=self.device,
                dtype=torch.int32,
            )
            if self.distributed and dist.is_initialized():
                dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
            is_finite_all_ranks = bool(finite_flag.item() == 1)

            if not is_finite_all_ranks:
                if self.mode == 'clip':
                    if self.is_main_process:
                        print(
                            f"[Warning] Non-finite loss detected (global) at step={self.global_step}; "
                            "sanitizing loss for DDP-safe backward."
                        )
                    # IMPORTANT for DDP: after forward, each rank must execute backward once.
                    # If we `continue` here, next iteration may fail with unfinished reduction.
                    loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
                    if not torch.isfinite(loss):
                        # Last-resort graph-connected zero loss to trigger reducer hooks.
                        loss = loss * 0.0
                else:
                    raise FloatingPointError(
                        f"Non-finite loss detected in mode={self.mode} at global_step={self.global_step}"
                    )
            
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.args['grad_clip']))
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.mode == 'clip' and hasattr(self.model, "clamp_logit_scale_"):
                self.model.clamp_logit_scale_()
            
            epoch_loss += loss.item()
            count += 1
            
            if self.global_step % 10 == 0:
                if self.mode == 'forward':
                    scalars = [loss.item(), curr_lr]
                    names = ['loss', 'lr']
                    for k in ['loss_e0', 'loss_shape', 'loss_gain', 'loss_bias', 'loss_rel', 'loss_amp', 'loss_grad', 'loss_peak']:
                        if k in comp:
                            scalars.append(float(comp[k]))
                            names.append(k)
                    if 'loss_shape_norm' in comp:
                        scalars.append(float(comp['loss_shape_norm']))
                        names.append('loss_shape_norm')
                    if 'loss_align' in comp:
                        scalars.append(float(comp['loss_align']))
                        names.append('loss_align')
                    write_scalars(self.writer, scalars, names, self.global_step, tag='train')
                elif self.mode == 'inverse':
                    scalars = [
                        loss.item(),
                        curr_lr,
                        float(out['denoise_loss']),
                        float(out.get('x0_loss', 0.0)),
                        float(out.get('radial_loss', 0.0)),
                    ]
                    names = ['loss', 'lr', 'denoise_loss', 'x0_loss', 'radial_loss']
                    write_scalars(self.writer, scalars, names, self.global_step, tag='train')
                else:
                    write_scalars(self.writer, [loss.item(), curr_lr], ['loss', 'lr'], self.global_step, tag='train')
                    pbar.set_postfix({'loss': f"{loss.item():.4f}"})
                
        if self.distributed and dist.is_initialized():
            loss_cnt = torch.tensor([epoch_loss, float(count)], device=self.device, dtype=torch.float64)
            dist.all_reduce(loss_cnt, op=dist.ReduceOp.SUM)
            epoch_loss = float(loss_cnt[0].item())
            count = int(loss_cnt[1].item())
        return epoch_loss / max(1, count)

    @torch.no_grad()
    def validate(self, epoch, inv_eval_override=None, log_tag: str = 'val'):
        print(f'============ Validate Epoch {epoch} ============')
        self.model.eval()
        val_loss = 0.0
        count = 0
        val_batches_seen = 0
        
        # CLIP Stats
        clip_struct_list = []
        clip_spec_list = []
        # ... (rest of variable initializations unchanged)
        inverse_denoise_sum = 0.0
        inverse_x0_sum = 0.0
        inverse_radial_sum = 0.0
        inverse_sample_mse_sum = 0.0
        inverse_item_count = 0
        inverse_rmsd_exp_sum = 0.0
        inverse_rmsd_exp_cnt = 0
        inverse_rmsd_best_sum = 0.0
        inverse_rmsd_best_cnt = 0
        inverse_rmsd_ot_exp_sum = 0.0
        inverse_rmsd_ot_exp_cnt = 0
        inverse_rmsd_ot_best_sum = 0.0
        inverse_rmsd_ot_best_cnt = 0
        inverse_rdf_l1_exp_sum = 0.0
        inverse_rdf_l1_exp_cnt = 0
        inverse_rdf_l1_best_sum = 0.0
        inverse_rdf_l1_best_cnt = 0
        forward_e0_abs_sum = 0.0
        forward_e0_sq_sum = 0.0
        forward_e0_count = 0
        forward_i_mae_sum = 0.0
        forward_i_mse_sum = 0.0
        forward_i_r2_sum = 0.0
        forward_i_r2_cnt = 0
        forward_i_count = 0
        forward_align_cfg = self.config.get('forward_align', {}) if self.mode == 'forward' else {}
        forward_align_enabled = parse_bool(forward_align_cfg.get('enabled', False), default=False)
        forward_align_target = str(forward_align_cfg.get('target', 'both')).lower()
        if forward_align_target not in ('both', 'struct', 'spec'):
            raise ValueError(
                f"Invalid forward_align.target={forward_align_target}; expected one of: both/struct/spec"
            )
        forward_align_sum = 0.0
        forward_align_cnt = 0
        
        inv_eval_cfg = (
            inv_eval_override
            if (self.mode == 'inverse' and isinstance(inv_eval_override, dict))
            else (self.config.get('inverse_eval', {}) if self.mode == 'inverse' else {})
        )
        inv_enable_sampling = bool(inv_eval_cfg.get('enable_sampling_metrics', True))
        inv_max_batches = int(inv_eval_cfg.get('max_batches', 0)) if self.mode == 'inverse' else 0
        if self.mode == 'inverse':
            if not inv_enable_sampling and self.is_main_process:
                print("[Inverse][Val] Sampling metrics disabled: loss-only validation.")
            if inv_max_batches > 0 and self.is_main_process:
                print(f"[Inverse][Val] Using validation subset: max_batches={inv_max_batches}.")

        warned_val_tail = False
        for batch_idx, batch in enumerate(self.valid_loader, start=1):
            batch = move_to_cuda(batch, self.device)
            if not isinstance(batch, dict):
                raise RuntimeError(
                    f"[Val] Invalid batch type at epoch={epoch}, batch_idx={batch_idx}, rank={self.rank}: {type(batch)}"
                )
            if len(batch) == 0:
                if (self.mode == 'inverse') and self.is_main_process and (not warned_val_tail):
                    print(f"[Val] Empty shard-tail batch at epoch={epoch}, batch_idx={batch_idx}; stop this rank validation loop.")
                    warned_val_tail = True
                break
            if not (
                isinstance(batch.get('target', None), dict)
                and ('finetune_target' in batch['target'])
            ):
                raise RuntimeError(
                    f"[Val] Missing target/finetune_target at epoch={epoch}, batch_idx={batch_idx}, rank={self.rank}, "
                    f"keys={list(batch.keys())}"
                )

            val_batches_seen += 1
            if self.mode == 'inverse' and inv_max_batches > 0 and val_batches_seen > inv_max_batches:
                break

            spec_target = batch['target']['finetune_target']
            
            if self.mode == 'forward':
                pred_spec = self.model(batch)
                forward_aux = self.model.get_last_forward_aux() if hasattr(self.model, 'get_last_forward_aux') else None
                absorber_ids = batch['target'].get('absorber_group_id', None)
                loss, _ = self._compute_forward_loss(
                    pred_spec,
                    spec_target,
                    absorber_ids=absorber_ids,
                    forward_aux=forward_aux,
                )

                pred_e0, pred_i = pred_spec[:, :1], pred_spec[:, 1:]
                tgt_e0, tgt_i = spec_target[:, :1], spec_target[:, 1:]
                pred_e0_ev = self._restore_e0_to_ev(pred_e0, absorber_ids)
                tgt_e0_ev = self._restore_e0_to_ev(tgt_e0, absorber_ids)

                e0_diff = pred_e0_ev - tgt_e0_ev
                forward_e0_abs_sum += torch.abs(e0_diff).sum().item()
                forward_e0_sq_sum += (e0_diff ** 2).sum().item()
                forward_e0_count += pred_e0.numel()

                i_abs = torch.abs(pred_i - tgt_i).mean(dim=1)      # [B]
                i_mse = ((pred_i - tgt_i) ** 2).mean(dim=1)         # [B]
                forward_i_mae_sum += i_abs.sum().item()
                forward_i_mse_sum += i_mse.sum().item()
                forward_i_count += pred_i.size(0)

                i_mean = tgt_i.mean(dim=1, keepdim=True)
                ss_res = ((pred_i - tgt_i) ** 2).sum(dim=1)
                ss_tot = ((tgt_i - i_mean) ** 2).sum(dim=1)
                i_r2 = 1.0 - (ss_res / ss_tot.clamp_min(1e-12))
                valid_r2 = torch.isfinite(i_r2)
                forward_i_r2_sum += i_r2[valid_r2].sum().item()
                forward_i_r2_cnt += int(valid_r2.sum().item())
                if forward_align_enabled and isinstance(self.model, XASForwardRAG):
                    pred_emb = self.model.encode_spectrum_embedding(pred_spec)
                    align_terms = []
                    if forward_align_target in ('both', 'struct'):
                        struct_emb = self.model.encode_structure_embedding(batch)
                        align_terms.append(1.0 - F.cosine_similarity(pred_emb, struct_emb, dim=-1).mean())
                    if forward_align_target in ('both', 'spec'):
                        tgt_emb = self.model.encode_spectrum_embedding(spec_target)
                        align_terms.append(1.0 - F.cosine_similarity(pred_emb, tgt_emb, dim=-1).mean())
                    if len(align_terms) > 0:
                        forward_align_sum += torch.stack(align_terms).mean().item()
                        forward_align_cnt += 1
            elif self.mode == 'inverse':
                out = self.model(batch)
                loss = out['loss']
                inverse_denoise_sum += float(out['denoise_loss'])
                inverse_x0_sum += float(out.get('x0_loss', 0.0))
                inverse_radial_sum += float(out.get('radial_loss', 0.0))

                if not inv_enable_sampling:
                    # Fast loss-only validation (no diffusion sampling).
                    val_loss += float(loss.item())
                    count += 1
                    continue

                gt_coord = batch['net_input']['src_coord'].float()
                atom_types = batch['net_input']['src_tokens'].long()
                mask = (~atom_types.eq(self.model.pad_idx)).float().unsqueeze(-1)
                gt_coord_centered = self._center_coord_with_mask(gt_coord, mask)
                eval_steps = int(inv_eval_cfg.get('sample_steps', 100))
                num_hyp = max(1, int(inv_eval_cfg.get('num_hypotheses', 1)))
                rdf_bins = int(inv_eval_cfg.get('rdf_num_bins', 64))
                rdf_rmax = float(inv_eval_cfg.get('rdf_r_max', 8.0))
                if self.is_main_process and val_batches_seen == 1:
                    print(f"[Inverse][Val] Sampling metrics enabled: steps={eval_steps}, num_hypotheses={num_hyp}, rdf_bins={rdf_bins}.")

                mse_hyp, rmsd_hyp, rmsd_ot_hyp, rdf_hyp = [], [], [], []
                for _ in range(num_hyp):
                    pred_coord = self.model.sample_structure(batch, steps=eval_steps)
                    pred_coord_centered = self._center_coord_with_mask(pred_coord, mask)
                    mse_hyp.append(self._coord_mse_per_item(pred_coord_centered, gt_coord_centered, mask))
                    rmsd_hyp.append(self._kabsch_rmsd_per_item(pred_coord, gt_coord, mask))
                    rmsd_ot_hyp.append(self._kabsch_rmsd_ot_per_item(pred_coord, gt_coord, atom_types, mask))
                    rdf_hyp.append(self._rdf_l1_per_item(pred_coord, gt_coord, mask, num_bins=rdf_bins, r_max=rdf_rmax))

                mse_hyp = torch.stack(mse_hyp, dim=0)   # [S,B]
                rmsd_hyp = torch.stack(rmsd_hyp, dim=0) # [S,B]
                rmsd_ot_hyp = torch.stack(rmsd_ot_hyp, dim=0) # [S,B]
                rdf_hyp = torch.stack(rdf_hyp, dim=0)   # [S,B]

                mse_exp = mse_hyp.mean(dim=0)
                rmsd_exp = rmsd_hyp.mean(dim=0)
                rmsd_ot_exp = rmsd_ot_hyp.mean(dim=0)
                rdf_exp = rdf_hyp.mean(dim=0)

                rmsd_best = rmsd_hyp.min(dim=0).values
                rmsd_ot_best = rmsd_ot_hyp.min(dim=0).values
                rdf_best = rdf_hyp.min(dim=0).values

                finite = torch.isfinite(mse_exp)
                inverse_sample_mse_sum += mse_exp[finite].sum().item()
                inverse_item_count += int(finite.sum().item())

                finite = torch.isfinite(rmsd_exp)
                inverse_rmsd_exp_sum += rmsd_exp[finite].sum().item()
                inverse_rmsd_exp_cnt += int(finite.sum().item())
                finite = torch.isfinite(rmsd_best)
                inverse_rmsd_best_sum += rmsd_best[finite].sum().item()
                inverse_rmsd_best_cnt += int(finite.sum().item())
                finite = torch.isfinite(rmsd_ot_exp)
                inverse_rmsd_ot_exp_sum += rmsd_ot_exp[finite].sum().item()
                inverse_rmsd_ot_exp_cnt += int(finite.sum().item())
                finite = torch.isfinite(rmsd_ot_best)
                inverse_rmsd_ot_best_sum += rmsd_ot_best[finite].sum().item()
                inverse_rmsd_ot_best_cnt += int(finite.sum().item())

                finite = torch.isfinite(rdf_exp)
                inverse_rdf_l1_exp_sum += rdf_exp[finite].sum().item()
                inverse_rdf_l1_exp_cnt += int(finite.sum().item())
                finite = torch.isfinite(rdf_best)
                inverse_rdf_l1_best_sum += rdf_best[finite].sum().item()
                inverse_rdf_l1_best_cnt += int(finite.sum().item())
            
            elif self.mode == 'clip':
                struct_emb, spec_emb = self.model(batch, spec_target)
                loss_out = self.model.get_loss(struct_emb, spec_emb)
                loss = loss_out[0] if isinstance(loss_out, tuple) else loss_out
                clip_struct_list.append(struct_emb.detach().cpu())
                clip_spec_list.append(spec_emb.detach().cpu())
            
            val_loss += float(loss.item())
            count += 1

        if self.distributed and dist.is_initialized() and self.mode == 'inverse':
            # Aggregate inverse validation statistics across shards.
            stats = torch.tensor(
                [
                    val_loss, count,
                    inverse_denoise_sum, inverse_x0_sum, inverse_radial_sum,
                    inverse_sample_mse_sum, inverse_item_count,
                    inverse_rmsd_exp_sum, inverse_rmsd_exp_cnt,
                    inverse_rmsd_best_sum, inverse_rmsd_best_cnt,
                    inverse_rmsd_ot_exp_sum, inverse_rmsd_ot_exp_cnt,
                    inverse_rmsd_ot_best_sum, inverse_rmsd_ot_best_cnt,
                    inverse_rdf_l1_exp_sum, inverse_rdf_l1_exp_cnt,
                    inverse_rdf_l1_best_sum, inverse_rdf_l1_best_cnt,
                ],
                device=self.device,
                dtype=torch.float64,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            (
                val_loss, count,
                inverse_denoise_sum, inverse_x0_sum, inverse_radial_sum,
                inverse_sample_mse_sum, inverse_item_count,
                inverse_rmsd_exp_sum, inverse_rmsd_exp_cnt,
                inverse_rmsd_best_sum, inverse_rmsd_best_cnt,
                inverse_rmsd_ot_exp_sum, inverse_rmsd_ot_exp_cnt,
                inverse_rmsd_ot_best_sum, inverse_rmsd_ot_best_cnt,
                inverse_rdf_l1_exp_sum, inverse_rdf_l1_exp_cnt,
                inverse_rdf_l1_best_sum, inverse_rdf_l1_best_cnt,
            ) = stats.tolist()

        avg_loss = val_loss / max(1, count)
        results = {'loss': avg_loss}
        
        if self.mode == 'forward':
            results['e0_mae'] = forward_e0_abs_sum / max(1, forward_e0_count)
            results['e0_mse'] = forward_e0_sq_sum / max(1, forward_e0_count)
            results['intensity_mae'] = forward_i_mae_sum / max(1, forward_i_count)
            results['intensity_mse'] = forward_i_mse_sum / max(1, forward_i_count)
            results['intensity_r2'] = forward_i_r2_sum / max(1, forward_i_r2_cnt)
            if forward_align_cnt > 0:
                results['align_loss'] = forward_align_sum / max(1, forward_align_cnt)
        elif self.mode == 'inverse':
            results['denoise_loss'] = inverse_denoise_sum / max(1, count)
            results['x0_loss'] = inverse_x0_sum / max(1, count)
            results['radial_loss'] = inverse_radial_sum / max(1, count)
            # When sampling metrics are disabled, avoid logging misleading zeros.
            if inv_enable_sampling:
                results['sample_coord_mse'] = inverse_sample_mse_sum / max(1, inverse_item_count)
                results['rmsd_exp'] = inverse_rmsd_exp_sum / max(1, inverse_rmsd_exp_cnt)
                results['rmsd_best'] = inverse_rmsd_best_sum / max(1, inverse_rmsd_best_cnt)
                results['rmsd_ot_exp'] = inverse_rmsd_ot_exp_sum / max(1, inverse_rmsd_ot_exp_cnt)
                results['rmsd_ot_best'] = inverse_rmsd_ot_best_sum / max(1, inverse_rmsd_ot_best_cnt)
                results['rdf_l1_exp'] = inverse_rdf_l1_exp_sum / max(1, inverse_rdf_l1_exp_cnt)
                results['rdf_l1_best'] = inverse_rdf_l1_best_sum / max(1, inverse_rdf_l1_best_cnt)
            else:
                results['sampling_metrics_skipped'] = 1.0
        
        elif self.mode == 'clip':
            if len(clip_struct_list) > 0:
                struct_all = torch.cat(clip_struct_list, dim=0)
                spec_all = torch.cat(clip_spec_list, dim=0)

                # By default evaluate on full validation set; subset evaluation must be explicitly enabled.
                eval_cfg = self.config.get('clip_eval', {})
                seed = int(eval_cfg.get('seed', 42))
                use_subset = bool(eval_cfg.get('use_subset', False))
                max_samples = int(eval_cfg.get('max_samples', 0)) if use_subset else 0
                metric_chunk_size = int(eval_cfg.get('metric_chunk_size', 512))
                n = struct_all.size(0)
                if use_subset and max_samples > 0 and n > max_samples:
                    g = torch.Generator()
                    g.manual_seed(seed)
                    idx = torch.randperm(n, generator=g)[:max_samples]
                    struct_all = struct_all[idx]
                    spec_all = spec_all[idx]

                struct_all = struct_all.to(self.device)
                spec_all = spec_all.to(self.device)
                retrieval_metrics = self._compute_clip_retrieval_metrics(
                    struct_all,
                    spec_all,
                    ks=(1, 5, 10),
                    chunk_size=metric_chunk_size,
                )
                results.update(retrieval_metrics)
                # Keep backward compatibility with previous logs/checkpoint logic.
                results['acc'] = 0.5 * (results['s2p_r@1'] + results['p2s_r@1'])
                results['clip_score'] = 0.5 * (results['s2p_mrr'] + results['p2s_mrr'])
            else:
                results['acc'] = 0.0

            
        if self.is_main_process:
            print(f"Validation Results: {results}")
        
        # Write Log
        scalars = list(results.values())
        names = list(results.keys())
        write_scalars(self.writer, scalars, names, epoch, tag=log_tag)
        
        return results

    def save_model(self, epoch, metric_val, best_type='best_loss'):
        if not self.is_main_process:
            return
        save_path = os.path.join(self.save_folder, self.exp_name, f"{best_type}.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metric': metric_val
        }, save_path)
        print(f"--> Model Saved: {save_path}")

    def run(self):
        if self.is_main_process:
            print(f"Start training {self.exp_name}...")
            with open(self.log_txt_path, 'a') as f:
                f.write(f"Start: {datetime.now()}\nConfig: {self.config}\n")

        for epoch in range(1, self.max_epochs + 1):
            train_loss = self.train_epoch(epoch)
            if self.distributed and dist.is_initialized():
                dist.barrier()

            # Validation cadence can be overridden from config.
            train_cfg = self.config.get('train', {}) if isinstance(self.config, dict) else {}
            val_every = int(train_cfg.get('validate_every', 5))
            val_after = int(train_cfg.get('validate_after', 100))
            if self.mode == 'inverse':
                # Inverse fast validation starts only after inverse_eval_after epochs
                # and then follows periodic cadence.
                inv_eval_after = int(train_cfg.get('inverse_eval_after', val_after))
                do_validate = (epoch > inv_eval_after) and (epoch % max(1, val_every) == 0)
            else:
                do_validate = (epoch > val_after) or (epoch % max(1, val_every) == 0)
            val_metrics = None
            val_full_metrics = None
            if do_validate:
                # In distributed inverse mode, all ranks should run validation to
                # avoid long barrier waits on non-main ranks (NCCL watchdog timeouts).
                run_validate_this_rank = self.is_main_process
                if self.distributed and self.mode == 'inverse':
                    run_validate_this_rank = True
                val_metrics = self.validate(epoch) if run_validate_this_rank else {'loss': float('inf')}

                # --- 保存逻辑（仅验证轮次） ---
                if self.is_main_process and val_metrics['loss'] < self.best_records['loss']:
                    self.best_records['loss'] = val_metrics['loss']
                    self.save_model(epoch, val_metrics['loss'], best_type='best_loss')

                if self.mode == 'clip':
                    current_score = val_metrics.get('clip_score', val_metrics.get('acc', 0))
                elif self.mode == 'forward':
                    current_score = val_metrics.get('intensity_r2', -999)
                else:
                    inv_cfg = self.config.get('inverse', {}) if isinstance(self.config, dict) else {}
                    select_by = str(inv_cfg.get('select_by', 'loss')).lower()
                    valid_keys = {
                        'loss',
                        'denoise_loss',
                        'x0_loss',
                        'radial_loss',
                        'sample_coord_mse',
                        'rmsd_exp',
                        'rmsd_best',
                        'rmsd_ot_exp',
                        'rmsd_ot_best',
                        'rdf_l1_exp',
                        'rdf_l1_best',
                    }
                    metric_key = select_by if select_by in valid_keys else 'loss'
                    metric_val = val_metrics.get(metric_key, None)
                    if metric_val is None or (isinstance(metric_val, float) and (not np.isfinite(metric_val))):
                        metric_val = val_metrics.get('loss', 1e9)
                    current_score = -float(metric_val)

                if self.mode != 'inverse':
                    if self.is_main_process and current_score > self.best_records['score']:
                        self.best_records['score'] = current_score
                        self.save_model(epoch, current_score, best_type='best_score')
                else:
                    # Inverse: fast-valid selects candidates; optionally run a full-valid re-eval
                    # before confirming best_score (only after a certain epoch).
                    inv_full_eval_cfg = self.config.get('inverse_eval_full', None) if isinstance(self.config, dict) else None
                    full_eval_after = int(self.config.get('train', {}).get('full_eval_after', 100))
                    allow_full_eval = (epoch >= full_eval_after)
                    full_cfg_valid = isinstance(inv_full_eval_cfg, dict)

                    # IMPORTANT: inverse metrics don't have a key named "best_score".
                    # We compare real validation metrics selected by inverse.select_by.
                    metric_key_inv = select_by if select_by in valid_keys else 'loss'
                    metric_val_inv = val_metrics.get(metric_key_inv, None)
                    if metric_val_inv is None or (isinstance(metric_val_inv, float) and (not np.isfinite(metric_val_inv))):
                        metric_val_inv = val_metrics.get('loss', 1e9)
                    metric_val_inv = float(metric_val_inv)
                    prev_best_inv = float(self.best_records.get('inverse_metric_best', float('inf')))
                    candidate_better = (metric_val_inv < prev_best_inv)

                    # Fast-valid maintains its own best threshold and is used to decide
                    # whether a full-valid re-check should be triggered.
                    if self.is_main_process and candidate_better:
                        self.best_records['inverse_metric_best'] = metric_val_inv
                        self.best_records['inverse_metric_key'] = metric_key_inv
                    
                    if self.distributed and dist.is_initialized():
                        flag = torch.tensor(
                            [1 if (self.is_main_process and full_cfg_valid and candidate_better and allow_full_eval) else 0],
                            device=self.device,
                            dtype=torch.int64,
                        )
                        dist.broadcast(flag, src=0)
                        do_full_eval = bool(flag.item())
                    else:
                        do_full_eval = bool(full_cfg_valid and candidate_better and allow_full_eval)

                    if do_full_eval:
                        full_metrics = self.validate(epoch, inv_eval_override=inv_full_eval_cfg, log_tag='val_full')
                        val_full_metrics = full_metrics
                        metric_key = select_by if select_by in valid_keys else 'loss'
                        metric_val_full = full_metrics.get(metric_key, None)
                        
                        if metric_val_full is None or (isinstance(metric_val_full, float) and (not np.isfinite(metric_val_full))):
                            metric_val_full = full_metrics.get('loss', 1e9)
                        metric_val_full = float(metric_val_full)
                        full_score = -float(metric_val_full)
                        
                        if self.is_main_process:
                            if metric_val_full < self.best_records['inverse_metric_full_best']:
                                self.best_records['inverse_metric_full_best'] = metric_val_full
                                if full_score > self.best_records['score']:
                                    self.best_records['score'] = full_score
                                    self.save_model(epoch, full_score, best_type='best_score')
                    else:
                        # Before full_eval_after, or if inverse_eval_full is not provided,
                        # fast-valid remains the source of truth for best_score.
                        if self.is_main_process and candidate_better:
                            self.best_records['score'] = current_score
                            self.save_model(epoch, current_score, best_type='best_score')

            if self.is_main_process:
                if val_metrics is None:
                    log_str = f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Val: SKIPPED\n"
                else:
                    log_str = f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Val: {json.dumps(val_metrics)}\n"
                with open(self.log_txt_path, 'a') as f:
                    f.write(log_str)
                    if val_full_metrics is not None:
                        f.write(f"Epoch {epoch} | Val(full): {json.dumps(val_full_metrics)}\n")

            if self.distributed and dist.is_initialized():
                dist.barrier()
        
        if self.writer is not None:
            self.writer.close()
        if self.is_main_process:
            print("Training Finished.")