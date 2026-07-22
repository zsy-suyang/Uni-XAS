import argparse
import yaml
import os
import random
import torch
import numpy as np
import sys
import torch.distributed as dist

from models.structure_encoder import SPTStructureEncoder
from training.train import UnifiedTrainer
from utils.dataloader import UniNMRDataLoaderWrapper

GLOBAL_BASE_SEED = 42


def init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
    return distributed, rank, local_rank, world_size


def cleanup_distributed(distributed):
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def set_global_seed(seed, rank=0, deterministic=False):
    """Set process-local global RNG seeds for reproducible training."""
    s = int(seed) + int(rank)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(s)
        torch.cuda.manual_seed_all(s)

    # Deterministic mode is optional because it may reduce throughput.
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
    else:
        # Keep default backend behavior when deterministic mode is disabled.
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/spt_rc2.yml')
    parser.add_argument('--mode', type=str, default=None)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    if args.mode: config['mode'] = args.mode
    distributed, rank, local_rank, world_size = init_distributed()

    # Global policy: force all experiments to use base seed 42.
    if 'train' not in config or not isinstance(config['train'], dict):
        config['train'] = {}
    config['train']['seed'] = GLOBAL_BASE_SEED
    if 'clip_eval' in config and isinstance(config['clip_eval'], dict):
        config['clip_eval']['seed'] = GLOBAL_BASE_SEED

    seed = GLOBAL_BASE_SEED
    deterministic = bool(config.get('train', {}).get('deterministic', False))
    set_global_seed(seed, rank=rank, deterministic=deterministic)
    if rank == 0:
        print(
            f"Global seed policy: forced base={seed} for all experiments, "
            f"rank0_seed={seed}, "
            f"deterministic={deterministic}"
        )

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    
    if rank == 0:
        print(f"Initializing Structure Encoder... (distributed={distributed}, world_size={world_size})")
    struct_enc = SPTStructureEncoder(config)
    task = struct_enc.task 

    if rank == 0:
        print("Loading Datasets via UniNMR Task...")
    task.load_dataset('train', combine=False)
    task.load_dataset('valid', combine=False)

    if rank == 0:
        print("Wrapping DataLoaders...")
    
    train_loader = UniNMRDataLoaderWrapper(
        task=task,
        split='train',
        batch_size=config['train']['batch_size'],
        seed=config['train']['seed'],
        num_workers=config['train']['num_workers'],
        num_shards=world_size if distributed else 1,
        shard_id=rank if distributed else 0,
    )

    # Distributed validation policy:
    # - inverse mode: all ranks validate on sharded valid set (avoid long idle barrier waits)
    # - other modes: keep previous behavior (rank0 full valid set)
    validate_all_ranks = bool(distributed and config.get('mode') == 'inverse')
    if validate_all_ranks:
        valid_num_shards = world_size
        valid_shard_id = rank
    else:
        valid_num_shards = 1 if rank == 0 else (world_size if distributed else 1)
        valid_shard_id = 0 if rank == 0 else (rank if distributed else 0)
    if rank == 0 and distributed:
        print(f"[Main] Distributed validation all-ranks={validate_all_ranks}, valid_num_shards={valid_num_shards}")

    valid_loader = UniNMRDataLoaderWrapper(
        task=task,
        split='valid',
        batch_size=config['train']['batch_size'],
        seed=config['train']['seed'],
        num_workers=config['train']['num_workers'],
        num_shards=valid_num_shards,
        shard_id=valid_shard_id,
    )

    trainer = UnifiedTrainer(
        config,
        device,
        train_loader,
        valid_loader,
        struct_enc_instance=struct_enc,
        distributed=distributed,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
    )
    try:
        trainer.run()
    finally:
        cleanup_distributed(distributed)

if __name__ == '__main__':
    main()

