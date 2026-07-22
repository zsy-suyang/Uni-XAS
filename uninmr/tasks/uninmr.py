import logging
import os
import torch
import numpy as np
from functools import lru_cache

from unicore.data import (
    Dictionary,
    NestedDictionaryDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    EpochShuffleDataset,
    TokenizeDataset,
    RightPadDataset2D,
    LMDBDataset,
)
from uninmr.data import (
    KeyDataset,
    ToTorchDataset,
    DistanceDataset,
    EdgeTypeDataset,
    RightPadDataset2D0,
    NormalizeDataset,
)
from unicore.tasks import UnicoreTask, register_task

logger = logging.getLogger(__name__)

_ELEMENT_TO_ATOMIC_NUMBER = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27,
    "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36,
    "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42, "Tc": 43, "Ru": 44, "Rh": 45,
    "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50, "Sb": 51, "Te": 52, "I": 53, "Xe": 54,
}


class AbsorberGroupDataset:
    """
    Map absorber element symbol (e.g., 'Fe') to stable integer group id (atomic number).
    This avoids brittle token-position-based grouping in contrastive training.
    """
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        symbol = str(self.dataset[idx])
        return np.int64(_ELEMENT_TO_ATOMIC_NUMBER.get(symbol, 0))


class LMDBKeyDataset:
    """
    Expose the underlying LMDB key instead of the dataset cursor position.

    Unicore's LMDBDataset indexes samples by cursor order, while many downstream
    utilities expect `sample_idx` to be the actual LMDB key used for random
    access and metadata lookup.
    """

    def __init__(self, dataset):
        self.dataset = dataset
        if not hasattr(dataset, "_keys"):
            raise TypeError("LMDBKeyDataset expects a dataset with '_keys'.")

    def __len__(self):
        return len(self.dataset)

    @lru_cache(maxsize=16384)
    def __getitem__(self, idx):
        raw_key = self.dataset._keys[int(idx)]
        if isinstance(raw_key, bytes):
            raw_key = raw_key.decode("ascii")
        try:
            return np.int64(int(raw_key))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"LMDB key must be integer-like, got: {raw_key!r}") from exc

@register_task("uninmr")
class UniNMRTask(UnicoreTask):

    @staticmethod
    def add_args(parser):
        """仅保留必要的路径和维度参数"""
        parser.add_argument("data", help="path to data directory")
        parser.add_argument("--dict-name", default="dict.txt")
        parser.add_argument("--max-seq-len", type=int, default=512)
        parser.add_argument("--max-atoms", type=int, default=512)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--required-batch-size-multiple", type=int, default=1)

    def __init__(self, args, dictionary):
        super().__init__(args)
        self.dictionary = dictionary
        self.seed = args.seed
        self.mask_idx = dictionary.add_symbol("[MASK]", is_special=True)

    @classmethod
    def setup_task(cls, args, **kwargs):
        dict_path = os.path.join(args.data, args.dict_name)
        if not os.path.exists(dict_path):
            raise FileNotFoundError(f"Dictionary not found: {dict_path}")
        
        dictionary = Dictionary.load(dict_path)
        logger.info("Dictionary loaded: {} types".format(len(dictionary)))
        return cls(args, dictionary)

    def _resolve_lmdb_path(self, split: str) -> str:
        """Prefer paths.{split}_lmdb from config; fallback to {data_dir}/{split}.lmdb."""
        override = getattr(self.args, f"{split}_lmdb", None)
        if override is not None and str(override).strip():
            path = os.path.abspath(str(override).strip())
            if os.path.isfile(path):
                return path
        return os.path.join(self.args.data, split + ".lmdb")

    def load_dataset(self, split, **kwargs):
        """
        核心加载逻辑：LMDB -> Token/Coord -> NestedDataset
        """
        print(f"Loading dataset split: {split}")
        data_path = self._resolve_lmdb_path(split)
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")

        # 1. 加载原始 LMDB (返回字典 {'atoms': ..., 'coordinates': ...})
        dataset = LMDBDataset(data_path)

        # 2. 处理 Atoms (Tokenize + Bos/Eos)
        # 直接从原始 dataset 取 "atoms"
        src_dataset = KeyDataset(dataset, "atoms")
        src_dataset = TokenizeDataset(src_dataset, self.dictionary, max_seq_len=self.args.max_seq_len)
        src_dataset = PrependTokenDataset(src_dataset, self.dictionary.bos())
        src_dataset = AppendTokenDataset(src_dataset, self.dictionary.eos())

        # 3. 处理 Coordinates
        # [关键修正] 先对 dataset 进行归一化包装 (NormalizeDataset 期望输入是字典)
        # 它会返回一个新的 dataset，__getitem__ 依然返回字典，但其中的 coordinates 已经被归一化了
        dataset_norm = NormalizeDataset(dataset, "coordinates")
        
        # [关键修正] 然后再从归一化后的 dataset 中提取 "coordinates" 键
        coord_dataset = KeyDataset(dataset_norm, "coordinates")
        
        # 后续处理保持不变 (转 Tensor -> 加 Pad)
        coord_dataset = ToTorchDataset(coord_dataset, 'float32')
        coord_dataset = PrependTokenDataset(coord_dataset, 0.0)
        coord_dataset = AppendTokenDataset(coord_dataset, 0.0)

        # 4. 处理 Distance & EdgeType
        # Distance 需要归一化后的坐标
        distance_dataset = DistanceDataset(coord_dataset)
        edge_type_dataset = EdgeTypeDataset(src_dataset, len(self.dictionary))

        # 5. 处理 Target (Spectrum)
        # Target 从原始 dataset 取即可
        tgt_dataset = KeyDataset(dataset, "atoms_target")
        tgt_dataset = ToTorchDataset(tgt_dataset, 'float32')
        absorber_group_dataset = KeyDataset(dataset, "absorbing_atom_type")
        absorber_group_dataset = AbsorberGroupDataset(absorber_group_dataset)
        absorber_group_dataset = ToTorchDataset(absorber_group_dataset, 'int64')
        sample_idx_dataset = LMDBKeyDataset(dataset)
        sample_idx_dataset = ToTorchDataset(sample_idx_dataset, 'int64')

        # 6. 组合成 NestedDataset
        net_input = {
            "src_tokens": RightPadDataset(src_dataset, pad_idx=self.dictionary.pad()),
            "src_coord": RightPadDataset2D0(coord_dataset, pad_idx=0),
            "src_distance": RightPadDataset2D(distance_dataset, pad_idx=0),
            "src_edge_type": RightPadDataset2D(edge_type_dataset, pad_idx=0),
        }
        
        target = {
            "finetune_target": tgt_dataset,
            "absorber_group_id": absorber_group_dataset,
            "sample_idx": sample_idx_dataset,
        }

        dataset = NestedDictionaryDataset(
            {
                "net_input": net_input,
                "target": target,
            }
        )

        if split == 'train':
            dataset = EpochShuffleDataset(dataset, len(dataset), self.args.seed)
            
        self.datasets[split] = dataset
        print(f"Loaded {len(dataset)} samples for {split}.")

    def build_model(self, args):
        from unicore import models
        model = models.build_model(args, self)
        return model