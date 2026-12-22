import lmdb
import pickle
import torch
import numpy as np
from torch.utils.data import Dataset

try:
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader as PyGDataLoader
except ImportError:
    Data = None
    PyGDataLoader = None

try:
    from rdkit.Chem import GetPeriodicTable
except ImportError:
    GetPeriodicTable = None

class XASDataset(Dataset):
    def __init__(self, lmdb_path, transform=None):
        super(XASDataset, self).__init__()
        if Data is None or GetPeriodicTable is None:
            raise ImportError(
                "XASDataset requires optional dependencies 'torch_geometric' and 'rdkit'. "
                "Training/evaluation with UniNMRDataLoaderWrapper does not require them."
            )
        self.env = lmdb.open(
            lmdb_path,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with self.env.begin(write=False) as txn:
            self.length = self.env.stat()['entries']
            self.keys = [str(i).encode('ascii') for i in range(self.length)]
        
        self.transform = transform
        self.ptable = GetPeriodicTable()

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with self.env.begin(write=False) as txn:
            byte_data = txn.get(self.keys[idx])
            sample = pickle.loads(byte_data)

        atoms_symbols = sample['atoms'] 
        coordinates = sample['coordinates']
        
        atomic_numbers = [self.ptable.GetAtomicNumber(sym) for sym in atoms_symbols]
        z = torch.tensor(atomic_numbers, dtype=torch.long)
        pos = torch.tensor(coordinates, dtype=torch.float)

        spectrum = torch.tensor(sample['atoms_target'], dtype=torch.float)

        data = Data(
            x=z, 
            pos=pos, 
            y=spectrum.unsqueeze(0), # (1, 129)
        )

        if self.transform:
            data = self.transform(data)

        return data

def get_dataloader(lmdb_path, batch_size=32, shuffle=True, num_workers=4):
    if PyGDataLoader is None:
        raise ImportError("get_dataloader requires optional dependency 'torch_geometric'.")
    dataset = XASDataset(lmdb_path)
    return PyGDataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers,
        pin_memory=True
    )

class UniNMRDataLoaderWrapper:
    def __init__(self, task, split, batch_size, seed, num_workers, num_shards=1, shard_id=0):
        self.task = task
        self.split = split
        self.batch_size = batch_size
        self.seed = seed
        self.num_workers = num_workers
        self.num_shards = max(1, int(num_shards))
        self.shard_id = int(shard_id)
        self.dataset = task.datasets[split]
        self.epoch = 1  # 记录当前 epoch，用于 shuffle 种子

    def __len__(self):
        # 估算长度 (Unicore 的 dataset 长度 / batch_size)
        base = len(self.dataset) // self.batch_size
        return max(1, base // self.num_shards) if self.num_shards > 1 else base

    def __iter__(self):
        # 每次循环开始时，重新向 Task 请求一个新的迭代器
        # shuffle=True 仅在训练集生效
        is_train = (self.split == 'train')
        
        batch_iterator = self.task.get_batch_iterator(
            dataset=self.dataset,
            batch_size=self.batch_size,
            ignore_invalid_inputs=True,
            required_batch_size_multiple=1,
            seed=self.seed,
            num_workers=self.num_workers,
            num_shards=self.num_shards,
            shard_id=self.shard_id,
            # epoch=self.epoch # 如果 Unicore 版本支持，传入 epoch 可以改变每轮的随机种子
        ).next_epoch_itr(shuffle=is_train)
        
        self.epoch += 1
        return iter(batch_iterator)

if __name__ == "__main__":
    lmdb_file = "./datasets/local_structure_by_dis_5/train.lmdb"
    loader = get_dataloader(lmdb_file, batch_size=4)
    for batch in loader:
        print("Batch Data:", batch)
        print("Batch y shape:", batch.y.shape)
        break