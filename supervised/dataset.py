import os 
import h5py
import torch
from torch.utils.data import Dataset

class MahjongTensorDataset(Dataset):
    def __init__(self, folder):

        self.files = sorted([
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.endswith('.h5')
        ])

        self.index_map = []
        self.datasets = []
        self.length = 0

        for path in self.files:
            f = h5py.File(path, 'r')
            n = len(f[list(f.keys())[0]])
            self.datasets.append(f)
            self.index_map.append((f, n))
            self.length += n

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        import torch
        cur = 0
        for f, count in self.index_map:
            if idx < cur + count:
                local_idx = idx - cur
                sample = {k: torch.tensor(f[k][local_idx]) for k in f.keys()}
                if 'value' in sample:
                    return sample['observation'].to(torch.float32), sample['action_mask'].to(torch.float32), \
                        sample['value'].to(torch.float32), sample['action'].to(torch.long), sample['done'].to(torch.bool)
                else:
                    return sample['observation'].to(torch.float32), sample['action_mask'].to(torch.float32), \
                        0, sample['action'].to(torch.long), 0
            cur += count
        raise IndexError

    def __del__(self):
        for f, _ in self.index_map:
            f.close()
