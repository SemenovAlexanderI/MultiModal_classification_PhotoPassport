# multimodal_dataset.py 
import os
import json
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ---------- MultiModalDataset ----------
class MultiModalDataset(Dataset):
    def __init__(self, ocr_jsonl: str, emb_file: str, indices=None, transform=None, resize: int = 512, normalize=True):
        self.records = []
        with open(ocr_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    self.records.append(obj)
                except Exception:
                    continue

        # embeddings
        self.embeddings = np.load(emb_file)
        assert len(self.records) == self.embeddings.shape[0], \
            f"Length mismatch: JSONL={len(self.records)} vs EMB={self.embeddings.shape[0]}"

        # индексы
        if indices is None:
            self.indices = np.arange(len(self.records))
        else:
            self.indices = np.asarray(indices, dtype=np.int64)

        # transforms 
        if transform is None:
            tf = [T.Resize((resize, resize)),
                   T.ToTensor()]
            if normalize:
                tf.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
            self.transform = T.Compose(tf)
        else:
            self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        worker_info = torch.utils.data.get_worker_info()
        pid = os.getpid()

        try:
            real_idx = int(self.indices[idx])
            r = self.records[real_idx]
            img = Image.open(r["path"]).convert("RGB")
            img = self.transform(img)
            # npy - tensor.float32
            text_emb = torch.from_numpy(self.embeddings[real_idx].astype(np.float32))
            label = int(r["label"])
            return img, text_emb, label, r.get("path", "")
        except Exception as e:
            print(f"[GETITEM][ERR] pid={pid} idx={idx} error={e}")
        raise