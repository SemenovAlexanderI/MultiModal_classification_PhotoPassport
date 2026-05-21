# train_multimodal.py
import os
import time
import json
import numpy as np
import random
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from multimodal_dataset import MultiModalDataset
from multimodal_model import MultiModalModel

# ---------------- Params ----------------
OCR_JSON = "ocr_cache.jsonl"
EMB_FILE = "text_embeddings.npy"
DATA_ROOT = "dataset/dataset"
IMG_SIZE = 512
BATCH = 8
EPOCHS = 10
LR = 2e-4
NUM_CLASSES = 24
SEED = 42
OUT_CM = "confusion_matrix.png"
OUT_REPORT = "classification_report.txt"
NUM_OWRKERS_TEST = 0

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def plot_and_save_confusion_matrix(cm, class_names, out_path=OUT_CM, normalize=False):
    if normalize:
        cm_plot = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)
    else:
        cm_plot = cm
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(cm_plot, interpolation='nearest', cmap='Blues')
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion matrix" + (" (normalized)" if normalize else "")
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fmt = ".2f" if normalize else "d"
    # annotate
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            txt = f"{val:.2f}" if normalize else f"{int(val)}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if cm_plot[i, j] > cm_plot.max()/2 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def main():

    # ---------- Device ----------
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print("Device:", device)

    # ---------- Repro ----------
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # ---------- Transforms ----------
    train_tf = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.1)], p=0.5),
        T.RandomRotation(5, fill=255),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    eval_tf = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # ---------- Read labels and splits ----------
    with open(OCR_JSON, "r", encoding="utf-8") as f:
        records = [json.loads(l) for l in f if l.strip()]

    labels = np.array([int(r["label"]) for r in records])
    indices = np.arange(len(labels))

    # 1) train (70%) and temp (30%)
    train_idx, temp_idx = train_test_split(indices, test_size=0.30, stratify=labels, random_state=SEED)

    # 2)  temp = val (20%) and test (10%) 
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.33, stratify=labels[temp_idx], random_state=SEED)

    print(f"Splits: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # ---------- Datasets ----------
    train_ds = MultiModalDataset(OCR_JSON, EMB_FILE, indices=train_idx, transform=train_tf, resize=IMG_SIZE)
    val_ds   = MultiModalDataset(OCR_JSON, EMB_FILE, indices=val_idx,   transform=eval_tf, resize=IMG_SIZE)
    test_ds  = MultiModalDataset(OCR_JSON, EMB_FILE, indices=test_idx,  transform=eval_tf, resize=IMG_SIZE)

    # ---------- DataLoaders ----------
    num_workers = min(8, os.cpu_count() or 4)
    pin_memory = (device.type == "cuda")

    g = torch.Generator()
    g.manual_seed(SEED)

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, 
                            num_workers=num_workers, pin_memory=pin_memory,
                                persistent_workers=(num_workers>0), worker_init_fn=seed_worker, generator=g)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory,
                                persistent_workers=(num_workers>0), worker_init_fn=seed_worker, generator=g)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False,
                            num_workers=NUM_OWRKERS_TEST, pin_memory=False)

    # ---------- Model ----------
    model = MultiModalModel(num_classes=NUM_CLASSES, img_backbone="efficientnet_b0", txt_dim=384).to(device)

    # ---------- CUDA ----------
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        model = model.to(memory_format=torch.channels_last)

    # ---------- Loss, optimizer,scheduler ----------
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # ---------- AMP setup ----------
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp) if use_amp else None

    def autocast_ctx():
        if device.type == "cuda":
            return torch.amp.autocast(device_type="cuda")
        elif device.type == "mps":
            return torch.autocast("mps", dtype=torch.float16)
        else:
            from contextlib import nullcontext
            return nullcontext()

    # ---------- Training loop ----------
    best_val = 0.0
    for epoch in range(1, EPOCHS+1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        for imgs, txt_embs, labels, _ in train_loader:
            # ---------- move to device ----------
            if device.type == "cuda":
                imgs = imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            else:
                imgs = imgs.to(device, non_blocking=True)
            
            txt_embs = txt_embs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast_ctx():
                logits = model(imgs, txt_embs)
                loss = criterion(logits, labels)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            # ---------- Loss and pred ----------
            running_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1).detach().cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.detach().cpu().numpy().tolist())
        
        epoch_loss = running_loss / len(train_loader.dataset)
        train_acc = accuracy_score(all_labels, all_preds)
        train_f1 = f1_score(all_labels, all_preds, average="macro")
        scheduler.step()

        # ---------- Validation ----------
        model.eval()
        v_preds = []
        v_labels = []
        v_loss = 0.0
        with torch.no_grad():
            for imgs, txt_embs, labels, _ in val_loader:
                if device.type == "cuda":
                    imgs = imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
                else:
                    imgs = imgs.to(device, non_blocking=True)
                txt_embs = txt_embs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with autocast_ctx():
                    logits = model(imgs, txt_embs)
                    loss = criterion(logits, labels)

                v_loss += loss.item() * imgs.size(0)
                v_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
                v_labels.extend(labels.cpu().numpy().tolist())

        val_loss = v_loss / len(val_loader.dataset)
        val_acc = accuracy_score(v_labels, v_preds)
        val_f1 = f1_score(v_labels, v_preds, average="macro")
        epoch_time = time.time() - t0

        print(f"Epoch {epoch}/{EPOCHS} | time={epoch_time:.1f}s | train_loss={epoch_loss:.4f} train_acc={train_acc:.3f} train_f1={train_f1:.3f} | val_loss={val_loss:.4f} val_acc={val_acc:.3f} val_f1={val_f1:.3f}")

    # ---------- save best ----------
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), "mm_best_state.pth")
            print("Saved best model (val_acc={:.4f})".format(best_val))
    
        torch.save(model.state_dict(), "mm_last_state.pth")
        print("Saved last model (val_acc={:.4f})".format(val_acc))

    # ---------- test ----------
    model.load_state_dict(torch.load("mm_best_state.pth", map_location=device))
    model.eval()
    t_preds = []; t_labels = [] ; inference_times=[]
    with torch.no_grad():
        for imgs, txt_embs, labels, _ in test_loader:
            if device.type == "cuda":
                imgs = imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            else:
                imgs = imgs.to(device, non_blocking=True)
            txt_embs = txt_embs.to(device, non_blocking=True)
            start = time.time()
            logits = model(imgs, txt_embs)
            end = time.time()
            inference_times.append((end - start) / imgs.size(0))
            t_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            t_labels.extend(labels.cpu().numpy().tolist())

    # drop ram
    del train_loader, val_loader, test_loader, train_ds, val_ds, test_ds
    if device.type == "cuda":
        torch.cuda.empty_cache()

    import gc; gc.collect()

    cm = confusion_matrix(t_labels, t_preds, labels=list(range(NUM_CLASSES)))
    test_acc = accuracy_score(t_labels, t_preds)
    test_f1 = f1_score(t_labels, t_preds, average="macro")

    # class names 
    if os.path.isdir(DATA_ROOT):
        try:
            base = ImageFolder(DATA_ROOT)
            class_names = base.classes
        except Exception:
            class_names = [str(i) for i in range(NUM_CLASSES)]
    else:
        class_names = [str(i) for i in range(NUM_CLASSES)]

    print(f"Test: acc={test_acc:.4f}, f1_macro={test_f1:.4f}")
    print(f"Среднее время инференса: {np.mean(inference_times)*1000:.2f} ms/изображение")

    plot_and_save_confusion_matrix(cm, class_names, out_path=OUT_CM, normalize=False)
    with open(OUT_REPORT, "w", encoding="utf-8") as fo:
        fo.write(classification_report(t_labels, t_preds, target_names=class_names, digits=4))
    print(f"Saved confusion matrix -> {OUT_CM}, report -> {OUT_REPORT}")

if __name__ == "__main__":
    try:
        from multiprocessing import freeze_support
        freeze_support()
    except Exception:
        pass
    main()