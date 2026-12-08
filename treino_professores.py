
"""
Esse código é um espelho do código de treinamento do aluno, mas para treinamento dos professores com 
base nos datasets PKU-MMD e NTU-FI


"""

import torch
import torch.nn as nn
import torch.utils.data as Data
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import LambdaLR
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
import copy
import math
import pandas as pd
from dataclasses import dataclass
import matplotlib.pyplot as plt
import glob
import scipy.io as sio
import os
import cv2
from collections import Counter


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    num_classes: int = 51

    # Input shapes (without batch dim)
    wifi_shape: tuple = (342, 200)          # (channels, time)
    rfid_shape: tuple = (23, 148)           # (channels, time)
    mmwave_shape: tuple = (17, 256, 128)    # (time, range, doppler)
    video_shape: tuple = (30, 212, 256)     # (time, height, width) Working with grayscale

    # Patch sizes
    wifi_patch: int = 20                    # along time  -> 10 tokens
    rfid_patch: int = 4                     # along time  -> 37 tokens
    mmwave_patch: tuple = (2, 64, 32)       # (time, range, doppler) -> 9*8*4 = 288 tokens
    video_patch: tuple = (5, 53, 64)        # 6 x 8 x 8 = 384 tokens

    # Transformer
    dim: int = 128
    heads: int = 4
    depth_self: int =  6                  # per-modality self-attention layers
    depth_cross: int = 4                    # cross-modal layers
    mlp_ratio: float = 4.0
    dropout: float = 0.1




# ------------------------------------------------------------------
# Datasets
# ------------------------------------------------------------------

# Essa classe foi criada com ajuda de IA para carregar dados convertidos em formato .npy
# Verifique o codigo no arquivo video_conversion.py
class PKUDepthDataset(Dataset):
    def __init__(
        self,
        cache_dir,
        selected,                # original PKU-MMD label IDs to use, e.g. [1, 6, 11, 13, 32, 33]
        videos=None,             # list of video names to include (use for train/test split)
        clip_len=None,           # frames per sample; None = use all cached frames
        train=False,             # True: random temporal crop / flip, False: center crop, no flip
        flip=False,              # random horizontal flip when train=True
        normalize=True,          # True: clip to depth_max and scale to [0, 1]; False: raw mm as float
        depth_max=4500.0,        # depth values (mm) are clipped to this before scaling
    ):
        self.clip_len = clip_len
        self.train = train
        self.flip = flip
        self.normalize = normalize
        self.depth_max = depth_max

        df = pd.read_csv(os.path.join(cache_dir, "index_depth.csv"))
        if selected is None:
            selected = sorted(df["orig_label"].unique().tolist())
        df = df[df["orig_label"].isin(selected)]
        if videos is not None:
            df = df[df["video"].isin(videos)]
        df = df.reset_index(drop=True)

        self.label_map = {old: new for new, old in enumerate(sorted(selected))}
        self.inv_label_map = {v: k for k, v in self.label_map.items()}
        self.num_classes = len(self.label_map)

        self.paths = df["path"].tolist()
        self.labels = [self.label_map[int(l)] for l in df["orig_label"]]
        self.videos = df["video"].tolist()

    def __len__(self):
        return len(self.labels)

    def _temporal_slice(self, total):
        if self.clip_len is None or self.clip_len >= total:
            return slice(None)
        if self.train:
            start = np.random.randint(0, total - self.clip_len + 1)
        else:
            start = (total - self.clip_len) // 2
        return slice(start, start + self.clip_len)

    def __getitem__(self, i):
        arr = np.load(self.paths[i], mmap_mode="r")            # [T, H, W] uint16
        arr = np.ascontiguousarray(arr[self._temporal_slice(arr.shape[0])])

        if self.train and self.flip and np.random.rand() < 0.5:
            arr = arr[:, :, ::-1].copy()

        x = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)   # [1, T, H, W]
        if self.normalize:
            x = x.clamp_(0, self.depth_max).div_(self.depth_max)
        return x, self.labels[i]


def split_by_video(cache_dir, selected, test_fraction=0.2, seed=42):
    """Split video names into train/test lists so segments from one video never cross the split."""
    df = pd.read_csv(os.path.join(cache_dir, "index_depth.csv"))
    if selected is None:
        selected = sorted(df["orig_label"].unique().tolist())
    df = df[df["orig_label"].isin(selected)]
    videos = sorted(df["video"].unique())
    rng = np.random.RandomState(seed)
    rng.shuffle(videos)
    n_test = max(1, int(len(videos) * test_fraction))
    return videos[n_test:], videos[:n_test]


"""
Essa classe foi retirada diretamente do código do repositorio
WiFi-CSI-Benchmark - https://github.com/xyanchen/wifi-csi-sensing-benchmark
E alterado para considerar datasets de treinamento ou nao
"""
class CSI_Dataset(Data.Dataset):
    """CSI dataset."""

    def __init__(self, root_dir, train=True, modal='CSIamp', transform=None, few_shot=False, k=5, single_trace=True):
        """
        Args:
            root_dir (string): Directory with all the images.
            modal (CSIamp/CSIphase): CSI data modal
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.root_dir = root_dir
        self.modal=modal
        self.transform = transform
        if train:
            self.data_list = glob.glob(root_dir+'/train_amp/*/*.mat')
            self.folder = glob.glob(root_dir+'/train_amp/*/')
        else:
            self.data_list = glob.glob(root_dir+'/test_amp/*/*.mat')
            self.folder = glob.glob(root_dir+'/test_amp/*/')
        self.category = {self.folder[i].split('/')[-2]:i for i in range(len(self.folder))}

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        sample_dir = self.data_list[idx]
        y = self.category[sample_dir.split('/')[-2]]
        x = sio.loadmat(sample_dir)[self.modal]
        
        # normalize
        x = (x - 42.3199)/4.9802
        
        # sampling: 2000 -> 200 The classic sampling is 500Hz but we want compatibility with XRF55
        x = x[:,::10]
        x = x.reshape(3, 114, 200)
        
        if self.transform:
            x = self.transform(x)
        
        x = torch.FloatTensor(x)

        return x,y



# ------------------------------------------------
# Modelos
# -----------------------------------------------

class PatchEmbed1D(nn.Module):
    """[B, C, T] -> [B, N, dim]. Channels are mixed inside each time patch."""

    def __init__(self, in_ch, length, patch, dim):
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv1d(in_ch, dim, kernel_size=patch, stride=patch)
        self.n_tokens = math.ceil(length / patch)

    def forward(self, x):
        pad = (-x.shape[-1]) % self.patch
        if pad:
            x = F.pad(x, (0, pad))
        return self.proj(x).transpose(1, 2)


class PatchEmbed3D(nn.Module):
    """[B, T, R, D] -> [B, N, dim]. Treated as a 1-channel 3D volume."""

    def __init__(self, shape, patch, dim):
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv3d(1, dim, kernel_size=patch, stride=patch)
        self.n_tokens = math.prod(math.ceil(s / p) for s, p in zip(shape, patch))

    def forward(self, x):
        pt, pr, pd = self.patch
        T, R, D = x.shape[1:]
        # F.pad pads the last dim first: (D_l, D_r, R_l, R_r, T_l, T_r)
        pads = (0, (-D) % pd, 0, (-R) % pr, 0, (-T) % pt)
        if any(pads):
            x = F.pad(x, pads)
        x = self.proj(x.unsqueeze(1))              # [B, dim, T', R', D']
        return x.flatten(2).transpose(1, 2)        # [B, N, dim]


class ModalityEncoder(nn.Module):
    def __init__(self, patch_embed, dim, depth, heads, mlp_ratio, dropout):
        super().__init__()
        self.patch_embed = patch_embed
        n = patch_embed.n_tokens
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
 
    def forward(self, x):
        tok = self.patch_embed(x)
        cls = self.cls_token.expand(tok.shape[0], -1, -1)
        tok = torch.cat([cls, tok], dim=1) + self.pos_embed
        return self.norm(self.encoder(self.drop(tok)))   # [B, 1+N, dim]
 

class SingleModalTransformerVideo(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        enc = lambda pe: ModalityEncoder(pe, d, cfg.depth_self, cfg.heads, cfg.mlp_ratio, cfg.dropout)
        self.encoders = nn.ModuleDict({
            "video": enc(PatchEmbed3D(cfg.video_shape, cfg.video_patch, d)),
        })
        names = list(self.encoders.keys())
        #self.fusion = CrossModalFusion(names, d, cfg.depth_cross, cfg.heads, cfg.mlp_ratio, cfg.dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(d * len(names)),
            nn.Linear(d * len(names), d), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(d, cfg.num_classes),
        )

    def forward(self, video):
        inputs = {"video": video}
        feats = {m: self.encoders[m](inputs[m]) for m in self.encoders}   # self-attention per modality                                     # cross-attention between modalities
        cls = torch.cat([feats[m][:, 0] for m in self.encoders], dim=-1)   # CLS token of each modality
        return self.head(cls)


class SingleModalTransformerWifi(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        enc = lambda pe: ModalityEncoder(pe, d, cfg.depth_self, cfg.heads, cfg.mlp_ratio, cfg.dropout)
        self.encoders = nn.ModuleDict({
            "wifi": enc(PatchEmbed1D(cfg.wifi_shape[0], cfg.wifi_shape[1], cfg.wifi_patch, d))
        })
        names = list(self.encoders.keys())
        #self.fusion = CrossModalFusion(names, d, cfg.depth_cross, cfg.heads, cfg.mlp_ratio, cfg.dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(d * len(names)),
            nn.Linear(d * len(names), d), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(d, cfg.num_classes),
        )

    def forward(self, wifi):
        inputs = {"wifi": wifi}
        feats = {m: self.encoders[m](inputs[m]) for m in self.encoders}   # self-attention per modality
        cls = torch.cat([feats[m][:, 0] for m in self.encoders], dim=-1)   # CLS token of each modality
        return self.head(cls)


# --------------------------------------------------------------------------- #
# Optimizer / scheduler / early stopping
# --------------------------------------------------------------------------- #
def build_optimizer(model, lr=1e-4, weight_decay=0.05):
    """AdamW; no weight decay on biases, norms, CLS and positional embeddings."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "cls_token" in name or "pos_embed" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.999),
    )


def warmup_cosine_scheduler(optimizer, warmup_steps, total_steps, min_lr_ratio=0.01):
    """Linear warmup then cosine decay to min_lr_ratio * base_lr. Call .step() every batch."""
    def lr_lambda(step):
        if step < warmup_steps:
            # lr = step* const + initial_ lr
            return (step + 1) / max(1, warmup_steps)
        
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return LambdaLR(optimizer, lr_lambda)


class EarlyStopping:
    """Stops when the monitored value (lower is better) hasn't improved for `patience` epochs."""

    def __init__(self, patience=10, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best = float("inf")
        self.counter = 0
        self.best_state = None
        self.should_stop = False

    def step(self, value, model):
        if value < self.best - self.min_delta:
            self.best = value
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            self.should_stop = self.counter >= self.patience
        return self.should_stop


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

"""
Funcao para adaptar dados
"""

def unpack_ntu(batch, device):
    wifi, label = batch
    B = wifi.shape[0]
    A = wifi.shape[1]
    C = wifi.shape[2]
    T = wifi.shape[3]
    wifi = torch.reshape(wifi, (B, A*C, T))
    return (wifi.float().to(device, non_blocking=True),
            label.long().view(-1).to(device, non_blocking=True))



def unpack_pku(batch, device):
    video, label = batch
    video = torch.squeeze(video, dim=1)
    return (video.float().to(device, non_blocking=True),
            label.long().view(-1).to(device, non_blocking=True))


"""
Funcao para avaliar modelo
"""

def evaluate_ntu(model, loader, criterion, device, use_amp=False):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for batch in loader:
        wifi, y = unpack_ntu(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(wifi)       
        loss = criterion(logits.float(), y)
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return total_loss / n, correct / n

def evaluate_pku(model, loader, criterion, device, use_amp=False):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for batch in loader:
        video, y = unpack_pku(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(video)       
        loss = criterion(logits.float(), y)
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return total_loss / n, correct / n


def fit_ntu(model, train_loader, val_loader, epochs=100, lr=3e-4, weight_decay=0.05,
        warmup_epochs=5, patience=10, grad_clip=1.0, use_amp=False, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, lr, weight_decay)
    steps_per_epoch = len(train_loader)
    scheduler = warmup_cosine_scheduler(optimizer, warmup_epochs * steps_per_epoch, epochs * steps_per_epoch)
    stopper = EarlyStopping(patience=patience)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, correct, n = 0.0, 0, 0
        for batch in train_loader:
            wifi, y = unpack_ntu(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(wifi)
            loss = criterion(logits.float(), y)
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()

            run_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)

        tr_loss, tr_acc = run_loss / n, correct / n
        va_loss, va_acc = evaluate_ntu(model, val_loader, criterion, device, use_amp)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, lr=optimizer.param_groups[0]["lr"]))
        print(f"epoch {epoch:03d} | lr {optimizer.param_groups[0]['lr']:.2e} | "
              f"train {tr_loss:.4f}/{tr_acc:.3f} | val {va_loss:.4f}/{va_acc:.3f}")

        if stopper.step(va_loss, model):
            print(f"Early stopping at epoch {epoch} (best val loss {stopper.best:.4f})")
            break

    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
    return 

def fit_pku(model, train_loader, val_loader, epochs=100, lr=3e-4, weight_decay=0.05,
        warmup_epochs=5, patience=10, grad_clip=1.0, use_amp=False, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, lr, weight_decay)
    steps_per_epoch = len(train_loader)
    scheduler = warmup_cosine_scheduler(optimizer, warmup_epochs * steps_per_epoch, epochs * steps_per_epoch)
    stopper = EarlyStopping(patience=patience)
    history = []
    size = len(train_loader)
    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, correct, n = 0.0, 0, 0
        for i, batch in enumerate(train_loader):
            video, y = unpack_pku(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(video)
            loss = criterion(logits.float(), y)
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()

            run_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)

        tr_loss, tr_acc = run_loss / n, correct / n
        va_loss, va_acc = evaluate_pku(model, val_loader, criterion, device, use_amp)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, lr=optimizer.param_groups[0]["lr"]))
        print(f"epoch {epoch:03d} | lr {optimizer.param_groups[0]['lr']:.2e} | "
              f"train {tr_loss:.4f}/{tr_acc:.3f} | val {va_loss:.4f}/{va_acc:.3f}")

        if stopper.step(va_loss, model):
            print(f"Early stopping at epoch {epoch} (best val loss {stopper.best:.4f})")
            break

    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
    return history


def save_results(config, history):
    print("Configuration Saved")

def plot_history(history, save_path=None):
    epochs     = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss   = [h["val_loss"] for h in history]
    train_acc  = [h["train_acc"] for h in history]
    val_acc    = [h["val_acc"] for h in history]
    lr         = [h["lr"] for h in history]
  

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1) Loss
    axes[0].plot(epochs, train_loss, label="train")
    axes[0].plot(epochs, val_loss, label="val")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()

    # Accuracy
    axes[1].plot(epochs, train_acc, label="train")
    axes[1].plot(epochs, val_acc, label="val")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend()

    # Learning rate
    axes[2].plot(epochs, lr)
    axes[2].set(title="Learning rate", xlabel="Epoch", ylabel="LR")

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


if __name__ == "__main__":

    # TODO: Descomente o professor a ser treinado

    # ---------------------------------------------
    # Treino NTU-Fi
    # ---------------------------------------------

    cfg = Config(num_classes=6)

    # TODO: Colocar aqui o root do dataset
    train_ds = CSI_Dataset(root_dir="/path/to/Dataset/NTU-Fi_HAR")
    test_ds = CSI_Dataset(root_dir="/path/to/Dataset/NTU-Fi_HAR", train=False)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4)
    model = SingleModalTransformerWifi(cfg)

    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        
    history = fit_ntu(model, train_loader, test_loader, epochs=100, warmup_epochs=10, patience=4)

    plot_history(history, save_path=f"ntu_wifi_1dev_1sec_{cfg.dim}_{cfg.depth_self}_{cfg.heads}.png")

    torch.save(model.state_dict(), f"ntu_wifi_1dev_1sec_{cfg.dim}_{cfg.depth_self}_{cfg.heads}.pth")


    # ---------------------------------------------
    # Treino PKU-MMD
    # ---------------------------------------------
    
    CACHE = "/home/alex/pmu/npy"        # LOCAL ONDE FORAM SALVOS OS ARQUIVOS .npy
    SELECTED = [1, 6, 11, 13, 32, 33, 38]

    train_videos, test_videos = split_by_video(CACHE, selected=SELECTED)

    train_set = PKUDepthDataset(CACHE, selected=SELECTED, videos=train_videos,
                                clip_len=30, train=True, flip=False)
    test_set = PKUDepthDataset(CACHE, selected=SELECTED, videos=test_videos,
                                clip_len=30, train=False)

    print("train/test:", len(train_set), len(test_set))
    print("train class counts:", Counter(train_set.labels))
    print("test class counts:", Counter(test_set.labels))

    train_loader = DataLoader(train_set, batch_size=4, shuffle=True, num_workers=8,
                        pin_memory=True, persistent_workers=True, prefetch_factor=4)

    test_loader = DataLoader(test_set, batch_size=4, shuffle=True, num_workers=8,
                        pin_memory=True, persistent_workers=True, prefetch_factor=4)

    model = SingleModalTransformerVideo(cfg)

    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        
    history = fit_pku(model, train_loader, test_loader, epochs=300, warmup_epochs=10, patience=10)

    plot_history(history, save_path=f"pmu_depth_{cfg.dim}_{cfg.depth_self}_{cfg.heads}.png")

    torch.save(model.state_dict(), f"pmu_depth_{cfg.dim}_{cfg.depth_self}_{cfg.heads}.pth") 