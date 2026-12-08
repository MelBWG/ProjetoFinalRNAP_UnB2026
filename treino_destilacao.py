import os
import argparse

import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as Data
from torch.optim.lr_scheduler import LambdaLR
import torch.nn.functional as F
from torch.autograd import Variable
import cv2
import matplotlib
import math
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import copy

from dataclasses import dataclass


# TODO: Importar arquivos do repositorio oficial do mmfi (para replicar)

from mmfi_lib.mmfi import make_dataset, make_dataloader
from mmfi_lib.evaluate import calulate_error


# ------------------------------------------------------------------------------------
# Separacao de atividades
VALID_LABELS = ['A02', 'A03', 'A04', 'A05', 'A13', 'A14', 'A17', 'A18', 'A19', 'A20', 'A21', 'A22', 'A23', 'A27']

# Config

@dataclass
class Config:
    num_classes: int = 27

    # Input shapes (without batch dim)
    wifi_shape: tuple = (342, 200)          # (channels, time)
    video_shape: tuple = (30, 212, 256)     # (frame, height, width)

    # Patch sizes
    wifi_patch: int = 20                    # along time  -> 10 tokens
    video_patch: tuple = (5, 53, 64)        # 6 x 8 x 8 = 384 tokens

    # Transformer
    dim: int = 128
    heads: int = 4
    depth_self: int =  6                   # self-attention layers
    depth_cross: int = 2                    # cross-modal layers
    mlp_ratio: float = 4.0                  # Esse aqui determina a expansao do FFN dos blocos transformer
    dropout: float = 0.1



# ------------------------------------------------------------------------------------

# Model Classes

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


class CrossAttnBlock(nn.Module):
    """Queries from one modality, keys/values from the other modalities."""

    def __init__(self, dim, heads, mlp_ratio, dropout):
        super().__init__()
        self.nq = nn.LayerNorm(dim)
        self.nkv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(dropout),
        )

    def forward(self, x, kv):
        kv = self.nkv(kv)
        x = x + self.attn(self.nq(x), kv, kv, need_weights=False)[0]
        return x + self.ffn(self.n2(x))


class CrossModalFusion(nn.Module):
    def __init__(self, names, dim, depth, heads, mlp_ratio, dropout):
        super().__init__()
        self.names = list(names)
        self.layers = nn.ModuleList([
            nn.ModuleDict({m: CrossAttnBlock(dim, heads, mlp_ratio, dropout) for m in self.names})
            for _ in range(depth)
        ])

    def forward(self, feats):
        for layer in self.layers:
            # all modalities are updated in parallel from the previous layer's outputs
            feats = {
                m: layer[m](feats[m], torch.cat([feats[o] for o in self.names if o != m], dim=1))
                for m in self.names
            }
        return feats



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
        return self.head(cls), feats["wifi"]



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
        return self.head(cls), feats["video"]


class MultiModalTransformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        enc = lambda pe: ModalityEncoder(pe, d, cfg.depth_self, cfg.heads, cfg.mlp_ratio, cfg.dropout)
        self.encoders = nn.ModuleDict({
            "wifi": enc(PatchEmbed1D(cfg.wifi_shape[0], cfg.wifi_shape[1], cfg.wifi_patch, d)),
            "video": enc(PatchEmbed3D(cfg.video_shape, cfg.video_patch, d))
        })
        names = list(self.encoders.keys())
        self.fusion = CrossModalFusion(names, d, cfg.depth_cross, cfg.heads, cfg.mlp_ratio, cfg.dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(d * len(names)),
            nn.Linear(d * len(names), d), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(d, cfg.num_classes),
        )
 
    def forward(self, wifi, video):
        inputs = {"wifi": wifi, "video": video}
        feats = {m: self.encoders[m](inputs[m]) for m in self.encoders}   # self-attention per modality
        feats = self.fusion(feats)                                         # cross-attention between modalities
        cls = torch.cat([feats[m][:, 0] for m in self.encoders], dim=-1)   # CLS token of each modality
        return self.head(cls)


class FusionTransformer(nn.Module):
    def __init__(self, cfg:Config, names):
        super().__init__()
        d= cfg.dim
        self.names = names
        self.fusion = CrossModalFusion(names, d, cfg.depth_cross, cfg.heads, cfg.mlp_ratio, cfg.dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(d * len(names)),
            nn.Linear(d * len(names), d), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(d, cfg.num_classes),
        )
    
    def forward(self,  wifi, video):
        inputs = {"wifi": wifi, "video": video}
        feats = self.fusion(inputs)                                         # cross-attention between modalities
        cls = torch.cat([feats[m][:, 0] for m in self.names], dim=-1)   # CLS token of each modality
        return self.head(cls)


# ------------------------------------------------------------------------------------

# LR Functions


def build_optimizer(layers, lr=3e-4, weight_decay=0.05):
    """AdamW; no weight decay on biases, norms, CLS and positional embeddings."""
    decay, no_decay = [], []
    groups, seen = [], set()
    for lname, module in layers.items():
        decay, no_decay = [], []
        for name, p in module.named_parameters():
            if not p.requires_grad or id(p) in seen:   # skip frozen / shared params
                continue
            seen.add(id(p))
            if p.ndim < 2 or "cls_token" in name or "pos_embed" in name:
                no_decay.append(p)
            else:
                decay.append(p)

       
        if decay:
            groups.append({"params": decay, "weight_decay": weight_decay,
                           "lr": lr, "name": f"{lname}.decay"})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0,
                           "lr":lr, "name": f"{lname}.no_decay"})

    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))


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
        wifi, video, fusion = model
        if value < self.best - self.min_delta:
            self.best = value
            self.counter = 0
            self.wifi_best_state = copy.deepcopy(wifi.state_dict())
            self.video_best_state = copy.deepcopy(video.state_dict())
            self.fusion_best_state = copy.deepcopy(fusion.state_dict())
        else:
            self.counter += 1
            self.should_stop = self.counter >= self.patience
        return self.should_stop



def unpack(batch, device):
    """ Function that gets from the frame only the relevant info."""
    wifi = batch["input_wifi-csi"]    # Already a tensor (batch, 297, 3, 114, 10)
    depth = batch["input_depth"]
    label = batch["action"]
    for i in range(len(label)):
        label[i] = VALID_LABELS.index(label[i])

    label = torch.tensor(label)
    #print(label.shape)
    wifi = torch.permute(wifi, (0, 4, 2, 3, 1))   # -> (Batch, 10, 3, 114, 297)
    wifi = wifi[:, 0, :, :, :]
    #print(wifi.shape)

    B = wifi.shape[0]
    A = wifi.shape[1] # antennas
    S = wifi.shape[2] # Subcarriers
    T = wifi.shape[3] # Time 

    wifi = wifi.reshape(B, A * S, T)   # -> (B, 342, 297)
    wifi = wifi[:, :, :200]                    # -> Required for compatibility with other models
    depth = depth[:,:30,:,:]

    depth = (depth-depth.mean())/depth.std()

    return (wifi.float().to(device, non_blocking=True),
            depth.float().to(device, non_blocking=True),
            label.long().view(-1).to(device, non_blocking=True))



# ------------------------------------------------------------------------------------

# Training, Evaluation



@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp=False):
    wifi_enc, video_enc, fusion = model
    wifi_enc.eval()
    video_enc.eval()
    fusion.eval()
    total_loss, correct, n = 0.0, 0, 0
    for batch in loader:
        wifi, video, y = unpack(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            _, encoded_wifi = wifi_enc(wifi)
            _, encoded_video = video_enc(video)
            logits = fusion(encoded_wifi, encoded_video)
        loss = criterion(logits.float(), y)
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return total_loss / n, correct / n


def fit(model, train_loader, val_loader, epochs=100, lr=3e-4, weight_decay=0.05,
        warmup_epochs=5, patience=10, grad_clip=1.0, use_amp=False, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, lr, weight_decay)
    steps_per_epoch = len(train_loader)
    scheduler = warmup_cosine_scheduler(optimizer, warmup_epochs * steps_per_epoch, epochs * steps_per_epoch)
    stopper = EarlyStopping(patience=patience)
    history = []
    tamanho = len(train_loader)
    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, correct, n = 0.0, 0, 0
        for batch in train_loader:
            wifi, video, y = unpack(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(wifi, video)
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
        va_loss, va_acc = evaluate(model, val_loader, criterion, device, use_amp)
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
    wifi_loss = [h["wifi_loss"] for h in history]
    video_loss = [h["video_loss"] for h in history]
  

    fig, axes = plt.subplots(2, 3, figsize=(36, 10))

    # 1) Loss
    axes[0,0].plot(epochs, train_loss, label="train")
    axes[0,0].plot(epochs, val_loss, label="val")
    axes[0,0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axes[0,0].legend()

    # Accuracy
    axes[0,1].plot(epochs, train_acc, label="train")
    axes[0,1].plot(epochs, val_acc, label="val")
    axes[0,1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0,1].legend()

    # Learning rate
    axes[0,2].plot(epochs, lr)
    axes[0,2].set(title="Learning rate", xlabel="Epoch", ylabel="LR")

    # Wifi Encoder loss
    axes[1,0].plot(epochs, wifi_loss)
    axes[1,0].set(title="Wifi Encoder loss", xlabel="Epoch", ylabel="Loss")

    # Video Encoder loss
    axes[1,1].plot(epochs, video_loss)
    axes[1,1].set(title="Video Encoder loss", xlabel="Epoch", ylabel="Loss")

    axes[1,2].axis("off")

    for ax in axes.flat:
        ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def kd_fit(train_loader, val_loader, epochs=100, lr=3e-4, weight_decay=0.05,
        warmup_epochs=5, patience=10, grad_clip=1.0, use_amp=False, device=None, kd_factor=0.2):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    

    config_fusion = Config(num_classes=14, depth_cross=2, dim=128, heads=4)
    fusion = FusionTransformer(config_fusion, names=["wifi", "video"])
    fusion.to(device)
    config_encoder_wifi = Config(num_classes=6, depth_self=1, heads=4)
    config_encoder_video = Config(num_classes=7, depth_self=1, heads=4)
    video_encoder = SingleModalTransformerVideo(config_encoder_video)
    wifi_encoder = SingleModalTransformerWifi(config_encoder_wifi)
    video_encoder.to(device)
    wifi_encoder.to(device)

    # Load teacher models
    teacher_config_wifi = Config(num_classes=6, depth_self=6)
    teacher_config_video = Config(num_classes=7, depth_self=6)
    teacher_wifi = SingleModalTransformerWifi(teacher_config_wifi)
    teacher_video = SingleModalTransformerVideo(teacher_config_video)
    wifi_state_dict = torch.load("/home/alex/LARAH/MMFi Dataset/ntu_wifi_1dev_1sec_128_6_4.pth", weights_only=True)
    depth_state_dict = torch.load("/home/alex/LARAH/MMFi Dataset/pmu_depth_128_6_4.pth", weights_only=True)
    teacher_wifi.load_state_dict(wifi_state_dict)
    teacher_video.load_state_dict(depth_state_dict)
    teacher_video.to(device)
    teacher_wifi.to(device)

    teacher_wifi.eval()
    teacher_video.eval()

    # This criterion is for the fusion block
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer({"fusion":fusion, "encoder1":video_encoder, "encoder2":wifi_encoder}, lr, weight_decay)
    steps_per_epoch = len(train_loader)
    scheduler = warmup_cosine_scheduler(optimizer, warmup_epochs * steps_per_epoch, epochs * steps_per_epoch)
    stopper = EarlyStopping(patience=patience)
    history = []

    for epoch in range(1, epochs + 1):
        wifi_encoder.train()
        video_encoder.train()
        fusion.train()
        run_fusion_loss, run_wifi_loss, run_video_loss, correct, n = 0.0, 0.0, 0.0, 0, 0
        for batch in train_loader:
            wifi, video, y = unpack(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                
                # Features
                _, encoded_video = video_encoder(video)
                _, encoded_wifi = wifi_encoder(wifi)

                encoded_wifi_grad = encoded_wifi.detach().requires_grad_()
                encoded_video_grad = encoded_video.detach().requires_grad_()

                _, video_teacher_logits = teacher_video(video)
                _, wifi_teacher_logits = teacher_wifi(wifi)

                # Input for fusion block
                fusion_logits = fusion(encoded_wifi_grad, encoded_video_grad)


            # Backwards fusion loss
            loss_fusion = criterion(fusion_logits.float(), y)
            loss_fusion.backward()

            # Calcula gradientes apenas
            encoded_wifi.backward(encoded_wifi_grad.grad, retain_graph=True)
            encoded_video.backward(encoded_video_grad.grad, retain_graph=True)

            # Only the encoders
            wifi_kd_loss = kd_factor * F.mse_loss(encoded_wifi, wifi_teacher_logits.detach())
            wifi_kd_loss.backward()

            video_kd_loss = kd_factor * F.mse_loss(encoded_video, video_teacher_logits.detach())
            video_kd_loss.backward()
            

            if grad_clip:
                nn.utils.clip_grad_norm_(fusion.parameters(), grad_clip)
                nn.utils.clip_grad_norm_(wifi_encoder.parameters(), grad_clip)
                nn.utils.clip_grad_norm_(video_encoder.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()

            run_fusion_loss += loss_fusion.item() * y.size(0)
            run_video_loss += video_kd_loss.item() * y.size(0)
            run_wifi_loss += wifi_kd_loss.item() * y.size(0)
            # Correct is only the class at the end
            correct += (fusion_logits.argmax(1) == y).sum().item()
            n += y.size(0)

        tr_loss, tr_acc = run_fusion_loss / n, correct / n

        wifi_encoder_loss = run_wifi_loss / n
        video_encoder_loss = run_video_loss / n

        va_loss, va_acc = evaluate((wifi_encoder, video_encoder, fusion), val_loader, criterion, device, use_amp)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, lr=optimizer.param_groups[0]["lr"],
                            wifi_loss=wifi_encoder_loss, video_loss=video_encoder_loss))
        print(f"epoch {epoch:03d} | lr {optimizer.param_groups[0]['lr']:.2e} | "
              f"train {tr_loss:.4f}/{tr_acc:.3f} | val {va_loss:.4f}/{va_acc:.3f} | "
              f"wifi_loss: {wifi_encoder_loss} | video_loss: {video_encoder_loss}")

        if stopper.step(va_loss, (wifi_encoder, video_encoder, fusion)):
            print(f"Early stopping at epoch {epoch} (best val loss {stopper.best:.4f})")
            break

    if stopper.best_state is not None:
        wifi_encoder.load_state_dict(stopper.wifi_best_state)
        video_encoder.load_state_dict(stopper.video_best_state)
        fusion.load_state_dict(stopper.fusion_best_state)
    return history, wifi_encoder, video_encoder, fusion


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Code implementation with MMFi dataset and library")
    parser.add_argument("dataset_root", type=str, help="Root of Dataset")
    parser.add_argument("config_file", type=str, help="Configuration YAML file")
    args = parser.parse_args()

    dataset_root = args.dataset_root
    with open(args.config_file, 'r') as fd:
        config = yaml.load(fd, Loader=yaml.FullLoader)

    train_dataset, val_dataset = make_dataset(dataset_root, config)
    print(len(train_dataset))

    
    rng_generator = torch.manual_seed(config['init_rand_seed'])
    train_loader = make_dataloader(train_dataset, is_training=True, generator=rng_generator, **config['train_loader'])
    test_loader = make_dataloader(val_dataset, is_training=False, generator=rng_generator, **config['validation_loader'])

    
    history, wifi_encoder, video_encoder, fusion_block = kd_fit(train_loader, test_loader, epochs=200, warmup_epochs=10, patience=50, kd_factor=0.6)

    plot_history(history, save_path=f"mmfi_multimodal_{128}_{1}_{2}_{4}_Test_kd04_no_reg.png")

    torch.save(wifi_encoder.state_dict(), f"mmfi_kdRes04_no_reg_wifiEncoder_{128}_{1}_{4}.pth")
    torch.save(video_encoder.state_dict(), f"mmfi_kdRes04_no_reg_videoEncoder_{128}_{1}_{4}.pth")
    torch.save(fusion_block.state_dict(), f"mmfi_kdRes04_no_reg_fusionBlock_{128}_{1}_{4}.pth")

