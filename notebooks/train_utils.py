import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, datasets
from PIL import Image
import warnings
import copy


def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_transforms():
    train_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=180),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    eval_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    return train_tfm, eval_tfm


def build_train_loaders(data_dir, batch_size=32, val_split=0.15, seed=42):
    train_tfm, _ = get_transforms()
    ds = datasets.ImageFolder(data_dir, transform=train_tfm)
    n = len(ds)
    idxs = np.random.RandomState(seed).permutation(n)
    split = int(n * (1 - val_split))
    g = torch.Generator().manual_seed(seed)
    return (DataLoader(Subset(ds, idxs[:split]), batch_size, shuffle=True, num_workers=0, generator=g),
            DataLoader(Subset(ds, idxs[split:]), batch_size, shuffle=False, num_workers=0))


def build_eval_loader(data_dir, batch_size=32):
    _, eval_tfm = get_transforms()
    ds = datasets.ImageFolder(data_dir, transform=eval_tfm)
    return DataLoader(ds, batch_size, shuffle=False, num_workers=0)


def compute_metrics(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    n = cm.shape[0]
    per_class = {}
    for i in range(n):
        tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i, :].sum() - cm[i, i]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        per_class[class_names[i]] = {'precision': p, 'recall': r, 'f1': f1, 'support': int(cm[i, :].sum())}
    total_support = int(cm.sum())
    metrics = {
        'accuracy': cm.trace() / total_support,
        'precision': np.mean([v['precision'] for v in per_class.values()]),
        'recall':    np.mean([v['recall'] for v in per_class.values()]),
        'f1_macro':  np.mean([v['f1'] for v in per_class.values()]),
        'f1_weighted': np.average([v['f1'] for v in per_class.values()],
                                   weights=[v['support'] for v in per_class.values()])}
    return metrics, per_class, cm


def freeze_backbone(model, model_name, freeze=True):
    if model_name in ('simple_cnn', 'densenet121'):
        return
    for p in model.parameters():
        p.requires_grad_(not freeze)


def get_param_groups(model, model_name, lr, backbone_lr_scale=0.1):
    if model_name in ('simple_cnn', 'densenet121'):
        return [{'params': model.parameters(), 'lr': lr}]
    classifier_params = []
    backbone_params = []
    if hasattr(model, 'fc'):
        classifier_params = list(model.fc.parameters())
        backbone_params = [p for p in model.parameters() if not any(p is c for c in classifier_params)]
    elif hasattr(model, 'classifier'):
        classifier_params = list(model.classifier.parameters())
        backbone_params = [p for p in model.parameters() if not any(p is c for c in classifier_params)]
    return [{'params': backbone_params, 'lr': lr * backbone_lr_scale},
            {'params': classifier_params, 'lr': lr}]


def run_epoch(model, loader, criterion, optimizer, device, mode='train'):
    is_train = mode == 'train'
    model.train() if is_train else model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if is_train:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if is_train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    return total_loss / len(loader.dataset), np.array(all_preds), np.array(all_labels)


def train_model(model, model_name, train_loader, val_loader, lr=1e-3, epochs=10,
                device='cuda', patience=5, verbose=True, seed=42):
    set_seed(seed)
    criterion = nn.CrossEntropyLoss()
    params = get_param_groups(model, model_name, lr)
    optimizer = torch.optim.AdamW(params)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_acc, best_epoch, best_state = 0, 0, None
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    stall = 0
    for ep in range(1, epochs + 1):
        tr_loss, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, 'train')
        val_loss, preds, labels = run_epoch(model, val_loader, criterion, optimizer, device, 'eval')
        val_acc = (preds == labels).mean()
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        scheduler.step()
        if val_acc > best_acc:
            best_acc, best_epoch, best_state = val_acc, ep, copy.deepcopy(model.state_dict())
            stall = 0
        else:
            stall += 1
        if verbose:
            print(f'Epoch {ep:2d}/{epochs}  train_loss={tr_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  best={best_acc:.4f}')
        if stall >= patience:
            if verbose:
                print(f'Early stopping at epoch {ep}')
            break
    model.load_state_dict(best_state)
    return model, best_acc, best_epoch, history


def evaluate_checkpoint(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            probs = F.softmax(logits, dim=1)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(y.numpy())
            all_probs.append(probs.cpu())
    return np.array(all_preds), np.array(all_labels), torch.cat(all_probs).numpy()


def get_gradcam_layer(model, model_name):
    name = model_name.lower()
    if name == 'simple_cnn':
        return model.block4.main[0]
    if name == 'resnet18':
        return model.layer4[-1].conv2
    if name == 'mobilenet_v3_small':
        return model.features[-1]
    if name == 'efficientnet_b0':
        return model.features[-1]
    if name == 'densenet121':
        return model.stage3[0]
    return None


def tta_predict(model, loader, device, num_aug=5):
    """Test-time augmentation: average predictions over random transforms."""
    aug = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05))])
    model.eval()
    all_probs = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            probs = []
            for _ in range(num_aug):
                x_aug = aug(x)
                logits = model(x_aug)
                probs.append(F.softmax(logits, dim=1))
            probs.append(F.softmax(model(x), dim=1))
            all_probs.append(torch.stack(probs).mean(0).cpu())
    return torch.cat(all_probs).numpy()
