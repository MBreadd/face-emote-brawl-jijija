import json, random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

RAIZ = Path("data/faces")
EXCLUIR = {"sesion2", "sesion_amigo"}   # NO se usan para entrenar ni validar
CLASES = ["enojado", "feliz", "neutral", "sorprendido", "triste"]
IMG = 96
EPOCAS = 30
BATCH = 32
LR = 1e-3
PACIENCIA = 7      # si val no mejora en 7 épocas seguidas, se detiene
GAP = 5            # fotos descartadas entre train y val (evita casi-duplicados)

torch.manual_seed(42)
random.seed(42)


def listar_fotos():
    train, val = [], []
    for sesion in sorted(RAIZ.glob("sesion*")):
        if sesion.name in EXCLUIR:
            continue
        for idx, clase in enumerate(CLASES):
            fotos = sorted((sesion / clase).glob("*.jpg"))   # orden = orden de captura
            corte = int(len(fotos) * 0.8)
            train += [(f, idx) for f in fotos[:max(corte - GAP, 0)]]
            val += [(f, idx) for f in fotos[corte:]]
    return train, val


class Caras(Dataset):
    def __init__(self, items, tf):
        self.imgs = [Image.open(p).convert("RGB") for p, _ in items]
        self.y = [y for _, y in items]
        self.tf = tf

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.tf(self.imgs[i]), self.y[i]


class CNNPropia(nn.Module):
    def __init__(self, n_clases):
        super().__init__()

        def bloque(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(
            bloque(3, 32), bloque(32, 64), bloque(64, 128), bloque(128, 256))
        self.clasificador = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.4), nn.Linear(256, n_clases))

    def forward(self, x):
        return self.clasificador(self.features(x))


def pasar_epoca(modelo, loader, criterio, opt=None):
    entrenando = opt is not None
    modelo.train(entrenando)
    perdida, aciertos, total = 0.0, 0, 0
    with torch.set_grad_enabled(entrenando):
        for x, y in loader:
            salida = modelo(x)
            loss = criterio(salida, y)
            if entrenando:
                opt.zero_grad()
                loss.backward()
                opt.step()
            perdida += loss.item() * len(y)
            aciertos += (salida.argmax(1) == y).sum().item()
            total += len(y)
    return perdida / total, aciertos / total


if __name__ == "__main__":
    train_items, val_items = listar_fotos()
    if not train_items:
        raise SystemExit("No encontré fotos en data/faces/sesion*/. Revisa las carpetas.")

    for nombre, items in (("train", train_items), ("val", val_items)):
        conteo = {c: sum(1 for _, y in items if y == i) for i, c in enumerate(CLASES)}
        print(nombre, len(items), conteo)

    norm = T.Normalize([0.5] * 3, [0.5] * 3)
    tf_train = T.Compose([
        T.RandomResizedCrop(IMG, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.3, contrast=0.3),
        T.ToTensor(), norm])
    tf_eval = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), norm])

    train_dl = DataLoader(Caras(train_items, tf_train), batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(Caras(val_items, tf_eval), batch_size=BATCH)

    # pesos por clase: las clases con menos fotos pesan más
    cuenta = torch.tensor([sum(1 for _, y in train_items if y == i)
                           for i in range(len(CLASES))], dtype=torch.float)
    pesos = cuenta.sum() / (len(CLASES) * cuenta.clamp(min=1))
    criterio = nn.CrossEntropyLoss(weight=pesos)

    modelo = CNNPropia(len(CLASES))
    opt = torch.optim.Adam(modelo.parameters(), lr=LR, weight_decay=1e-4)

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    mejor, sin_mejora = 0.0, 0
    Path("models").mkdir(exist_ok=True)

    for ep in range(1, EPOCAS + 1):
        tl, ta = pasar_epoca(modelo, train_dl, criterio, opt)
        vl, va = pasar_epoca(modelo, val_dl, criterio)
        for k, v in zip(hist, (tl, vl, ta, va)):
            hist[k].append(v)
        print(f"Época {ep:2d} | train loss {tl:.3f} acc {ta:.1%} | val loss {vl:.3f} acc {va:.1%}")

        if va > mejor:
            mejor, sin_mejora = va, 0
            torch.save(modelo.state_dict(), "models/cnn_propia.pt")
        else:
            sin_mejora += 1
            if sin_mejora >= PACIENCIA:
                print("Sin mejora, me detengo (early stopping).")
                break

    with open("models/cnn_propia_info.json", "w", encoding="utf-8") as f:
        json.dump({"clases": CLASES, "img": IMG}, f)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(hist["train_loss"], label="train")
    plt.plot(hist["val_loss"], label="val")
    plt.title("Loss"); plt.xlabel("época"); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(hist["train_acc"], label="train")
    plt.plot(hist["val_acc"], label="val")
    plt.title("Accuracy"); plt.xlabel("época"); plt.legend()
    plt.tight_layout()
    plt.savefig("models/curvas_cnn_propia.png")
    print(f"Mejor accuracy en validación: {mejor:.1%}. Modelo guardado en models/cnn_propia.pt")