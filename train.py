import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST

from model import DigitNet

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FEEDBACK_DIR = BASE_DIR / "feedback"
FEEDBACK_INDEX = FEEDBACK_DIR / "labels.jsonl"
MODEL_PATH = BASE_DIR / "digit_gru.pt"

HEIGHT = 64
BLANK = 10


def prepare_feedback(image):
    gray = image.convert("L")
    arr = np.asarray(gray)
    ys, xs = np.where(arr < 210)
    if len(xs) == 0:
        raise ValueError("Пустое изображение")

    pad = max(8, int((ys.max() - ys.min() + 1) * 0.15))
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(gray.width, int(xs.max()) + pad + 1)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(gray.height, int(ys.max()) + pad + 1)
    crop = gray.crop((x0, y0, x1, y1))

    new_w = max(8, int(crop.width * HEIGHT / crop.height))
    crop = crop.resize((new_w, HEIGHT), Image.Resampling.LANCZOS)
    crop = Image.eval(crop, lambda p: 255 - p)
    padded_w = ((new_w + 15 + 3) // 4) * 4
    canvas = Image.new("L", (padded_w, HEIGHT), 0)
    canvas.paste(crop, (7, 0))
    arr = np.asarray(canvas, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(arr).unsqueeze(0), canvas.width


class DigitsDataset(Dataset):
    def __init__(self, mnist, samples=6000, max_digits=5):
        self.mnist = mnist
        self.samples = samples
        self.max_digits = max_digits
        self.by_digit = {d: [] for d in range(10)}
        for i, (_, label) in enumerate(mnist):
            self.by_digit[int(label)].append(i)

        self.feedback = []
        if FEEDBACK_INDEX.exists():
            with FEEDBACK_INDEX.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                        label = item["text"]
                        p = (FEEDBACK_DIR / item["file"]).resolve()
                        p.relative_to(FEEDBACK_DIR.resolve())
                        if label.isdigit() and p.is_file():
                            self.feedback.append((p, [int(c) for c in label]))
                    except Exception:
                        continue

    def __len__(self):
        return self.samples

    def make_seq(self):
        r = random.random()
        if r < 0.35:
            cnt = 1
        elif r < 0.65:
            cnt = 2
        elif r < 0.90:
            cnt = 3
        else:
            cnt = 4
        labels = [random.randint(0, 9) for _ in range(cnt)]
        pieces = []

        for d in labels:
            idx = random.choice(self.by_digit[d])
            img, _ = self.mnist[idx]
            bbox = img.getbbox()
            if bbox:
                img = img.crop(bbox)
            h = random.randint(42, 54)
            w = max(10, int(img.width * h / img.height))
            img = img.resize((w, h), Image.Resampling.BILINEAR)
            img = img.rotate(random.uniform(-6, 6), resample=Image.Resampling.BICUBIC, expand=True, fillcolor=0)
            pieces.append(img)

        gaps = [random.randint(1, 10) for _ in range(cnt - 1)]
        total_w = max(24, sum(p.width for p in pieces) + sum(gaps))
        canvas = Image.new("L", (total_w + 14, HEIGHT), 0)
        x = 7
        for i, p in enumerate(pieces):
            y = (HEIGHT - p.height) // 2
            canvas.paste(p, (x, y), p)
            x += p.width + (gaps[i] if i < len(gaps) else 0)

        if random.random() < 0.12:
            canvas = canvas.filter(ImageFilter.GaussianBlur(0.3))
        arr = np.asarray(canvas, dtype=np.float32).copy() / 255.0
        return torch.from_numpy(arr).unsqueeze(0), labels, canvas.width

    def __getitem__(self, idx):
        if self.feedback and random.random() < 0.15:
            p, labels = random.choice(self.feedback)
            with Image.open(p) as img:
                t, w = prepare_feedback(img)
            return t, labels, w
        return self.make_seq()


def collate_fn(batch):
    max_w = max(x[2] for x in batch)
    max_w = ((max_w + 3) // 4) * 4
    imgs = torch.zeros(len(batch), 1, HEIGHT, max_w, dtype=torch.float32)
    targets, target_lens, in_lens = [], [], []

    for i, (img, labels, w) in enumerate(batch):
        imgs[i, :, :, : img.shape[-1]] = img
        targets.extend(labels)
        target_lens.append(len(labels))
        in_lens.append(max(1, w // 2))

    return imgs, torch.tensor(targets), torch.tensor(in_lens), torch.tensor(target_lens)


def main():
    print("Запуск обучения... Загружаем PyTorch и датасет MNIST...", flush=True)
    device = torch.device("cpu")
    mnist = MNIST(root=str(DATA_DIR), train=True, download=True)

    is_finetune = MODEL_PATH.exists()
    samples = 600 if is_finetune else 4500
    epochs = 2 if is_finetune else 8

    ds = DigitsDataset(mnist, samples=samples, max_digits=5)
    loader = DataLoader(ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
    print(f"Датасет готов ({len(ds)} примеров, {len(loader)} шагов в эпохе).", flush=True)

    model = DigitNet().to(device)
    if is_finetune:
        ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        print("Быстрое дообучение существующей модели (2 эпохи)...", flush=True)

    criterion = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4 if is_finetune else 1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    total_steps = epochs * len(loader)
    start_time = time.time()
    done_steps = 0

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        epoch_start = time.time()
        for step, (imgs, targets, in_lens, target_lens) in enumerate(loader, start=1):
            optimizer.zero_grad()
            logits = model(imgs).log_softmax(dim=-1).transpose(0, 1)
            loss = criterion(logits, targets, in_lens, target_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += loss.item()
            done_steps += 1

            pct = int(done_steps * 100 / total_steps)
            filled = pct // 4
            bar = "#" * filled + "-" * (25 - filled)
            elapsed = time.time() - start_time
            eta = (elapsed / done_steps) * (total_steps - done_steps)
            eta_m, eta_s = divmod(int(eta), 60)
            print(
                f"\r[{bar}] {pct:3d}% | Эпоха {epoch}/{epochs} ({step}/{len(loader)}) | loss={loss_sum / step:.4f} | осталось ~{eta_m}м {eta_s:02d}с   ",
                end="",
                flush=True,
            )

        ep_sec = int(time.time() - epoch_start)
        scheduler.step()
        print(f"\nЭпоха {epoch}/{epochs} завершена за {ep_sec}с | avg loss = {loss_sum / len(loader):.4f}", flush=True)
        torch.save({"state_dict": model.state_dict()}, MODEL_PATH)

    print("Готово! Модель сохранена в", MODEL_PATH, flush=True)


if __name__ == "__main__":
    main()
