import torch
import argparse
import os
import yaml
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from model.faster_rcnn import FasterRCNN
from dataset.voc import MultimodalVOCDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def collate_fn(batch):
    rgbs, irs, targets = [], [], []
    for r, i, t, _ in batch:
        rgbs.append(r)
        irs.append(i)
        targets.append(t)
    return rgbs, irs, targets


def main(cfg_path):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    ds = cfg["dataset_params"]
    tr = cfg["train_params"]

    train_set = MultimodalVOCDataset(
        "train",
        ds["rgb_train_path"],
        ds["ir_train_path"],
        ds["ann_train_path"]
    )

    train_loader = DataLoader(
        train_set,
        batch_size=2,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )

    model = FasterRCNN(None, ds["num_classes"]).to(device)
    
    # CRITICAL: Lower learning rate with warmup
    optimizer = AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    
    # Cosine annealing
    scheduler = CosineAnnealingLR(optimizer, T_max=tr["num_epochs"])
    
    # Gradient clipping
    max_grad_norm = 1.0
    
    print("\n🚀 Starting STABLE training")
    print("="*60)
    
    for epoch in range(tr["num_epochs"]):
        model.train()
        
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for rgbs, irs, targets in pbar:
            
            rgb = torch.stack(rgbs).to(device)
            ir = torch.stack(irs).to(device)
            
            targets = [
                {
                    "boxes": t["boxes"].to(device),
                    "labels": t["labels"].to(device)
                }
                for t in targets
            ]
            
            # Forward
            loss_dict = model(rgb, ir, targets)
            loss = sum(loss_dict.values())
            
            # Check for NaN
            if torch.isnan(loss):
                print(f"\n⚠️  NaN loss detected at epoch {epoch}, skipping batch")
                continue
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            
            # CRITICAL: Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.3f}'})
        
        # Step scheduler
        scheduler.step()
        
        avg_loss = total_loss / max(num_batches, 1)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"\nEpoch {epoch:3d} | Loss: {avg_loss:.4f} | LR: {current_lr:.2e}")
        
        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            os.makedirs(tr["task_name"], exist_ok=True)
            ckpt_path = f"{tr['task_name']}/epoch_{epoch+1}.pth"
            torch.save(model.state_dict(), ckpt_path)
            print(f"💾 Saved checkpoint: {ckpt_path}")
    
    # Final save
    final_path = f"{tr['task_name']}/{tr['ckpt_name']}"
    torch.save(model.state_dict(), final_path)
    print(f"\n✅ Training complete! Final model: {final_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/voc.yaml")
    args = parser.parse_args()
    main(args.config)
