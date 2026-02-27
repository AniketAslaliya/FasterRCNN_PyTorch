import torch
import argparse
import os
import yaml
import numpy as np
import json
from datetime import datetime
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


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area1 = (box1[2]-box1[0])*(box1[3]-box1[1])
    area2 = (box2[2]-box2[0])*(box2[3]-box2[1])
    union = area1 + area2 - inter
    return inter/union if union > 0 else 0


def compute_ap(preds, gts, thresh):
    detections = []
    total_gt = sum(len(gt) for gt in gts)
    
    for img_id in range(len(preds)):
        for p in preds[img_id]:
            detections.append((img_id, p))
    
    if len(detections) == 0:
        return 0, 0, 0
    
    detections.sort(key=lambda x: x[1][4], reverse=True)
    
    tp = np.zeros(len(detections))
    fp = np.zeros(len(detections))
    matched = {i: np.zeros(len(gts[i])) for i in range(len(gts))}
    
    for i, (img_id, pred) in enumerate(detections):
        best_iou = 0
        best_j = -1
        
        for j, gt in enumerate(gts[img_id]):
            val = compute_iou(pred[:4], gt)
            if val > best_iou:
                best_iou = val
                best_j = j
        
        if best_iou >= thresh and best_j >= 0 and matched[img_id][best_j] == 0:
            tp[i] = 1
            matched[img_id][best_j] = 1
        else:
            fp[i] = 1
    
    tp = np.cumsum(tp)
    fp = np.cumsum(fp)
    
    recall = tp / max(total_gt, 1)
    precision = tp / np.maximum(tp + fp, 1e-6)
    
    if len(precision) == 0:
        return 0, 0, 0
    
    ap = 0
    for t in np.linspace(0,1,11):
        if np.any(recall >= t):
            ap += np.max(precision[recall>=t])
    ap /= 11
    
    return ap, precision[-1], recall[-1]


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    
    preds_all = []
    gts_all = []
    
    for rgbs, irs, targets in tqdm(loader, desc="Evaluating", leave=False):
        rgb = torch.stack(rgbs).to(device)
        ir = torch.stack(irs).to(device)
        
        outputs = model(rgb, ir)
        
        for idx in range(len(outputs)):
            preds = []
            for b, s in zip(outputs[idx]["boxes"], outputs[idx]["scores"]):
                if s >= 0.05:
                    preds.append([*b.cpu().tolist(), s.item()])
            
            preds_all.append(preds)
            gts_all.append(targets[idx]["boxes"].tolist())
    
    ap50, prec, rec = compute_ap(preds_all, gts_all, 0.5)
    ap75, _, _ = compute_ap(preds_all, gts_all, 0.75)
    
    aps = []
    for t in np.arange(0.5,1.0,0.05):
        ap,_,_ = compute_ap(preds_all, gts_all, t)
        aps.append(ap)
    map_5095 = np.mean(aps)
    
    return {
        'ap50': ap50,
        'ap75': ap75,
        'map': map_5095,
        'precision': prec,
        'recall': rec
    }


def main(cfg_path):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    
    ds = cfg["dataset_params"]
    tr = cfg["train_params"]
    
    # Create results directory
    os.makedirs(tr["task_name"], exist_ok=True)
    results_file = f"{tr['task_name']}/training_results.json"
    
    # Load datasets
    train_set = MultimodalVOCDataset(
        "train", ds["rgb_train_path"], ds["ir_train_path"], ds["ann_train_path"]
    )
    
    test_set = MultimodalVOCDataset(
        "test", ds["rgb_test_path"], ds["ir_test_path"], ds["ann_test_path"]
    )
    
    # USE CONFIG BATCH SIZE
    batch_size = tr["batch_size"]
    
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, 
        num_workers=4, collate_fn=collate_fn, pin_memory=True
    )
    
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn, pin_memory=True
    )
    
    # Model
    model = FasterRCNN(None, ds["num_classes"]).to(device)
    optimizer = AdamW(model.parameters(), lr=tr["lr"], weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=tr["num_epochs"])
    
    # Training history
    history = {
        'start_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'config': cfg,
        'epochs': []
    }
    
    print("\n" + "="*70)
    print("🚀 TRAINING WITH PER-EPOCH EVALUATION")
    print("="*70)
    print(f"Train samples: {len(train_set)}")
    print(f"Test samples:  {len(test_set)}")
    print(f"Epochs:        {tr['num_epochs']}")
    print(f"Batch size:    {batch_size}")
    print(f"Results:       {results_file}")
    print("="*70 + "\n")
    
    print("Epoch | Loss    | LR      | AP50   | AP75   | mAP    | Prec   | Recall")
    print("-"*80)
    
    for epoch in range(tr["num_epochs"]):
        model.train()
        
        total_loss = 0
        num_batches = 0
        
        for rgbs, irs, targets in tqdm(train_loader, desc=f"Epoch {epoch:2d}", leave=False):
            rgb = torch.stack(rgbs).to(device)
            ir = torch.stack(irs).to(device)
            
            targets = [
                {k: v.to(device) for k, v in t.items()}
                for t in targets
            ]
            
            loss_dict = model(rgb, ir, targets)
            loss = sum(loss_dict.values())
            
            if torch.isnan(loss):
                continue
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Evaluate
        metrics = evaluate(model, test_loader)
        
        # Print results
        print(f"{epoch:5d} | {avg_loss:.5f} | {current_lr:.2e} | "
              f"{metrics['ap50']*100:6.2f} | {metrics['ap75']*100:6.2f} | "
              f"{metrics['map']*100:6.2f} | {metrics['precision']*100:6.2f} | "
              f"{metrics['recall']*100:6.2f}")
        
        # Save to history
        epoch_data = {
            'epoch': epoch,
            'loss': avg_loss,
            'lr': current_lr,
            'ap50': metrics['ap50'],
            'ap75': metrics['ap75'],
            'map': metrics['map'],
            'precision': metrics['precision'],
            'recall': metrics['recall']
        }
        history['epochs'].append(epoch_data)
        
        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            ckpt_path = f"{tr['task_name']}/epoch_{epoch+1}.pth"
            torch.save(model.state_dict(), ckpt_path)
        
        # Save results JSON after each epoch
        with open(results_file, 'w') as f:
            json.dump(history, f, indent=2)
        
        scheduler.step()
    
    # Save final model
    final_path = f"{tr['task_name']}/{tr['ckpt_name']}"
    torch.save(model.state_dict(), final_path)
    
    # Print summary
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETE!")
    print("="*70)
    best_epoch = max(history['epochs'], key=lambda x: x['ap50'])
    print(f"Best Epoch: {best_epoch['epoch']}")
    print(f"  AP@0.50:      {best_epoch['ap50']*100:.2f}%")
    print(f"  mAP@0.50:0.95: {best_epoch['map']*100:.2f}%")
    print(f"\nResults saved to: {results_file}")
    print(f"Final model:      {final_path}")
    print("="*70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/voc.yaml")
    args = parser.parse_args()
    main(args.config)
