import torch
import yaml
import numpy as np
from torch.utils.data import DataLoader
from model.faster_rcnn import FasterRCNN
from dataset.voc import MultimodalVOCDataset
from tqdm import tqdm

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
    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def compute_ap(all_preds, all_gts, iou_thresh=0.5):
    detections = []
    total_gt = sum(len(gt) for gt in all_gts)
    
    for img_id, preds in enumerate(all_preds):
        for pred in preds:
            detections.append((img_id, pred))
    
    if len(detections) == 0:
        return 0, 0, 0
    
    detections.sort(key=lambda x: x[1][4], reverse=True)
    
    tp = np.zeros(len(detections))
    fp = np.zeros(len(detections))
    matched = {i: np.zeros(len(all_gts[i])) for i in range(len(all_gts))}
    
    for i, (img_id, pred) in enumerate(detections):
        best_iou = 0
        best_j = -1
        
        for j, gt in enumerate(all_gts[img_id]):
            iou = compute_iou(pred[:4], gt)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        
        if best_iou >= iou_thresh and best_j >= 0 and matched[img_id][best_j] == 0:
            tp[i] = 1
            matched[img_id][best_j] = 1
        else:
            fp[i] = 1
    
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)
    
    recalls = tp_cumsum / max(total_gt, 1)
    precisions = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, 1e-6)
    
    ap = 0
    for t in np.linspace(0, 1, 11):
        if np.any(recalls >= t):
            ap += np.max(precisions[recalls >= t])
    ap /= 11
    
    final_precision = precisions[-1] if len(precisions) > 0 else 0
    final_recall = recalls[-1] if len(recalls) > 0 else 0
    
    return ap, final_precision, final_recall

with open("config/voc.yaml") as f:
    cfg = yaml.safe_load(f)

ds = cfg["dataset_params"]
tr = cfg["train_params"]

test_set = MultimodalVOCDataset("test", ds["rgb_test_path"], ds["ir_test_path"], ds["ann_test_path"])
test_loader = DataLoader(test_set, batch_size=2, shuffle=False, num_workers=4, collate_fn=collate_fn)

model = FasterRCNN(None, ds["num_classes"]).to(device)
model.load_state_dict(torch.load(f"{tr['task_name']}/{tr['ckpt_name']}", weights_only=False))
model.eval()

print("\n" + "="*70)
print("📊 MULTIMODAL FASTER R-CNN - FINAL EVALUATION")
print("="*70)

all_preds = []
all_gts = []

with torch.no_grad():
    for rgbs, irs, targets in tqdm(test_loader, desc="Evaluating"):
        rgb = torch.stack(rgbs).to(device)
        ir = torch.stack(irs).to(device)
        
        outputs = model(rgb, ir)
        
        for i, out in enumerate(outputs):
            preds = []
            for box, score in zip(out['boxes'], out['scores']):
                if score >= 0.05:
                    preds.append([*box.cpu().tolist(), score.cpu().item()])
            
            all_preds.append(preds)
            all_gts.append(targets[i]['boxes'].tolist())

ap50, prec50, rec50 = compute_ap(all_preds, all_gts, iou_thresh=0.5)
ap75, prec75, rec75 = compute_ap(all_preds, all_gts, iou_thresh=0.75)

aps = []
for thresh in np.arange(0.5, 1.0, 0.05):
    ap, _, _ = compute_ap(all_preds, all_gts, iou_thresh=thresh)
    aps.append(ap)
map_5095 = np.mean(aps)

total_gt = sum(len(gt) for gt in all_gts)
total_preds_05 = sum(len([p for p in preds if p[4] > 0.5]) for preds in all_preds)

print(f"\n📈 Detection Statistics:")
print(f"   Total GT boxes:              {total_gt}")
print(f"   Predictions (score > 0.5):   {total_preds_05}")

print(f"\n🎯 Performance Metrics:")
print(f"   AP@0.50        = {ap50*100:.2f}%")
print(f"   AP@0.75        = {ap75*100:.2f}%")
print(f"   mAP@0.50:0.95  = {map_5095*100:.2f}%")

print(f"\n📊 At IoU=0.5:")
print(f"   Precision = {prec50*100:.2f}%")
print(f"   Recall    = {rec50*100:.2f}%")

print(f"\n📄 Paper Target (LLVIP):")
print(f"   AP@0.50        = 94.3%")
print(f"   mAP@0.50:0.95  = 59.2%")

print(f"\n🎓 Your Achievement:")
if ap50 > 0.85:
    print(f"   🏆 EXCELLENT! Very close to paper!")
elif ap50 > 0.70:
    print(f"   ✅ GREAT! Strong performance!")
elif ap50 > 0.50:
    print(f"   ✅ GOOD! Solid results!")
elif ap50 > 0.30:
    print(f"   ✅ DECENT! Model is working!")
else:
    print(f"   ⚠️  Needs improvement")

print("="*70 + "\n")
