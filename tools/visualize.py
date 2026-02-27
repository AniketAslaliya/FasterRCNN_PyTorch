import torch
import yaml
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import os
from model.faster_rcnn import FasterRCNN
from dataset.voc import MultimodalVOCDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("config/voc.yaml") as f:
    cfg = yaml.safe_load(f)

ds = cfg["dataset_params"]
tr = cfg["train_params"]

# Load test dataset
test_set = MultimodalVOCDataset(
    "test",
    ds["rgb_test_path"],
    ds["ir_test_path"],
    ds["ann_test_path"]
)

# Load model
model = FasterRCNN(None, ds["num_classes"]).to(device)
model.load_state_dict(torch.load(f"{tr['task_name']}/{tr['ckpt_name']}"))
model.eval()

print(f"Loaded model from {tr['task_name']}/{tr['ckpt_name']}")

# Visualize first 5 test samples
os.makedirs("visualizations", exist_ok=True)

for idx in range(min(5, len(test_set))):
    rgb, ir, target, img_id = test_set[idx]
    
    # Get predictions
    with torch.no_grad():
        rgb_batch = rgb.unsqueeze(0).to(device)
        ir_batch = ir.unsqueeze(0).to(device)
        outputs = model(rgb_batch, ir_batch)
    
    # Filter predictions by confidence
    pred_boxes = outputs[0]['boxes'].cpu()
    pred_scores = outputs[0]['scores'].cpu()
    pred_labels = outputs[0]['labels'].cpu()
    
    # Keep only confident predictions
    keep = pred_scores > 0.5
    pred_boxes = pred_boxes[keep]
    pred_scores = pred_scores[keep]
    
    # Ground truth
    gt_boxes = target['boxes']
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Convert tensor to PIL for display
    rgb_img = rgb.permute(1, 2, 0).numpy()
    rgb_img = (rgb_img * [0.229, 0.224, 0.225]) + [0.485, 0.456, 0.406]
    rgb_img = (rgb_img * 255).clip(0, 255).astype('uint8')
    
    # Ground truth
    ax1.imshow(rgb_img)
    ax1.set_title(f'Ground Truth ({len(gt_boxes)} boxes)')
    for box in gt_boxes:
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                                 linewidth=2, edgecolor='green', facecolor='none')
        ax1.add_patch(rect)
    ax1.axis('off')
    
    # Predictions
    ax2.imshow(rgb_img)
    ax2.set_title(f'Predictions ({len(pred_boxes)} boxes, conf>0.5)')
    for box, score in zip(pred_boxes, pred_scores):
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                                 linewidth=2, edgecolor='red', facecolor='none')
        ax2.add_patch(rect)
        ax2.text(x1, y1-5, f'{score:.2f}', color='red', fontsize=10, 
                bbox=dict(facecolor='white', alpha=0.7))
    ax2.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'visualizations/test_{idx}_{img_id}.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved visualization {idx}: GT={len(gt_boxes)}, Pred={len(pred_boxes)}")

print(f"\n🎨 Visualizations saved in visualizations/ folder")
