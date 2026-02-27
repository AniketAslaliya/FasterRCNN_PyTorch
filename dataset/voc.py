import os
import random
import xml.etree.ElementTree as ET

import torch
import torchvision
from torch.utils.data import Dataset
from PIL import Image
from tqdm import tqdm


# =====================================================
# LOAD ANNOTATIONS (LLVIP split aware)
# =====================================================

def load_images_and_anns(ann_dir, rgb_dir, label2idx):

    infos = []

    valid_ids = set(
        f.replace(".jpg", "")
        for f in os.listdir(rgb_dir)
        if f.endswith(".jpg")
    )

    print(f"Found {len(valid_ids)} images in {rgb_dir}")

    for img_id in tqdm(valid_ids):

        ann_file = os.path.join(ann_dir, img_id + ".xml")
        if not os.path.exists(ann_file):
            continue

        tree = ET.parse(ann_file)
        root = tree.getroot()

        detections = []

        for obj in root.findall("object"):

            name = obj.find("name").text
            if name != "person":
                continue

            bbox = obj.find("bndbox")

            x1 = int(float(bbox.find("xmin").text))
            y1 = int(float(bbox.find("ymin").text))
            x2 = int(float(bbox.find("xmax").text))
            y2 = int(float(bbox.find("ymax").text))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "label": label2idx["person"]
            })

        if len(detections) == 0:
            continue

        infos.append({
            "img_id": img_id,
            "detections": detections
        })

    print(f"Loaded {len(infos)} valid samples")
    return infos


# =====================================================
# DATASET
# =====================================================

class MultimodalVOCDataset(Dataset):

    def __init__(self, split, rgb_dir, ir_dir, ann_dir):

        self.split = split
        self.rgb_dir = rgb_dir
        self.ir_dir = ir_dir
        self.ann_dir = ann_dir

        self.classes = ["background", "person"]
        self.label2idx = {c: i for i, c in enumerate(self.classes)}
        self.idx2label = {i: c for i, c in enumerate(self.classes)}

        self.infos = load_images_and_anns(
            ann_dir,
            rgb_dir,
            self.label2idx
        )

        # paper resolution
        self.new_h = 512
        self.new_w = 640

        self.resize = torchvision.transforms.Resize((self.new_h, self.new_w))
        self.to_tensor = torchvision.transforms.ToTensor()

        self.rgb_norm = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        self.ir_norm = torchvision.transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )

    def __len__(self):
        return len(self.infos)


    # =====================================================
    # HORIZONTAL FLIP
    # =====================================================

    def random_flip(self, rgb, ir, boxes):

        if self.split != "train":
            return rgb, ir, boxes

        if random.random() < 0.5:

            rgb = rgb.transpose(Image.FLIP_LEFT_RIGHT)
            ir = ir.transpose(Image.FLIP_LEFT_RIGHT)

            new_boxes = []

            for x1, y1, x2, y2 in boxes:

                nx1 = self.new_w - x2
                nx2 = self.new_w - x1

                if nx2 > nx1 and y2 > y1:
                    new_boxes.append([nx1, y1, nx2, y2])

            boxes = new_boxes

        return rgb, ir, boxes


    # =====================================================
    # MAIN LOADER
    # =====================================================

    def __getitem__(self, idx):

        info = self.infos[idx]
        img_id = info["img_id"]

        rgb_path = os.path.join(self.rgb_dir, img_id + ".jpg")
        ir_path = os.path.join(self.ir_dir, img_id + ".jpg")

        rgb = Image.open(rgb_path).convert("RGB")
        ir = Image.open(ir_path).convert("RGB")

        # ORIGINAL SIZE
        ow, oh = rgb.size

        # resize
        rgb = self.resize(rgb)
        ir = self.resize(ir)

        # SCALE BOXES
        sx = self.new_w / ow
        sy = self.new_h / oh

        boxes = []
        for d in info["detections"]:

            x1, y1, x2, y2 = d["bbox"]

            x1 *= sx
            x2 *= sx
            y1 *= sy
            y2 *= sy

            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])

        rgb, ir, boxes = self.random_flip(rgb, ir, boxes)

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.ones((len(boxes),), dtype=torch.int64)

        rgb = self.rgb_norm(self.to_tensor(rgb))
        ir = self.ir_norm(self.to_tensor(ir))

        target = {
            "boxes": boxes,
            "labels": labels
        }

        return rgb, ir, target, img_id
