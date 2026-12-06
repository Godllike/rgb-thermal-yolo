# Готує LLVIP для YOLO: три датасети з однаковою розміткою
#   data/rgb   - звичайні RGB картинки
#   data/ir    - термал (1 канал, збережений як 3 однакові)
#   data/rgbir - 4 канали R, G, B, IR в одному tiff
# У LLVIP є тільки train і test, тому test використовую як val.

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

SRC = Path('data/LLVIP') # оригінальний розархівований датасет
OUT = Path('data')
W, H = 640, 512  # оригінал 1280x1024, зменшено в 2 рази


def read_boxes(xml_path):
    root = ET.parse(xml_path).getroot()
    img_w = float(root.find('size/width').text)
    img_h = float(root.find('size/height').text)
    lines = []
    for obj in root.findall('object'):
        b = obj.find('bndbox')
        x1, y1 = float(b.find('xmin').text), float(b.find('ymin').text)
        x2, y2 = float(b.find('xmax').text), float(b.find('ymax').text)
        cx, cy = (x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h
        bw, bh = (x2 - x1) / img_w, (y2 - y1) / img_h
        lines.append(f'0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')
    return lines


for split, yolo_split in [('train', 'train'), ('test', 'val')]:
    for name in ['rgb', 'ir', 'rgbir']:
        (OUT / name / 'images' / yolo_split).mkdir(parents=True, exist_ok=True)
        (OUT / name / 'labels' / yolo_split).mkdir(parents=True, exist_ok=True)

    files = sorted((SRC / 'visible' / split).glob('*.jpg'))
    for f in tqdm(files, desc=split):
        rgb = cv2.imread(str(f))
        ir = cv2.imread(str(SRC / 'infrared' / split / f.name), cv2.IMREAD_GRAYSCALE)
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        ir = cv2.resize(ir, (W, H), interpolation=cv2.INTER_AREA)

        labels = '\n'.join(read_boxes(SRC / 'Annotations' / f'{f.stem}.xml'))
        for name in ['rgb', 'ir', 'rgbir']:
            (OUT / name / 'labels' / yolo_split / f'{f.stem}.txt').write_text(labels)

        cv2.imwrite(str(OUT / 'rgb' / 'images' / yolo_split / f.name), rgb)
        cv2.imwrite(str(OUT / 'ir' / 'images' / yolo_split / f.name), cv2.merge([ir, ir, ir]))
        # tiff для ultralytics: порядок (канали, висота, ширина); cv2 читає BGR, тому переставляю в RGB
        rgbir = np.stack([rgb[:, :, 2], rgb[:, :, 1], rgb[:, :, 0], ir])
        cv2.imwritemulti(str(OUT / 'rgbir' / 'images' / yolo_split / f'{f.stem}.tiff'), rgbir)

for name, ch in [('rgb', 3), ('ir', 3), ('rgbir', 4)]:
    text = f'path: {(OUT / name).resolve().as_posix()}\ntrain: images/train\nval: images/val\n'
    if ch == 4:
        text += 'channels: 4\n'
    text += 'names:\n  0: person\n'
    (OUT / f'{name}.yaml').write_text(text)
