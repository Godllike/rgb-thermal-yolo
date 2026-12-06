# Навчання YOLO на LLVIP: звичайні RGB картинки
# Налаштування однакові для всіх трьох запусків (rgb, ir, rgbir), щоб порівняння було чесним.
from pathlib import Path

from ultralytics import YOLO

if __name__ == '__main__': 
    model = YOLO('yolo11s.pt')
    model.train(
        data='data/rgb.yaml',
        epochs=60,
        imgsz=640,
        batch=32,
        workers=8,
        seed=0,
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=4,
        name='RGB_yolo11s',
        optimizer='AdamW',
        close_mosaic=5,
        hsv_h=0.05,         
        hsv_s=0.05,  
        hsv_v=0.05,          
        degrees=7,         
        translate=0.35,      
        scale=0.2,          
        shear=0,            
        perspective=0,     
        flipud=0,     
        fliplr=0.5,         
        bgr=0,
        mosaic=0.4,        
        mixup=0, 

    )
