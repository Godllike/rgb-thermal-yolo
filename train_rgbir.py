# Навчання YOLO на LLVIP: 4 канали: RGB + IR. Кількість каналів береться з channels: 4 у data/rgbir.yaml
# Перший шар стає 4-канальним і вчиться з нуля, решта ваг береться з yolo11s.pt
# Налаштування однакові для всіх трьох запусків (rgb, ir, rgbir), щоб порівняння було чесним.
from pathlib import Path

from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolo11s.pt')
    model.train(
        data='data/rgbir.yaml',
        epochs=60,
        imgsz=640,
        batch=32,
        workers=8,
        seed=0,
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=4,
        name='IR-RBG_yolo11s',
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
