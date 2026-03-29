import os
from ultralytics import YOLO

def train_yolo_model(
    data_yaml='data.yaml',
    model_arch='yolov8n.pt',
    epochs=50,
    device='cpu'
):
    model = YOLO(model_arch)
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        device=device,
        patience=50,
        plots=True
    )

    best_model_path = os.path.join(str(results.save_dir), 'weights', 'best.pt')

    if os.path.exists(best_model_path):
        print(f"[INFO] Training completed. Best model saved at: {best_model_path}")
        return best_model_path
    else:
        raise FileNotFoundError("best.pt not found. Check logs for errors.")


if __name__ == "__main__":
    data_yaml_path = 'data.yaml'
    model_arch = 'yolov8n.pt'
    device = 'cpu'

    best_ckpt = train_yolo_model(
        data_yaml=data_yaml_path,
        model_arch=model_arch,
        epochs=50,
        device=device
    )
    print(f"Best checkpoint located at: {best_ckpt}")