import os
import logging
import cv2
import numpy as np

from label_studio_ml.model import LabelStudioMLBase
from doclayout_yolo import YOLOv10

logger = logging.getLogger(__name__)

# Run 2 fine-tuned DocLayout-YOLO: correctly remapped to DocLayNet class IDs.
# Reverse map: DocLayNet class ID → our Label Studio label name.
# Classes 0,1,2,3,6 (Caption/Footnote/Formula/List-item/Picture) are not in our
# schema and are filtered out by omission. editor-name and text-box both mapped
# to Text (9) during training, so Text predictions are labelled "text-box".
_DEFAULT_LABEL_MAP = {
    4: "page-number",    # Page-footer
    5: "page-header",    # Page-header
    7: "section-head",   # Section-header
    8: "table",          # Table
    9: "text-box",       # Text (editor-name + text-box merged)
    10: "title",         # Title
}

_DEFAULT_MODEL_PATH = (
    "/Users/mtb/Dropbox (Personal)/Research/document_pipeline_project"
    "/label_studio_top/检察概览example/yolo_classifier"
    "/remapped_doclaynet/runs/finetune/weights/best.pt"
)

class YOLOClassifier(LabelStudioMLBase):

    def __init__(
        self,
        model_path=None,
        conf_threshold=0.1,
        iou_threshold=0.45,
        device='cpu',
        label_map=None,
        **kwargs
    ):
        super(YOLOClassifier, self).__init__(**kwargs)

        model_path = _DEFAULT_MODEL_PATH

        self.model = YOLOv10(model_path)
        self.model.overrides['conf'] = conf_threshold
        self.model.overrides['iou'] = iou_threshold
        self.model.to(device)
        self.label_map = label_map if label_map is not None else _DEFAULT_LABEL_MAP

        logger.info(f"Loaded DocLayout-YOLO model {model_path} with conf={conf_threshold}, iou={iou_threshold}, device={device}")

    def fit(self, annotations, **kwargs):
        """
        No-op fit method for Label Studio ML to avoid AssertionError.
        We return an empty dict or some minimal info.
        """
        return {"status": "no-training-performed"}

    def predict(self, tasks, **kwargs):
        predictions = []

        for task in tasks:
            image_url = task['data'].get('image')
            image_path = self.get_local_path(image_url)
            if not os.path.exists(image_path):
                logger.warning(f"Image file not found: {image_path}")
                predictions.append({'result': []})
                continue

            image = cv2.imread(image_path)
            if image is None:
                logger.warning(f"Failed to load image: {image_path}")
                predictions.append({'result': []})
                continue

            height, width, _ = image.shape

            results = self.model.predict(source=image_path, verbose=False)
            yolo_detections = results[0].boxes  # ultralytics.yolo.engine.results.Boxes

            ls_result = []

            for box in yolo_detections:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])

                if cls_id in self.label_map:
                    class_name = self.label_map[cls_id]
                else:
                    # Class not mapped to a Label Studio label — skip it.
                    continue

                x_pct = (x1 / width) * 100.0
                y_pct = (y1 / height) * 100.0
                w_pct = ((x2 - x1) / width) * 100.0
                h_pct = ((y2 - y1) / height) * 100.0

                obj_annotation = {
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "value": {
                        "rectanglelabels": [class_name],
                        "x": x_pct,
                        "y": y_pct,
                        "width": w_pct,
                        "height": h_pct
                    },
                    "score": conf
                }

                ls_result.append(obj_annotation)

            predictions.append({"result": ls_result})

        return predictions