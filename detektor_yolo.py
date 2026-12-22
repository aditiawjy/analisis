"""YOLOv8n COCO, optional ONNX Runtime CPU backend for RGB frames."""
from pathlib import Path
import numpy as np


class Yolo:
    filename = "yolov8n.onnx"

    def __init__(self):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        model = Path(__file__).with_name(self.filename)
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    @staticmethod
    def nms(boxes, scores, threshold):
        order = np.flatnonzero(scores >= threshold)
        order = order[np.argsort(-scores[order])]
        while len(order):
            i = order[0]
            yield boxes[i]
            order = order[1:]
            size = boxes[order, 2:] + boxes[i, 2:]
            overlap = np.minimum(size/2 - abs(boxes[order,:2] - boxes[i,:2]),
                                 np.minimum(boxes[order,2:], boxes[i,2:]))
            inter = np.maximum(overlap, 0).prod(axis=1)
            union = boxes[i,2:].prod() + boxes[order,2:].prod(axis=1) - inter
            order = order[inter < .45*union]

    def predict(self, rgb):
        h, w = rgb.shape[:2]
        # Fixed screen coordinate system shared with radar.detect_pitch.
        data = np.full((640,640,3), 114, dtype=np.float32)
        data[140:500] = rgb[np.arange(360)[:,None]*h//360, np.arange(640)*w//640, :3]
        tensor = np.ascontiguousarray(data.transpose(2,0,1)[None]/255)
        return self.session.run(None, {self.input:tensor})[0][0]

    def detect(self, rgb):
        pred = self.predict(rgb).T
        boxes = pred[:,:4].copy()
        boxes[:,1] -= 140
        players, balls = [], []
        for x,y,w,h in self.nms(boxes, pred[:,4], .25):
            if 12 <= h <= 55 and 18 <= y <= 345 and 3 <= w <= 40:
                players.append((round(float(x)),round(float(y))))
        for x,y,w,h in self.nms(boxes, pred[:,36], .10):
            if 2 <= w <= 12 and 2 <= h <= 12 and 22 <= y <= 330:
                balls.append((round(float(x)),round(float(y))))
        return players, balls


class Football(Yolo):
    # lukasiktar11/football-player-detector2 @ ba5f89bcd6b69028b8bc27fd189481ceac12ee18
    filename = "football.onnx"

    def candidates(self, rgb):
        players, balls = [], []
        for x1, y1, x2, y2, confidence, cls in self.predict(rgb):
            x, y = round(float((x1+x2)/2)), round(float((y1+y2)/2))-140
            if not (0 <= x < 640 and 18 <= y < 345):
                continue
            if cls == 1 and confidence >= .25 and 12 <= y2-y1 <= 55:
                players.append((x,y))
            elif cls == 0 and confidence >= .10 and 1 < min(x2-x1,y2-y1) and max(x2-x1,y2-y1) <= 14:
                balls.append((float(confidence), (x, y)))
        unique = []
        for score, point in sorted(balls, reverse=True):
            if all(np.hypot(point[0]-x, point[1]-y) > 6 for _, (x,y) in unique):
                unique.append((score, point))
        return players, unique

    def detect(self, rgb):
        players, candidates = self.candidates(rgb)
        return players, [point for _, point in candidates]
