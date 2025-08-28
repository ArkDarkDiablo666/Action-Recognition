import torch
import cv2
import numpy as np
from torchvision import models, transforms
import torch.nn as nn
from ultralytics import RTDETR
import time
from collections import deque, defaultdict
import os

class RTDETRActionSystem:
    def __init__(self, action_model_path, num_classes=2, device=None):
        # --- Device ---
        self.device = device if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(f"Using device: {self.device}")

        # --- RT-DETR (object detection) ---
        print("Loading RT-DETR model...")
        # NOTE: path "rtdetr-l.pt" assumes model file is in working dir or accessible by name
        self.rtdetr = RTDETR("rtdetr-l.pt")
        if self.device.type == "cuda":
            try:
                self.rtdetr.model.half()  # FP16 cho GPU
            except Exception as e:
                print(f"Could not convert rtdetr to half: {e}")

        # --- EfficientNetV2 (2 lớp: normal/violent) ---
        print("Loading EfficientNetV2 action model...")
        # tạo model EfficientNetV2 small
        self.action_model = models.efficientnet_v2_s(weights=None)
        # thay classifier để phù hợp số lớp
        self.action_model.classifier[1] = nn.Linear(
            self.action_model.classifier[1].in_features, num_classes
        )

        if not os.path.exists(action_model_path):
            raise FileNotFoundError(f"Action model file not found: {action_model_path}")

        # load trọng số
        self.action_model.load_state_dict(
            torch.load(action_model_path, map_location=self.device)
        )
        self.action_model = self.action_model.to(self.device).eval()
        if self.device.type == "cuda":
            try:
                self.action_model.half()  # FP16 cho GPU
            except Exception as e:
                print(f"Could not convert action_model to half: {e}")

        # --- Transform cho action model ---
        self.action_transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

        # --- Tên lớp ---
        self.action_classes = ["normal", "violent"]
        self.violent_id = 1  # 0=normal, 1=violent

        # --- COCO classes ---
        self.coco_classes = [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
            "truck", "boat", "traffic light", "fire hydrant", "stop sign",
            "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
            "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
            "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
            "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
            "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
            "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
            "couch", "potted plant", "bed", "dining table", "toilet", "tv",
            "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
            "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
            "scissors", "teddy bear", "hair drier", "toothbrush",
        ]

        # --- Tracking + history ---
        self.person_tracker = {}  # id -> bbox
        self.person_actions = defaultdict(lambda: deque(maxlen=5))  # id -> deque of (action, conf)
        self.person_last_seen = {}  # id -> last second seen
        self.person_probs = {}  # id -> latest probs array

        # --- Ngưỡng/tham số ---
        self.tracking_threshold = 100
        self.action_threshold = 0.01
        self.violence_prob_threshold = 0.004

    # ---------------- Detection ----------------
    def detect_objects(self, frame, conf_threshold=0.5):
        """
        Dùng RT-DETR để detect objects trong `frame` (BGR numpy array).
        Trả về danh sách detections: mỗi detection là dict {'bbox':(x1,y1,x2,y2), 'confidence':..., 'class_id':..., 'class_name':...}
        """
        try:
            results = self.rtdetr(frame, conf=conf_threshold, verbose=False)
        except Exception as e:
            # Nếu RTDETR call thất bại, in lỗi và trả rỗng
            print(f"RTDETR inference error: {e}")
            return []

        detections = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is not None:
                for box in boxes:
                    # Hạ tầng ultralytics boxes access có thể khác, nhưng theo ví dụ trước:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                    if conf >= conf_threshold:
                        class_name = self.coco_classes[cls] if cls < len(self.coco_classes) else str(cls)
                        detections.append(
                            {
                                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                                "confidence": conf,
                                "class_id": cls,
                                "class_name": class_name,
                            }
                        )
        return detections

    # ---------------- Action prediction ----------------
    def predict_action(self, roi):
        """
        Dự đoán hành vi cho roi (BGR numpy image).
        Trả về: pred_id (int), pred_conf (float), probs (np.array float32 length num_classes)
        """
        if roi is None or getattr(roi, "size", 1) == 0:
            return 0, 1.0, np.array([1.0, 0.0], dtype=np.float32)

        try:
            # chuyển BGR->RGB
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            input_tensor = self.action_transform(roi_rgb).unsqueeze(0).to(self.device)
            if self.device.type == "cuda":
                # nếu model chuẩn bị half, cast input
                try:
                    input_tensor = input_tensor.half()
                except Exception:
                    pass

            with torch.no_grad():
                outputs = self.action_model(input_tensor)
                probs = torch.softmax(outputs, dim=1).float().cpu().numpy()[0]

            # đảm bảo không có giá trị ngoài [0,1] và normalize
            probs = np.clip(probs, 0.0, 1.0)
            if probs.sum() == 0:
                probs = np.array([1.0, 0.0], dtype=np.float32)
            else:
                probs = probs / probs.sum()

            pred_id = int(np.argmax(probs))
            pred_conf = float(probs[pred_id])
            return pred_id, pred_conf, probs.astype(np.float32)

        except Exception as e:
            print(f"Action prediction error: {e}")
            return 0, 1.0, np.array([1.0, 0.0], dtype=np.float32)

    # ---------------- Tracking ----------------
    def track_persons(self, detections, current_second):
        """
        Lấy detections và trả về danh sách person detections với person_id gắn kèm.
        Cập nhật self.person_tracker, self.person_last_seen.
        """
        persons = [d for d in detections if d["class_name"] == "person"]

        # remove stale persons (không thấy > 3s)
        stale = [pid for pid, last in self.person_last_seen.items()
                 if current_second - last > 3]
        for pid in stale:
            self.person_tracker.pop(pid, None)
            self.person_actions.pop(pid, None)
            self.person_last_seen.pop(pid, None)
            self.person_probs.pop(pid, None)

        matched = set()
        for p in persons:
            best_id = -1
            best_dist = float("inf")
            cx, cy = self._get_center(p["bbox"])
            for pid, prev_bbox in self.person_tracker.items():
                if pid in matched:
                    continue
                px, py = self._get_center(prev_bbox)
                dist = np.hypot(cx - px, cy - py)
                if dist < best_dist and dist < self.tracking_threshold:
                    best_dist = dist
                    best_id = pid
            if best_id != -1:
                p["person_id"] = best_id
                self.person_tracker[best_id] = p["bbox"]
                self.person_last_seen[best_id] = current_second
                matched.add(best_id)
            else:
                new_id = max(self.person_tracker.keys()) + 1 if self.person_tracker else 0
                p["person_id"] = new_id
                self.person_tracker[new_id] = p["bbox"]
                self.person_last_seen[new_id] = current_second

        return persons

    @staticmethod
    def _get_center(bbox):
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def get_smoothed_action(self, person_id, current_action, current_conf):
        """
        Lưu history action và trả về action được làm mượt (smoothing).
        """
        self.person_actions[person_id].append((current_action, current_conf))
        if len(self.person_actions[person_id]) < 2:
            return current_action, current_conf

        total_w = 0.0
        weights = defaultdict(float)
        for i, (aid, conf) in enumerate(self.person_actions[person_id]):
            w = (i + 1) * conf
            weights[aid] += w
            total_w += w

        if total_w > 0:
            best_a, best_w = max(weights.items(), key=lambda x: x[1])
            return best_a, best_w / total_w
        return current_action, current_conf

    # ---------------- Draw ----------------
    def draw_results(self, frame, detections, persons, current_second, fps):
        """
        Vẽ bounding box + nhãn lên frame và trả về boolean violence_detected.
        """
        violence_detected = False
        violence_count = 0

        # Vẽ các object khác (không phải person)
        for det in detections:
            if det["class_name"] != "person":
                x1, y1, x2, y2 = det["bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)
                label = f"{det['class_name']}: {det['confidence']:.2f}"
                sz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                cv2.rectangle(frame, (x1, y1 - 20), (x1 + sz[0], y1), (255, 0, 0), -1)
                cv2.putText(frame, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Vẽ persons và nhãn action
        for p in persons:
            x1, y1, x2, y2 = p["bbox"]
            pid = p["person_id"]
            probs = self.person_probs.get(pid, np.array([1.0, 0.0], dtype=np.float32))
            p_normal = float(probs[0])
            p_violent = float(probs[1])

            is_violent = (p_violent >= self.violence_prob_threshold)
            if is_violent:
                color = (0, 0, 255)
                thick = 3
                violence_detected = True
                violence_count += 1
            else:
                color = (0, 255, 0)
                thick = 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            label = f"Normal: {p_normal:.4f}, Violent: {p_violent:.4f}"
            sz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(frame, (x1, y1 - 25), (x1 + sz[0] + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            print(f"Person {pid}: Normal={p_normal:.4f}, Violent={p_violent:.4f}, "
                  f"Color={'RED' if is_violent else 'GREEN'}")

        self._draw_info_panel(
            frame, current_second, fps,
            total_detections=len(detections),
            total_persons=len(persons),
            violence_detected=violence_detected,
            violence_count=violence_count,
        )
        return violence_detected

    def _draw_info_panel(
        self, frame, current_second, fps, total_detections, total_persons, violence_detected, violence_count
    ):
        panel_x, panel_y = 10, 10
        line_h = 25
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + 320, panel_y + 140), (50, 50, 50), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        info = [
            f"Time: {current_second:.1f}s",
            f"FPS: {fps:.1f}",
            f"Detections: {total_detections}",
            f"Persons: {total_persons}",
            f"Violence Detected: {'YES' if violence_detected else 'NO'}",
            f"Violence Count: {violence_count}",
        ]
        for i, text in enumerate(info):
            color = (0, 255, 0)
            if "YES" in text or ("Violence Count" in text and violence_count > 0):
                color = (0, 0, 255)
            cv2.putText(
                frame,
                text,
                (panel_x + 10, panel_y + 25 + i * line_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )
        return frame

    # ---------------- Main loop cho video ----------------
    def process_video(self, video_path, output_path=None, show_realtime=True):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}")
            return
        self._main_loop(cap, output_path, show_realtime)

    # ---------------- Main loop cho camera ----------------
    def process_camera(self, cam_index=0, output_path=None, show_realtime=True):
        cap = cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            print(f"Error: Cannot open camera {cam_index}")
            return
        self._main_loop(cap, output_path, show_realtime)

    # ---------------- Core loop ----------------
    def _main_loop(self, cap, output_path, show_realtime):
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0 or np.isnan(fps):
            fps = 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Stream info: {width}x{height}, ~{fps} FPS")

        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        start_time = time.time()
        last_action_time = 0.0
        action_interval = 1.0
        paused = False

        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_count += 1

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == 32:  # SPACE
                paused = not paused
                continue
            if paused:
                continue

            current_second = frame_count / max(1, fps)
            now = time.time()

            detections = self.detect_objects(frame, conf_threshold=0.5)
            persons = self.track_persons(detections, current_second)

            if (now - last_action_time) >= action_interval and persons:
                last_action_time = now
                for person in persons:
                    x1, y1, x2, y2 = person["bbox"]
                    pid = person["person_id"]

                    pad = 20
                    x1e = max(0, x1 - pad)
                    y1e = max(0, y1 - pad)
                    x2e = min(width, x2 + pad)
                    y2e = min(height, y2 + pad)
                    roi = frame[y1e:y2e, x1e:x2e]

                    if roi.size > 0:
                        action_id, action_conf, probs = self.predict_action(roi)
                        sm_action, sm_conf = self.get_smoothed_action(pid, action_id, action_conf)
                        person["action_id"] = sm_action
                        person["action_conf"] = sm_conf
                        self.person_probs[pid] = probs.astype(np.float32)
                    else:
                        person["action_id"] = 0
                        person["action_conf"] = 1.0
                        self.person_probs[pid] = np.array([1.0, 0.0], dtype=np.float32)

            elapsed = time.time() - start_time
            cur_fps = frame_count / elapsed if elapsed > 0 else 0.0
            self.draw_results(frame, detections, persons, current_second, cur_fps)

            if out is not None:
                out.write(frame)
            if show_realtime:
                cv2.imshow("Action Recognition", frame)

        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
