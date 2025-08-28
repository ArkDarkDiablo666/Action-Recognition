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
        self.rtdetr = RTDETR("rtdetr-l.pt")
        if self.device.type == "cuda":
            self.rtdetr.model.half()  # FP16 cho GPU

        # --- EfficientNetV2 (2 lớp: normal/violent) ---
        print("Loading EfficientNetV2 action model...")
        self.action_model = models.efficientnet_v2_s(weights=None)
        self.action_model.classifier[1] = nn.Linear(
            self.action_model.classifier[1].in_features, num_classes
        )
        self.action_model.load_state_dict(
            torch.load(action_model_path, map_location=self.device)
        )
        self.action_model = self.action_model.to(self.device).eval()
        if self.device.type == "cuda":
            self.action_model.half()  # FP16 cho GPU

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
            "person",
            "bicycle",
            "car",
            "motorcycle",
            "airplane",
            "bus",
            "train",
            "truck",
            "boat",
            "traffic light",
            "fire hydrant",
            "stop sign",
            "parking meter",
            "bench",
            "bird",
            "cat",
            "dog",
            "horse",
            "sheep",
            "cow",
            "elephant",
            "bear",
            "zebra",
            "giraffe",
            "backpack",
            "umbrella",
            "handbag",
            "tie",
            "suitcase",
            "frisbee",
            "skis",
            "snowboard",
            "sports ball",
            "kite",
            "baseball bat",
            "baseball glove",
            "skateboard",
            "surfboard",
            "tennis racket",
            "bottle",
            "wine glass",
            "cup",
            "fork",
            "knife",
            "spoon",
            "bowl",
            "banana",
            "apple",
            "sandwich",
            "orange",
            "broccoli",
            "carrot",
            "hot dog",
            "pizza",
            "donut",
            "cake",
            "chair",
            "couch",
            "potted plant",
            "bed",
            "dining table",
            "toilet",
            "tv",
            "laptop",
            "mouse",
            "remote",
            "keyboard",
            "cell phone",
            "microwave",
            "oven",
            "toaster",
            "sink",
            "refrigerator",
            "book",
            "clock",
            "vase",
            "scissors",
            "teddy bear",
            "hair drier",
            "toothbrush",
        ]

        # --- Tracking + history ---
        self.person_tracker = {}  # id -> bbox
        self.person_actions = defaultdict(lambda: deque(maxlen=5))  # (class_id, conf)
        self.person_last_seen = {}  # id -> second
        self.person_probs = {}  # id -> np.array([p_normal, p_violent])

        # --- Ngưỡng/tham số ---
        self.tracking_threshold = 100  # khoảng cách match bbox
        self.action_threshold = 0.01  # chỉ dùng cho smoothing (nếu cần)
        self.violence_prob_threshold = 0.0040  # NGƯỠNG QUYẾT ĐỊNH TÔ ĐỎ: p_violent >= 0.001

    # ---------------- Detection ----------------
    def detect_objects(self, frame, conf_threshold=0.5):
        results = self.rtdetr(frame, conf=conf_threshold, verbose=False)
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                    if conf >= conf_threshold:
                        detections.append(
                            {
                                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                                "confidence": conf,
                                "class_id": cls,
                                "class_name": self.coco_classes[cls],
                            }
                        )
        return detections

    # ---------------- Action prediction ----------------
    def predict_action(self, roi):
        """Trả về (pred_id, pred_conf, probs_np) với probs[0]=normal, probs[1]=violent"""
        if roi is None or roi.size == 0:
            return 0, 1.0, np.array([1.0, 0.0], dtype=np.float32)

        try:
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            input_tensor = self.action_transform(roi_rgb).unsqueeze(0).to(self.device)
            if self.device.type == "cuda":
                input_tensor = input_tensor.half()

            with torch.no_grad():
                outputs = self.action_model(input_tensor)
                probs = torch.softmax(outputs, dim=1).float().cpu().numpy()[0]

            # Đảm bảo số hợp lệ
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
        persons = [d for d in detections if d["class_name"] == "person"]

        # remove stale (>3s)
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
        return ( (x1 + x2) // 2, (y1 + y2) // 2 )

    def get_smoothed_action(self, person_id, current_action, current_conf):
        # vẫn giữ smoothing nếu bạn muốn dùng ở nơi khác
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
        Sửa logic tính p_violent và điều kiện phân loại màu
        """
        violence_detected = False
        violence_count = 0

        # Vẽ object khác (không phải person)
        for det in detections:
            if det["class_name"] != "person":
                x1, y1, x2, y2 = det["bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)
                label = f"{det['class_name']}: {det['confidence']:.2f}"
                sz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                cv2.rectangle(frame, (x1, y1 - 20), (x1 + sz[0], y1), (255, 0, 0), -1)
                cv2.putText(frame, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Vẽ person + tỉ lệ
        for p in persons:
            x1, y1, x2, y2 = p["bbox"]
            pid = p["person_id"]
            probs = self.person_probs.get(pid, np.array([1.0, 0.0], dtype=np.float32))
            
            # SỬA: Tính p_normal và p_violent đúng
            p_normal = float(probs[0])      # index 0 = normal
            p_violent = float(probs[1])     # index 1 = violent (không phải 1-probs[0])
            
            # SỬA: Logic phân loại hợp lý hơn
            # Dựa trên ngưỡng p_violent thay vì p_normal >= 0.98
            violence_threshold = 0.003  # hoặc self.violence_prob_threshold
            is_violent = (p_violent >= violence_threshold)
            
            if is_violent:
                color = (0, 0, 255)   # đỏ
                thick = 3
                violence_detected = True
                violence_count += 1
            else:
                color = (0, 255, 0)   # xanh
                thick = 2

            # Khung
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

            # Nhãn: Normal/Violent với giá trị đúng
            label = f"Normal: {p_normal:.4f}, Violent: {p_violent:.4f}"
            sz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(frame, (x1, y1 - 25), (x1 + sz[0] + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            

            print(f"Person {pid}: Normal={p_normal:.4f}, Violent={p_violent:.4f}, Color={'RED' if is_violent else 'GREEN'}")

        # Panel thông tin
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

    # ---------------- Main loop ----------------
    def process_video(self, video_path, output_path=None, show_realtime=True):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}")
            return

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
        print(f"Duration: {total_frames / max(1, fps):.1f} seconds")

        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        start_time = time.time()
        last_action_time = 0.0
        action_interval = 1.0
        paused = False

        print("Starting continuous action recognition...")
        print("Press 'q' to quit, 'SPACE' to pause")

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

            # Detection (mỗi frame)
            detections = self.detect_objects(frame, conf_threshold=0.5)
            persons = self.track_persons(detections, current_second)

            # Action (mỗi giây)
            if (now - last_action_time) >= action_interval and persons:
                last_action_time = now
                for person in persons:
                    x1, y1, x2, y2 = person["bbox"]
                    pid = person["person_id"]

                    # crop + padding
                    pad = 20
                    x1e = max(0, x1 - pad)
                    y1e = max(0, y1 - pad)
                    x2e = min(width, x2 + pad)
                    y2e = min(height, y2 + pad)
                    roi = frame[y1e:y2e, x1e:x2e]

                    if roi.size > 0:
                        action_id, action_conf, probs = self.predict_action(roi)
                        # giữ smoothing nếu muốn dùng nơi khác
                        sm_action, sm_conf = self.get_smoothed_action(pid, action_id, action_conf)
                        person["action_id"] = sm_action
                        person["action_conf"] = sm_conf
                        self.person_probs[pid] = probs.astype(np.float32)
                    else:
                        person["action_id"] = 0
                        person["action_conf"] = 1.0
                        self.person_probs[pid] = np.array([1.0, 0.0], dtype=np.float32)
            else:
                # giữ lại xác suất gần nhất; nếu chưa có thì coi là normal
                for person in persons:
                    pid = person["person_id"]
                    if pid not in self.person_probs:
                        self.person_probs[pid] = np.array([1.0, 0.0], dtype=np.float32)
                    if pid in self.person_actions and self.person_actions[pid]:
                        last_a, last_c = self.person_actions[pid][-1]
                        person["action_id"] = last_a
                        person["action_conf"] = last_c
                    else:
                        person["action_id"] = 0
                        person["action_conf"] = 1.0

            # Vẽ + ghi/hiển thị
            elapsed = time.time() - start_time
            cur_fps = frame_count / elapsed if elapsed > 0 else 0.0
            self.draw_results(frame, detections, persons, current_second, cur_fps)

            if out is not None:
                out.write(frame)
            if show_realtime:
                cv2.imshow("Continuous Action Recognition", frame)

            # log theo định kỳ
            if fps > 0 and frame_count % (fps * 5) == 0:
                progress = (frame_count / max(1, total_frames)) * 100
                print(
                    f"Progress: {progress:.1f}% - Time: {current_second:.1f}s - "
                    f"FPS: {cur_fps:.1f} - Active persons: {len(self.person_tracker)}"
                )

        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()

        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0.0
        print("\n=== PROCESSING SUMMARY ===")
        print(f"Total frames processed: {frame_count}")
        print(f"Video duration: {frame_count / max(1, fps):.1f} seconds")
        print(f"Processing time: {total_time:.2f} seconds")
        print(f"Average FPS: {avg_fps:.2f}")
        print(f"Total persons tracked: {len(self.person_tracker)}")


def main():
    action_model_path = r"F:\Action and audio\ava_violence_detector_efficientnetv2.pth"
    if not os.path.exists(action_model_path):
        print(f"Error: Model file not found at {action_model_path}")
        return

    print("Initializing RT-DETR + EfficientNetV2 system...")
    system = RTDETRActionSystem(action_model_path, num_classes=2)

    video_path = r"D:\video.mp4"
    output_path = r"D:\output_continuous_action.mp4"
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return

    system.process_video(
        video_path=video_path,
        output_path=output_path,
        show_realtime=True,
    )


if __name__ == "__main__":
    main()
