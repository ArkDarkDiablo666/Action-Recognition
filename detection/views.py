from rest_framework.views import APIView
from rest_framework.response import Response
import cv2, base64, numpy as np
from .rtdetr_system import RTDETRActionSystem

# Load model 1 lần khi server start
action_model_path = r"F:\Action and audio\ava_violence_detector_efficientnetv2.pth"
system = RTDETRActionSystem(action_model_path, num_classes=2)

class ActionDetectAPI(APIView):
    def post(self, request):
        try:
            img_data = request.data.get("image")
            if not img_data:
                return Response({"error": "No image provided"}, status=400)

            # decode base64 -> frame
            img_bytes = base64.b64decode(img_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            detections = system.detect_objects(frame)
            persons = system.track_persons(detections, current_second=0)

            results = []
            for p in persons:
                x1, y1, x2, y2 = p["bbox"]
                roi = frame[y1:y2, x1:x2]
                action_id, conf, _ = system.predict_action(roi)
                results.append({
                    "person_id": p["person_id"],
                    "bbox": p["bbox"],
                    "action": system.action_classes[action_id],
                    "confidence": conf
                })

            return Response({"results": results})

        except Exception as e:
            return Response({"error": str(e)}, status=500)
