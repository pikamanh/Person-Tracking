import cv2
from ultralytics import YOLO

class Detection:
    def __init__(self, model_path: str):
        try:
            self.model = YOLO(model_path)    
        except:
            print("Model path is error.")
            return None
        
    def detection_frame(self, frame_path):
        results = self.model(frame_path)

        if results:
            return results
        else:
            print("Not any object has been detected.")
            return None
        
    def detection_video(self, video_path):
        results = self.model(video_path, stream=True)

        if results:
            return results
        else:
            print("Not any object has been detected.")
            return None

if __name__ == "__main__":
    model_path = "models/best.pt"
    test_frame = "test_frame.jpg"
    test_video = "test_video.mp4"
    cap = cv2.VideoCapture("test_video.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    wait_time = int(1000 / fps) if fps > 0 else 1

    detection = Detection(model_path)

    # results = detection.detection_frame(test_frame)
    results = detection.detection_video(test_video)
    for r in results:
        frame_detection = r.plot()
        cv2.imshow("Detection", frame_detection)

        if cv2.waitKey(wait_time) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows