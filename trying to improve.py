from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict
import math

class EnhancedDogDetector:
    def __init__(self, model_path='yolov8x.pt'):
        self.model = YOLO(model_path)
        self.detection_history = defaultdict(list)
        self.frame_count = 0
        
        # this function isnt really neecessary as we can just do it with 1 line of code 
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union of two bounding boxes"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Calculate intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    #kind of the same thing as the above one but with a for loop
    def merge_overlapping_boxes(self, detections, iou_threshold=0.3):
        """Merge overlapping detections that likely belong to the same dog"""
        if len(detections) <= 1:
            return detections
        
        merged = []
        used = set()
        
        for i, det1 in enumerate(detections):
            if i in used:
                continue
                
            # Find all detections that overlap with this one
            group = [det1]
            used.add(i)
            
            for j, det2 in enumerate(detections):
                if j in used or i == j:
                    continue
                    
                iou = self.calculate_iou(det1['box'], det2['box'])
                if iou > iou_threshold:
                    group.append(det2)
                    used.add(j)
            
            # Merge the group into a single detection
            if len(group) == 1:
                merged.append(group[0])
            else:
                merged_detection = self.merge_detection_group(group)
                merged.append(merged_detection)
        
        return merged
    

    def merge_detection_group(self, group):
        """Merge a group of overlapping detections"""
        # Calculate weighted average of boxes based on confidence
        total_weight = sum(det['conf'] for det in group)
        
        x1 = sum(det['box'][0] * det['conf'] for det in group) / total_weight
        y1 = sum(det['box'][1] * det['conf'] for det in group) / total_weight
        x2 = sum(det['box'][2] * det['conf'] for det in group) / total_weight
        y2 = sum(det['box'][3] * det['conf'] for det in group) / total_weight
        
        # Use the bounding box that encompasses all detections
        min_x1 = min(det['box'][0] for det in group)
        min_y1 = min(det['box'][1] for det in group)
        max_x2 = max(det['box'][2] for det in group)
        max_y2 = max(det['box'][3] for det in group)
        
        # Use the maximum confidence
        max_conf = max(det['conf'] for det in group)
        
        return {
            'box': [min_x1, min_y1, max_x2, max_y2],
            'conf': max_conf,
            'merged_count': len(group)
        }
    

    #so it applied temoporal smoothing what it does is it stores the detections of the last 5 frames and then it smooths the detections based on the recent history
    # good for predictions where objects are moving
    def apply_temporal_smoothing(self, detections):
        """Apply temporal smoothing to reduce flickering"""
        self.frame_count += 1
        self.detection_history[self.frame_count] = detections        
        frames_to_keep = 5
        old_frames = [f for f in self.detection_history.keys() 
                     if f < self.frame_count - frames_to_keep]
        for frame in old_frames:
            del self.detection_history[frame]
        if len(self.detection_history) >= 3:
            return self.smooth_detections(detections)
        
        return detections
    
    def smooth_detections(self, current_detections):
        """Smooth detections based on recent history"""
        if not current_detections:
            return current_detections
        
        # Get recent detections
        recent_frames = sorted(self.detection_history.keys())[-3:]
        recent_detections = []
        for frame in recent_frames[:-1]:  # Exclude current frame
            recent_detections.extend(self.detection_history[frame])
        
        smoothed = []
        for current_det in current_detections:
            # Find matching detection in recent history
            best_match = None
            best_iou = 0
            
            for recent_det in recent_detections:
                iou = self.calculate_iou(current_det['box'], recent_det['box'])
                if iou > best_iou and iou > 0.5:
                    best_iou = iou
                    best_match = recent_det
            
            if best_match:
                # Smooth the bounding box
                alpha = 0.7  # Smoothing factor
                smoothed_box = [
                    alpha * current_det['box'][0] + (1-alpha) * best_match['box'][0],
                    alpha * current_det['box'][1] + (1-alpha) * best_match['box'][1],
                    alpha * current_det['box'][2] + (1-alpha) * best_match['box'][2],
                    alpha * current_det['box'][3] + (1-alpha) * best_match['box'][3]
                ]
                
                smoothed.append({
                    'box': smoothed_box,
                    'conf': current_det['conf'],
                    'smoothed': True
                })
            else:
                smoothed.append(current_det)
        
        return smoothed
    

    #same detection code as the previous file but with some changes
    def detect_dogs(self, frame):
        """Main detection method with all enhancements"""
        original_frame = frame.copy()
        
        detections = []
        
        results1 = self.model(frame, 
                             conf=0.15,         
                             iou=0.2,             
                             imgsz=1280,
                             augment=True,
                             agnostic_nms=False,  
                             max_det=50)         
        
        height, width = frame.shape[:2]
        scale_factor = 1.5
        upscaled = cv2.resize(frame, (int(width * scale_factor), int(height * scale_factor)), 
                             interpolation=cv2.INTER_CUBIC)
        
        results2 = self.model(upscaled,
                             conf=0.15,
                             iou=0.2,
                             imgsz=1280,
                             augment=True,
                             agnostic_nms=False,
                             max_det=50)
        
        for results, scale in [(results1, 1.0), (results2, 1/scale_factor)]:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                label = self.model.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                
                if label == "dog":
                    if scale != 1.0:
                        x1, y1, x2, y2 = x1 * scale, y1 * scale, x2 * scale, y2 * scale
                    
                    detections.append({
                        'box': [x1, y1, x2, y2],
                        'conf': conf,
                        'scale': scale
                    })
        
        detections = self.remove_duplicates(detections)
        
        detections = self.merge_overlapping_boxes(detections, iou_threshold=0.3)
        
        detections = self.apply_temporal_smoothing(detections)
        
        return detections
    
    def remove_duplicates(self, detections, iou_threshold=0.7):
        """Remove duplicate detections with high IoU"""
        if len(detections) <= 1:
            return detections
        
        detections.sort(key=lambda x: x['conf'], reverse=True)
        
        filtered = []
        for det in detections:
            is_duplicate = False
            for filtered_det in filtered:
                if self.calculate_iou(det['box'], filtered_det['box']) > iou_threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                filtered.append(det)
        
        return filtered

def main():
    detector = EnhancedDogDetector('yolov8x.pt')
    cap = cv2.VideoCapture("videoplayback.mp4")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        detections = detector.detect_dogs(frame)
        
        for i, detection in enumerate(detections):
            x1, y1, x2, y2 = map(int, detection['box'])
            conf = detection['conf']
            
            if detection.get('merged_count', 1) > 1:
                color = (255, 0, 255)  
                label_extra = f" (merged {detection['merged_count']})"
            elif detection.get('smoothed', False):
                color = (0, 255, 255)
                label_extra = " (smoothed)"
            else:
                color = (0, 255, 0)   
                label_extra = ""
            
            box_area = (x2 - x1) * (y2 - y1)
            thickness = 1 if box_area < 3000 else 2
            font_scale = 0.4 if box_area < 3000 else 0.6
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            label = f"Doggy {conf:.2f}{label_extra}"
            cv2.putText(frame, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        
        info_text = f"Doggy detected: {len(detections)}"
        cv2.putText(frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow("Enhanced Dog Detection", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()