from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO('yolov8x.pt')  #bugger model thatn yolov8n
# Load your video
cap = cv2.VideoCapture("videoplayback.mp4")

original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

target_width = 1280 #multiple of 32
target_height = 720 #multiple of 32 alwaysssss

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Store original frame for display
    display_frame = frame.copy()
    
    # so here we can do upscalling for better predicton for small dogs or farway dogs but it would take more computational power
    #so for now we are skipping it
    if frame.shape[1] < target_width:
        scale_factor = target_width / frame.shape[1]
        new_width = int(frame.shape[1] * scale_factor)
        new_height = int(frame.shape[0] * scale_factor)
        frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

    #adding parameters to our model so that we can detect better but zaadda computational power
    results = model(frame, 
                   conf=0.20,      # confidence batata hai ki this image is this percent dog or your object
                #    iou=0.45,       #just tells us ki how much overlap hai bw 2 boxes
                   imgsz=1280,     # Higher input resolution should me multiple of 32 
                   augment=True,   # TTA kinda like data augmentation
                   agnostic_nms=True)[0]
    
    # Calculate scaling factors for bounding boxes
    scale_x = display_frame.shape[1] / frame.shape[1]
    scale_y = display_frame.shape[0] / frame.shape[0]
    
    dogs_detected = 0
    
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        if label == "dog":
            dogs_detected += 1
            
            # Scale bounding box coordinates back to original frame size
            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)
            x2 = int(x2 * scale_x)
            y2 = int(y2 * scale_y)
            
            # Calculate box area to adjust visualization based on size
            box_area = (x2 - x1) * (y2 - y1)
            
            # Adjust thickness and font size based on detection size
            if box_area < 2000:  # Small detection (distant dog)
                thickness = 1
                font_scale = 0.4
                color = (0, 255, 255)  # Yellow for small detections
            else:
                thickness = 2
                font_scale = 0.6
                color = (0, 255, 0)    # Green for larger detections
            
            # Draw bounding box
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, thickness)
            
            # Put label and confidence
            label_text = f"{label} {conf:.2f}"
            cv2.putText(display_frame, label_text, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    
    if dogs_detected > 0:
        print(f"Dogs detected: {dogs_detected}")
    
    # Display the frame
    cv2.imshow("Enhanced YOLOv8 Dog Detection", display_frame)
    
    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()