import cv2  # Import OpenCV for computer vision

# ------------------------------
# Function to detect faces
# ------------------------------
def faceBox(faceNet, frame):
    frameHeight = frame.shape[0]  # Get frame height
    frameWidth = frame.shape[1]   # Get frame width

    # Create a blob from the image for DNN processing
    blob = cv2.dnn.blobFromImage(frame, 1.0, (227, 227), [104, 117, 123], swapRB=False)
    faceNet.setInput(blob)        # Set blob as input to face detector
    detection = faceNet.forward() # Run forward pass (face detection)
    bboxs = []                    # List to store bounding boxes

    # Loop over all detections
    for i in range(detection.shape[2]):
        confidence = detection[0, 0, i, 2]  # Confidence score
        if confidence > 0.7:                # Only consider detections above threshold
            # Scale detection box back to original frame size
            x1 = int(detection[0, 0, i, 3] * frameWidth)
            y1 = int(detection[0, 0, i, 4] * frameHeight)
            x2 = int(detection[0, 0, i, 5] * frameWidth)
            y2 = int(detection[0, 0, i, 6] * frameHeight)

            bboxs.append([x1, y1, x2, y2])  # Save bounding box
            # Draw rectangle around detected face
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)

    return frame, bboxs  # Return modified frame and list of faces


# ------------------------------
# Load Pretrained Models
# ------------------------------
faceProto = "opencv_face_detector.pbtxt"         # Face detection config
faceModel = "opencv_face_detector_uint8.pb"      # Face detection weights

ageProto = "age_deploy.prototxt"                 # Age model config
ageModel = "age_net.caffemodel"                  # Age model weights

genderProto = "gender_deploy.prototxt"           # Gender model config
genderModel = "gender_net.caffemodel"            # Gender model weights

# Load the networks using OpenCV's DNN module
faceNet = cv2.dnn.readNet(faceModel, faceProto)
ageNet = cv2.dnn.readNet(ageModel, ageProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)

# Mean values for model normalization
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

# Possible age and gender categories
ageList = ['(0-2)', '(4-6)', '(8-12)', '(15-20)',
           '(25-32)', '(38-43)', '(48-53)', '(60-80)']
genderList = ['Male', 'Female']


# ------------------------------
# Start Webcam Feed
# ------------------------------
video = cv2.VideoCapture(0)  # Open default camera (0)

while True:
    ret, frame = video.read()    # Read a frame from the camera
    if not ret:                  # If frame not read properly, break
        break

    frame, bboxs = faceBox(faceNet, frame)  # Detect faces in frame

    # Process each detected face
    for bbox in bboxs:
        x1, y1, x2, y2 = bbox  # Extract bounding box coordinates

        # Ensure box coordinates are within the frame boundaries
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(frame.shape[1], x2), min(frame.shape[0], y2)

        # Crop the face region from the frame
        face = frame[y1:y2, x1:x2]
        if face.size == 0:  # Skip if the crop is invalid (empty face)
            continue

        # Prepare blob for age & gender networks
        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)

        # Gender prediction
        genderNet.setInput(blob)
        genderPred = genderNet.forward()
        gender = genderList[genderPred[0].argmax()]  # Get highest probability gender

        # Age prediction
        ageNet.setInput(blob)
        agePred = ageNet.forward()
        age = ageList[agePred[0].argmax()]           # Get highest probability age group

        # Create label with gender and age
        label = "{},{}".format(gender, age)
        # Draw label above face
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_PLAIN, 1.2, (255, 255, 255), 2, cv2.LINE_AA)

    # Show output frame
    cv2.imshow("Age-Gender Detector", frame)

    # Exit when 'q' is pressed
    k = cv2.waitKey(1)
    if k == ord('q'):
        break

# Release video capture and close windows
video.release()
cv2.destroyAllWindows()

