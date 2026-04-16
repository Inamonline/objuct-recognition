import cv2
import face_recognition
import pickle
import os
import numpy as np

# File to store known faces
DATA_FILE = "known_faces.pkl"

def load_data():
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Error loading data: {e}")
            return [], []
    return [], []

def save_data(known_face_encodings, known_face_names):
    try:
        with open(DATA_FILE, "wb") as f:
            pickle.dump((known_face_encodings, known_face_names), f)
    except Exception as e:
        print(f"Error saving data: {e}")

def main():
    known_face_encodings, known_face_names = load_data()

    # Initialize webcam
    video_capture = cv2.VideoCapture(0)

    if not video_capture.isOpened():
        print("Error: Could not open webcam.")
        print("Note: If you are running in a headless environment, webcam access will not work.")
        return

    print("Face Recognition Program Started")
    print("Commands:")
    print("  'n' - Name an unknown face detected in the frame")
    print("  'q' - Quit the program")

    while True:
        # Grab a single frame of video
        ret, frame = video_capture.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Resize frame of video to 1/4 size for faster face recognition processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

        # Convert the image from BGR color (which OpenCV uses) to RGB color (which face_recognition uses)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Find all the faces and face encodings in the current frame of video
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            # See if the face is a match for the known face(s)
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"

            # Use the known face with the smallest distance to the new face
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

            face_names.append(name)

        # Display the results
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            # Scale back up face locations since the frame we detected in was scaled to 1/4 size
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Draw a box around the face
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)

            # Draw a label with a name below the face
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

        # Display the resulting image
        cv2.imshow('Face Recognition - Press Q to Quit, N to Name', frame)

        # Hit 'q' on the keyboard to quit!
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('n'):
            if face_encodings:
                # Try to name the first unknown face found
                for i, name in enumerate(face_names):
                    if name == "Unknown":
                        # We need to handle input. In a GUI, this might be tricky,
                        # but we'll use console input for simplicity.
                        print("Unknown face detected! Enter name in the terminal.")
                        new_name = input("Enter name for the detected face: ")
                        if new_name.strip():
                            known_face_encodings.append(face_encodings[i])
                            known_face_names.append(new_name.strip())
                            save_data(known_face_encodings, known_face_names)
                            print(f"Success: '{new_name}' has been added.")
                        break
                else:
                    print("No unknown faces found in this frame.")
            else:
                print("No faces detected in the frame.")

    # Release handle to the webcam
    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
