import streamlit as st
import cv2
import os
import json
from datetime import datetime
from PIL import Image
import google.generativeai as genai


st.title("🤖 Live Object Detection & Description (Google Gemini)")

# Set Google API key
os.environ["GOOGLE_API_KEY"] = "AIzaSy**********nwM9_pUOqyUL*****boYNT0khXHB0"
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

st.text("Start your webcam and Google Gemini will describe objects/actions in real-time.")

# Streamlit placeholders
video_placeholder = st.empty()
info_placeholder = st.empty()
status_placeholder = st.empty()

# Create JSON file to save AI responses
os.makedirs("ai_responses", exist_ok=True)
json_file_path = "ai_responses/live_ai_responses.json"

# Initialize JSON file if not exists
if not os.path.exists(json_file_path):
    with open(json_file_path, "w") as f:
        json.dump([], f)

if st.button("Start Live Camera"):
    cap = cv2.VideoCapture(0)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 20

    model = genai.GenerativeModel("gemini-2.0-flash")
    status_placeholder.text("🎥 Camera started. AI is detecting objects...")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                status_placeholder.text("⚠️ Failed to capture frame.")
                break

            # Display live video in Streamlit
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB")

            # Convert frame to bytes for Gemini
            _, buf = cv2.imencode(".jpg", frame)
            image_bytes = buf.tobytes()

            # Every few frames, get AI description
            if datetime.now().second % 30 == 0:  # check every 3 seconds
                try:
                    response = model.generate_content(
                        [
                            "Describe everything visible in this frame in detail, including objects, people, and actions.",
                            {"mime_type": "image/jpeg", "data": image_bytes},
                        ]
                    )
                    desc = response.text
                    info_placeholder.text(f"🧠 AI Description: {desc}")

                    # Save response to JSON
                    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    entry = {
                        "timestamp": timestamp,
                        "description": desc
                    }

                    with open(json_file_path, "r+") as f:
                        data = json.load(f)
                        data.append(entry)
                        f.seek(0)
                        json.dump(data, f, indent=4)

                except Exception as e:
                    info_placeholder.text(f"Error: {e}")

            # Stop condition (Streamlit rerun breaks loop)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        status_placeholder.text("🛑 Camera stopped manually.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        status_placeholder.text(f"✅ Camera released. Responses saved in {json_file_path}")

