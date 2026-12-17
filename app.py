import streamlit as st
from streamlit_autorefresh import st_autorefresh
from ultralytics import YOLO
import pickle
import pandas as pd
from gtts import gTTS
import os
import requests
import time

# ===== TELEGRAM CONFIG — unga token idha paste pண்ணுங்க =====
TELEGRAM_TOKEN = "8708300561:AAHAeoGFhsRcedNss0YqiBVHNEzWd43tgWI"
TELEGRAM_CHAT_ID = "1471406182"

def send_telegram_alert(message):
    start = time.time()
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
    try:
        requests.post(url, data=payload)
        latency = time.time() - start
        print(f"✅ Telegram delivery latency: {latency:.3f} seconds")
        return latency
    except Exception as e:
        print(f"Telegram send failed: {e}")
        return None

st.set_page_config(page_title="Railway Safety Monitoring System", page_icon="🚂", layout="centered")

@st.cache_resource
def load_models():
    yolo_model = YOLO('yolov8n.pt')
    with open("models/severity_model.pkl", "rb") as f:
        severity_model = pickle.load(f)
    return yolo_model, severity_model

yolo_model, severity_model = load_models()

alert_messages = {
    "English": {
        "Normal": "No hazard detected. Track is clear.",
        "Low": "Caution. Minor obstacle detected ahead.",
        "Medium": "Warning. Obstacle detected. Reduce speed.",
        "High": "Danger. Obstacle on track. Apply brakes.",
        "Critical": "Critical alert. Immediate stop required."
    },
    "Tamil": {
        "Normal": "ஆபத்து இல்லை. பாதை தெளிவாக உள்ளது.",
        "Low": "எச்சரிக்கை. சிறிய தடை கண்டறியப்பட்டது.",
        "Medium": "எச்சரிக்கை. தடை கண்டறியப்பட்டது. வேகத்தை குறைக்கவும்.",
        "High": "ஆபத்து. தடையை கண்டறியப்பட்டது. பிரேக் போடவும்.",
        "Critical": "அவசர எச்சரிக்கை. உடனடியாக நிறுத்தவும்."
    },
    "Hindi": {
        "Normal": "कोई खतरा नहीं. पटरी साफ है.",
        "Low": "सावधान. मामूली बाधा का पता चला.",
        "Medium": "चेतावनी. बाधा का पता चला. गति कम करें.",
        "High": "खतरा. पटरी पर बाधा. ब्रेक लगाएं.",
        "Critical": "गंभीर चेतावनी. तुरंत रुकें."
    }
}

severity_colors = {
    "Normal": "green", "Low": "blue", "Medium": "orange",
    "High": "red", "Critical": "darkred"
}

# ---- Sidebar: Role Selection ----
st.sidebar.title("🚦 Select View")
role = st.sidebar.radio("Choose device view:", ["📷 Onboard Camera System", "🚂 Driver Device", "🖥️ Control Center"])

if role in ["🚂 Driver Device", "🖥️ Control Center"]:
    st_autorefresh(interval=3000, key="auto_refresh")

if 'latest_alert' not in st.session_state:
    st.session_state['latest_alert'] = None
    st.session_state['latest_severity'] = None
    st.session_state['objects_detected'] = None

# =========================================
# VIEW 1: ONBOARD CAMERA SYSTEM
# =========================================
if role == "📷 Onboard Camera System":
    st.title("📷 Onboard Camera System")
    st.write("Upload a railway front-view image to detect hazards.")

    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
    language = st.selectbox("Alert Language", ["Tamil", "English", "Hindi"])

    if uploaded_file is not None:
        temp_path = "temp_uploaded.jpg"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

        with st.spinner("Analyzing image..."):
            results = yolo_model(temp_path, verbose=False)
            boxes = results[0].boxes
            num_objects = len(boxes)

            if num_objects > 0:
                areas = [(box.xywh[0][2] * box.xywh[0][3]).item() for box in boxes]
                max_idx = areas.index(max(areas))
                main_class = yolo_model.names[int(boxes[max_idx].cls)]
                confidence = float(boxes[max_idx].conf)
                bbox_area = areas[max_idx]
                object_class_encoded = int(boxes[max_idx].cls)
            else:
                main_class = "None"
                confidence, bbox_area, object_class_encoded = 0, 0, 0

            features = pd.DataFrame([[confidence, bbox_area, num_objects, object_class_encoded]],
                                      columns=['confidence', 'bbox_area', 'num_objects', 'object_class_encoded'])
            severity = severity_model.predict(features)[0]
            result_img = results[0].plot()

        st.subheader("🎯 Detection Result")
        st.image(result_img, caption="Detected Objects", channels="BGR", use_container_width=True)
        st.write(f"**Objects detected:** {num_objects} ({main_class})")

        color = severity_colors.get(severity, "black")
        st.markdown(f"### Severity Level: :{color}[{severity}]")

        message = alert_messages[language].get(severity, alert_messages[language]["Normal"])
        st.write(f"**Alert Message ({language}):** {message}")

        st.session_state['latest_alert'] = message
        st.session_state['latest_severity'] = severity
        st.session_state['objects_detected'] = f"{num_objects} ({main_class})"

        # ---- Telegram-க்கு அனுப்பு (latency measure பண்ணி) ----
        latency = send_telegram_alert(f"🚂 RAILWAY SAFETY ALERT\nSeverity: {severity}\nMessage: {message}")

        if latency:
            st.success(f"📡 Alert transmitted to Driver Device, Control Center, and Telegram (delivered in {latency:.3f}s) →")
        else:
            st.warning("⚠️ Telegram delivery failed. Alert still shown on Driver/Control views.")

        if st.button("🔊 Play Voice Alert"):
            lang_codes = {"English": "en", "Tamil": "ta", "Hindi": "hi"}
            tts = gTTS(text=message, lang=lang_codes[language])
            tts.save("app_alert.mp3")
            st.audio("app_alert.mp3")

        os.remove(temp_path)

# =========================================
# VIEW 2: DRIVER DEVICE
# =========================================
elif role == "🚂 Driver Device":
    st.title("🚂 Driver Alert Display")
    st.caption("This simulates the alert screen inside the train driver's cabin. Auto-refreshes every 3 seconds.")

    if st.session_state['latest_alert']:
        color = severity_colors.get(st.session_state['latest_severity'], "black")
        st.markdown(f"## Severity: :{color}[{st.session_state['latest_severity']}]")
        st.write(f"**Objects detected:** {st.session_state['objects_detected']}")
        st.info(f"🔔 {st.session_state['latest_alert']}")
    else:
        st.write("✅ No active alerts. Track is clear.")

# =========================================
# VIEW 3: CONTROL CENTER
# =========================================
elif role == "🖥️ Control Center":
    st.title("🖥️ Traffic Controller Dashboard")
    st.caption("This simulates the control center monitoring screen. Auto-refreshes every 3 seconds.")

    if st.session_state['latest_alert']:
        color = severity_colors.get(st.session_state['latest_severity'], "black")
        st.markdown(f"## Severity: :{color}[{st.session_state['latest_severity']}]")
        st.write(f"**Objects detected:** {st.session_state['objects_detected']}")
        st.info(f"🔔 {st.session_state['latest_alert']}")
        st.write("**Recommended Action:** Coordinate with driver, notify following trains if needed.")
    else:
        st.write("✅ No active alerts. All tracks operating normally.")

st.markdown("---")
st.caption("Project extension of RAISA (Kang et al., 2026) — Lightweight YOLOv8 + Random Forest pipeline.")