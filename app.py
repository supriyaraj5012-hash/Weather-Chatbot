import io
import os
import re
import tempfile
import zipfile
from datetime import datetime

import dill
import numpy as np
import pandas as pd
import streamlit as st
import speech_recognition as sr
from gtts import gTTS


# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Weather Chatbot",
    page_icon="🌦️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .banner {
            background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%);
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            color: white;
            margin-bottom: 1rem;
        }
        .banner h1 { margin: 0; font-size: 1.8rem; }
        .banner p { margin: 0.3rem 0 0; color: #dbeafe; font-size: 0.95rem; }
    </style>
    <div class="banner">
        <h1>🌦️ Weather Chatbot — Conversational Weather Assistant</h1>
        <p>Natural-language weather questions, historical weather lookup and ML-based next-day predictions for Indian cities.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. LOAD THE TRUSTED BACKEND ARCHIVE
# ---------------------------------------------------------
@st.cache_resource
def load_backend():
    zip_path = "weather_backend.zip"
    pkl_path = "weather_backend.pkl"

    if os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, "r") as archive:
            candidates = [
                name for name in archive.namelist()
                if name.lower().endswith(".pkl")
                and not name.startswith("__MACOSX/")
            ]
            if not candidates:
                raise FileNotFoundError(
                    "weather_backend.zip does not contain a .pkl file."
                )

            preferred = next(
                (
                    name for name in candidates
                    if os.path.basename(name) == "weather_backend.pkl"
                ),
                candidates[0],
            )
            with archive.open(preferred, "r") as backend_file:
                data = dill.load(io.BytesIO(backend_file.read()))

    elif os.path.exists(pkl_path):
        with open(pkl_path, "rb") as backend_file:
            data = dill.load(backend_file)

    else:
        raise FileNotFoundError(
            "Backend not found. Put weather_backend.zip in the same "
            "repository folder as app.py."
        )

    required_keys = {
        "weather_df",
        "cities_df",
        "prediction_df",
        "intent_model",
        "final_models",
        "required_features",
        "extract_date",
        "get_weather_data",
        "predict_tomorrow",
        "chatbot_response",
    }

    if not isinstance(data, dict):
        raise TypeError("The backend file must contain a dictionary.")

    missing = required_keys.difference(data.keys())
    if missing:
        raise KeyError(
            "Backend is missing required objects: "
            + ", ".join(sorted(missing))
        )

    # The notebook serializes functions together with their globals.
    # Reconnect those functions to the objects loaded from this backend.
    shared_globals = {
        "os": os,
        "re": re,
        "datetime": datetime,
        "pd": pd,
        "np": np,
        **data,
    }

    for obj in data.values():
        if callable(obj) and hasattr(obj, "__globals__"):
            obj.__globals__.update(shared_globals)

    return data


try:
    backend = load_backend()
except Exception as exc:
    st.error("Weather Chatbot could not load its weather backend.")
    st.exception(exc)
    st.stop()

chatbot_response = backend["chatbot_response"]
get_weather_data = backend["get_weather_data"]
predict_tomorrow = backend["predict_tomorrow"]
cities_df = backend["cities_df"]
weather_df = backend["weather_df"]

available_cities = sorted(
    cities_df["city"].dropna().astype(str).unique().tolist()
)

if not available_cities:
    st.error("No cities were found in the backend.")
    st.stop()


# ---------------------------------------------------------
# 3. VOICE INPUT AND OUTPUT HELPERS
# ---------------------------------------------------------
def transcribe_audio(audio_file):
    recognizer = sr.Recognizer()
    recognizer.dynamic_energy_threshold = True
    recognizer.energy_threshold = 150

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav:
        tmp_wav.write(audio_file.getvalue())
        tmp_path = tmp_wav.name

    try:
        with sr.AudioFile(tmp_path) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.3)
            audio_data = recognizer.record(source)
            return recognizer.recognize_google(
                audio_data,
                language="en-IN",
            )
    except sr.UnknownValueError:
        return None
    except sr.RequestError as exc:
        st.error(f"Speech recognition service request failed: {exc}")
        return None
    except Exception as exc:
        st.warning(f"Voice input error: {exc}")
        return None
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def text_to_speech_bytes(text):
    clean_text = (
        text.replace("°C", " degrees Celsius")
        .replace("mm", " millimeters")
        .replace("km/h", " kilometers per hour")
    )

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_mp3:
        tmp_path = tmp_mp3.name

    try:
        gTTS(text=clean_text, lang="en").save(tmp_path)
        with open(tmp_path, "rb") as audio_file:
            return audio_file.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def skyquery_branding(reply):
    """Replace the notebook's former display name in serialized responses."""
    return str(reply).replace("WeatherGPT Lite", "Weather Chatbot").replace("SkyQuery", "Weather Chatbot")


# ---------------------------------------------------------
# 4. SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Assistant Controls")
    enable_tts = st.toggle(
        "🔊 Read answers aloud",
        value=False,
        help="Uses gTTS. Internet access is required.",
    )

    st.divider()
    st.subheader("🎙️ Ask by Voice")
    audio_input = st.audio_input("Record a weather question")

    st.divider()
    st.subheader("📍 Quick City Snapshot")
    selected_city = st.selectbox("Choose a city", available_cities)

    if st.button("View Latest & Next-day Report", use_container_width=True):
        st.session_state["snapshot_city"] = selected_city

    if "snapshot_city" in st.session_state:
        city = st.session_state["snapshot_city"]
        with st.expander(f"Report: {city}", expanded=True):
            st.text(skyquery_branding(get_weather_data(city)).strip())
            st.markdown("---")
            st.text(skyquery_branding(predict_tomorrow(city)).strip())

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Chat cleared! Ask me about temperature, rainfall, "
                    "humidity, wind, historical dates or the model's "
                    "next-day prediction."
                ),
            }
        ]
        st.rerun()


# ---------------------------------------------------------
# 5. CHAT INTERFACE
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! I am **Weather Chatbot**. Ask me questions such as "
                "*'Will it rain in Delhi tomorrow?'*, "
                "*'What was the humidity in Pune on 2024-08-20?'* "
                "or *'Give me the complete weather report for Jaipur.'*"
            ),
        }
    ]

st.caption("💡 Try one of these sample questions:")
sample_questions = [
    "Will it rain in Delhi tomorrow?",
    "What is the temperature in Mumbai?",
    "How windy was Chennai on 2025-01-10?",
    "What was the humidity in Pune on 2024-08-20?",
    "Give me the complete weather report for Jaipur.",
]

columns = st.columns(len(sample_questions))
triggered_prompt = None

for index, question in enumerate(sample_questions):
    if columns[index].button(
        question,
        key=f"sample_{index}",
        use_container_width=True,
    ):
        triggered_prompt = question

if audio_input is not None:
    audio_bytes = audio_input.getvalue()
    if (
        len(audio_bytes) > 0
        and st.session_state.get("last_audio") != audio_bytes
    ):
        st.session_state["last_audio"] = audio_bytes
        with st.spinner("Transcribing your voice question..."):
            spoken_text = transcribe_audio(audio_input)

        if spoken_text:
            st.toast(f"Heard: {spoken_text}", icon="🎙️")
            triggered_prompt = spoken_text
        else:
            st.warning(
                "Audio was captured, but the speech was not clear. "
                "Please try recording again."
            )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("audio"):
            st.audio(message["audio"], format="audio/mp3")

user_input = st.chat_input(
    "Ask a weather question, for example: Will it rain in Delhi tomorrow?"
)
final_prompt = triggered_prompt or user_input

if final_prompt:
    st.session_state.messages.append(
        {"role": "user", "content": final_prompt}
    )

    with st.chat_message("user"):
        st.markdown(final_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Weather Chatbot is preparing your answer..."):
            try:
                bot_reply = skyquery_branding(
                    chatbot_response(final_prompt)
                ).strip()
            except Exception as exc:
                st.error(f"Sorry, I could not process that question: {exc}")
                bot_reply = (
                    "I encountered an error while processing that question. "
                    "Please try rephrasing it."
                )

        formatted_reply = bot_reply.replace("\n", "  \n")
        st.markdown(formatted_reply)

        audio_out = None
        if enable_tts:
            try:
                audio_out = text_to_speech_bytes(bot_reply)
                st.audio(audio_out, format="audio/mp3")
            except Exception as exc:
                st.warning(
                    "Text-to-speech could not generate audio. "
                    f"Please check the internet connection. Details: {exc}"
                )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": formatted_reply,
            "audio": audio_out,
        }
    )


# ---------------------------------------------------------
# 6. MODEL AND DATASET NOTES
# ---------------------------------------------------------
with st.expander("About SkyQuery and its data"):
    st.write(
        "Weather Chatbot answers questions using the weather records and trained "
        "models bundled with this project. Its next-day prediction is for "
        "the day after the latest available record for the selected city "
        "in the dataset. It is not a live forecast for the current date."
    )
    st.write(
        "Speech recognition and text-to-speech use online services and "
        "therefore require an internet connection."
    )
