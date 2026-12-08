# Weather Chatbot

Weather Chatbot is an NLP-powered conversational weather assistant for Indian cities. It answers natural-language questions about historical weather records and provides model-based next-day predictions using the latest record available for a city in the bundled dataset.

## Features

- Natural-language intent classification using TF-IDF and Logistic Regression.
- Historical weather lookup by city and date.
- Weather responses for temperature, rainfall, humidity and wind.
- Next-day model predictions for maximum temperature, minimum temperature, rainfall, relative humidity and wind speed.
- Voice input through SpeechRecognition and Google's online speech recognition service.
- Optional spoken answers through gTTS.
- Quick city snapshot in the Streamlit sidebar.

## Project files

```text
Weather-Chatbot/
├── app.py
├── weather_backend.zip
├── requirements.txt
├── README.md
└── .gitignore
```

The deployed app uses the serialized objects in `weather_backend.zip`. The source CSV files and notebook are useful for project documentation but are not required at runtime because the required data and trained objects are bundled in the backend.

## Run locally

Use Python **3.13** to match the environment recorded in the project notebook.

1. Put `app.py`, `requirements.txt` and `weather_backend.zip` in the same folder.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `README.md` and `weather_backend.zip` to the root of a GitHub repository.
2. In Streamlit Community Cloud, create a new app and select that repository.
3. Set the main file path to `app.py`.
4. Select Python 3.13 in advanced settings if available.
5. Deploy and inspect the app logs if dependency installation or backend loading fails.

Keep `weather_backend.zip` in the repository root next to `app.py`. Upload the actual ZIP binary; do not edit it using GitHub's text editor.

## NLP model evaluation

The notebook reports **94.59% intent-classification accuracy** on its held-out test split of 74 questions (295 training questions). This is the intent classifier's test accuracy, not a guarantee that every end-to-end chatbot response is correct.

The intent model uses a TF-IDF vectorizer with word n-grams from 1 to 3, followed by Logistic Regression.

## Weather prediction evaluation

The notebook reports the following results on 33,350 chronological test records using 28 input features:

| Prediction target | MAE | RMSE | R² |
|---|---:|---:|---:|
| Maximum temperature | 1.3753 | 1.8747 | 0.9153 |
| Minimum temperature | 1.0308 | 1.3984 | 0.9599 |
| Precipitation | 3.2725 | 8.7654 | 0.1689 |
| Relative humidity | 5.8455 | 7.8694 | 0.8243 |
| Wind speed | 2.7368 | 3.5298 | 0.4799 |

Rainfall prediction has relatively weak explanatory performance (R² 0.1689), and wind speed performance is more moderate (R² 0.4799). Treat these outputs as experimental estimates, not official weather warnings or safety guidance.

## Important forecasting limitation

The notebook's `predict_tomorrow(city)` function finds the latest available weather row for that city and predicts the following calendar day. It does **not** fetch current weather or calculate tomorrow from today's real-world date. For example, the saved notebook output predicts 31 October 2026 because that is the day after the latest record used in that run.

This application does not use a live weather API. Historical answers are limited to dates available in the bundled dataset.

## Voice features

Voice input uses SpeechRecognition with Google's online speech recognition service. Text-to-speech uses gTTS. These features require internet access and may be unavailable if the external services cannot be reached. Text chat and backend predictions do not require voice features.

## Dependency versions

The notebook records this environment:

- Python 3.13.18
- Streamlit 1.68.0
- NumPy 2.4.6
- Pandas 2.2.3
- scikit-learn 1.6.1
- dill 0.4.1
- SpeechRecognition 3.18.0
- gTTS 2.5.4

The pinned `requirements.txt` follows those recorded versions because the backend contains serialized scikit-learn objects. Matching the training environment is important for pickle compatibility.

## Security note

The backend is a Python pickle/dill file. Only load a backend archive that you created and trust. Deserializing an untrusted pickle can execute arbitrary code.
