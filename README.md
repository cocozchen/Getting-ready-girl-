# ✨ GlowUp — AI-Powered Makeup Recommendations

A web app that analyzes your face and provides personalized makeup recommendations using an **LLM-powered recommendation engine** that can be fine-tuned on your own data.

## Features

- **📸 Webcam Capture** — Take a selfie directly in your browser
- **🤖 AI Face Analysis** — MediaPipe detects your face features locally (eye shape, lip type, skin tone, undertone, eyebrows, face shape) — no API key needed
- **🧠 LLM-Powered Recommendations** — OpenAI GPT-4o-mini generates personalized makeup advice (with rule-based fallback)
- **📚 Trainable Model** — Fine-tune the LLM on your own dataset for even better results
- **💄 Three Makeup Styles** — Choose from Natural, Full Face, or Glam
- **🎯 Personalized Tips** — Get recommendations for foundation, eyes, lips, cheeks, eyebrows, and techniques
- **👍 Feedback System** — Rate recommendations to improve the model over time

## Project Structure

```
├── backend/
│   ├── app.py              # Flask application with API routes
│   ├── config.py           # AWS, OpenAI, and Flask configuration
│   ├── rekognition_service.py  # Legacy Rekognition service (kept for reference)
│   ├── recommender.py      # Rule-based recommendation engine (fallback)
│   ├── llm_service.py      # MediaPipe face detection + OpenAI LLM service
│   ├── models/
│   │   └── face_landmarker.task  # MediaPipe face detection model
│   ├── requirements.txt    # Python dependencies
│   ├── scripts/
│   │   ├── generate_training_data.py  # Generate synthetic training data
│   │   └── fine_tune.py      # Upload and fine-tune the LLM
│   └── data/
│       ├── training_data.jsonl   # Synthetic training dataset
│       └── feedback_data.jsonl   # User feedback for re-training
├── frontend/
│   ├── index.html          # Landing page with webcam capture
│   ├── style-select.html   # Makeup style selection page
│   ├── results.html        # Recommendations display page
│   ├── css/
│   │   └── style.css       # Beauty-themed styling
│   └── js/
│       ├── camera.js       # Webcam access and photo capture
│       └── api.js          # API communication and results rendering
└── README.md
```

## Prerequisites

- **Python 3.8+**
- **OpenAI API Key** (for LLM recommendations — [get one here](https://platform.openai.com))

## Setup

### 1. Install Dependencies

```bash
pip install -r backend/requirements.txt
```

### 2. Configure Environment Variables

```bash
# Windows (PowerShell)
$env:OPENAI_API_KEY = "your-openai-api-key"

# macOS/Linux
export OPENAI_API_KEY="your-openai-api-key"
```

### 3. Run the App

```bash
cd backend
python app.py
```

The app will start at **https://glowup-makeup-recommendations.onrender.com**

## Deploy a Live Website

The GitHub repository link shows the source code; it is not the live app. GitHub Pages cannot run this project's Flask and MediaPipe backend. To publish the complete app, deploy it as a Render web service:

1. Push this repository to GitHub.
2. Sign in to [Render](https://render.com), choose **New → Blueprint**, and connect this repository.
3. Render will read `render.yaml` and build the app with the root `Dockerfile`, which installs the Linux GLES/OpenGL libraries required by MediaPipe's OpenCV dependency. Wait for the deployment to finish, then open the `onrender.com` URL shown in the Render dashboard.
4. To enable OpenAI-generated recommendations, add `OPENAI_API_KEY` under the service's **Environment** settings and redeploy. Without it, the app uses its rule-based recommendations.

The deployed Render URL is the website link to share; it will only exist after the Blueprint has been deployed. The included configuration uses a free Render web service, which may take a little time to wake up after inactivity.

## How to Use

1. **Open** https://glowup-makeup-recommendations.onrender.com in your browser
2. **Click** "Start Camera" and allow camera permissions
3. **Capture** a clear photo of your face
4. **Choose** your preferred makeup style (Natural, Full Face, or Glam)
5. **View** your personalized makeup recommendations

## 🧠 LLM & Fine-Tuning Guide

### How It Works

The app uses **MediaPipe** for local face detection (no API key needed) and **OpenAI GPT-4o-mini** for LLM-powered makeup recommendations. Without an OpenAI API key, it falls back to a rule-based engine. You can fine-tune the model on your own data for even more personalized results.

### Generating Training Data

The app includes a script that generates synthetic training data from the rule-based engine:

```bash
cd backend
python scripts/generate_training_data.py
```

This creates `backend/data/training_data.jsonl` with ~77,760 examples covering all combinations of eye shape, lip type, skin tone, skin undertone, eyebrow shape, face shape, and style.

### Fine-Tuning the Model

Once you have training data, fine-tune the model:

```bash
# Start a fine-tuning job
python scripts/fine_tune.py

# Check status
python scripts/fine_tune.py --status

# List all jobs
python scripts/fine_tune.py --list
```

After fine-tuning completes, set the fine-tuned model ID:

```bash
# Windows (PowerShell)
$env:OPENAI_FINE_TUNED_MODEL = "ft:gpt-4o-mini:...your-model-id..."

# macOS/Linux
export OPENAI_FINE_TUNED_MODEL="ft:gpt-4o-mini:...your-model-id..."
```

### Collecting User Feedback

The app includes a feedback endpoint to collect user ratings for re-training:

```bash
curl -X POST http://localhost:5000/collect-feedback \
  -H "Content-Type: application/json" \
  -d '{
    "rating": "up",
    "face_attributes": {"eye_shape": "Almond", "lip_type": "Balanced", "skin_tone": "Medium", "skin_undertone": "Warm", "eyebrow_shape": "Arched", "face_shape": "Oval"},
    "style": "Natural",
    "recommendations": {...}
  }'
```

Feedback is saved to `backend/data/feedback_data.jsonl` for future re-training.

### Checking Fine-Tuning Status

```bash
curl http://localhost:5000/fine-tune-status
```

Returns the current model configuration, training data status, and feedback count.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Landing page |
| POST | `/analyze` | Analyze photo and get LLM recommendations |
| POST | `/test-recommendations` | Test with mock data (no AWS needed) |
| GET | `/fine-tune-status` | Check LLM and fine-tuning status |
| POST | `/collect-feedback` | Submit user feedback for re-training |

### `/analyze` Request Body

```json
{
  "image": "base64-encoded-image-data",
  "style": "Natural"
}
```

Styles: `Natural`, `Full Face`, `Glam`

### Response

```json
{
  "success": true,
  "engine": "llm",
  "face_attributes": {...},
  "recommendations": {
    "foundation": [...],
    "eyes": [...],
    "lips": [...],
    "cheeks": [...],
    "techniques": [...],
    "face_shape_tips": [...],
    "style": "Natural"
  }
}
```

## Testing Without API Keys

The app works without any API keys using MediaPipe face detection and the rule-based engine:

```bash
curl -X POST http://localhost:5000/test-recommendations \
  -H "Content-Type: application/json" \
  -d '{"style": "Natural"}'
```

## Technologies

- **Backend**: Python, Flask, OpenAI API, MediaPipe, OpenCV
- **Frontend**: HTML5, CSS3, JavaScript (vanilla)
- **AI**: OpenAI GPT-4o-mini (LLM recommendations), MediaPipe Face Landmarker (local face detection)
- **Camera**: WebRTC `getUserMedia` API
- **Fine-Tuning**: OpenAI fine-tuning API with synthetic + user feedback data

## License

MIT
