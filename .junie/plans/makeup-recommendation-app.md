---
sessionId: session-261121-114522-1aye
---

# Requirements

### Validation Approach
Since this is a web app with external API dependencies, validation will focus on:
- Verifying the Flask backend starts and serves routes correctly.
- Testing the frontend camera capture and photo upload flow.
- Confirming the recommendation engine returns valid results for different face attributes and styles.

### Key Scenarios
1. **Happy path**: User takes a photo → selects "Natural" → receives makeup recommendations.
2. **Style switch**: User takes a photo → selects "Glam" → receives different (bolder) recommendations.
3. **No face detected**: User uploads a photo without a face → sees an error message and can retry.
4. **All three styles**: Verify that Natural, Full Face, and Glam each produce distinct recommendations.

### Edge Cases
- Camera permission denied by browser.
- Poor lighting causing face detection failure.
- Multiple faces in the photo (use the largest/most prominent face).
- Rekognition API timeout or rate limit.

### Test Changes
- Manual testing of the full user flow in a browser.
- Mock Rekognition responses to test the recommendation engine without API calls.

# Delivery Steps

### ✓ Step 1: Set up Flask backend and project structure
Create the Python Flask backend with project structure, configuration, and basic routes.
- Create `backend/` directory with `app.py`, `config.py`, `rekognition_service.py`, and `recommender.py`.
- Set up Flask app with routes: `POST /analyze` for photo analysis and `GET /` serving the frontend.
- Configure Amazon Rekognition credentials in `config.py` (using environment variables for API keys).
- Create `frontend/` directory with `index.html`, `style-select.html`, `results.html`, `css/style.css`, and `js/camera.js`, `js/api.js`.
- Ensure the Flask app can be started with `python backend/app.py`.

### ✓ Step 2: Build frontend with camera capture and style selection
Implement the HTML/CSS/JS frontend with webcam capture and makeup style selection UI.
- Build `index.html` with a landing page, webcam preview, and photo capture button using `getUserMedia` API.
- Implement `camera.js` to handle webcam access, capture frames, and convert to base64 for upload.
- Build `style-select.html` with three style cards (Natural, Full Face, Glam) — user picks one after capturing a photo.
- Style everything with `style.css` using a clean, beauty-themed aesthetic (soft colors, rounded cards, responsive layout).
- Store the captured photo in `sessionStorage` to pass between pages.

### ✓ Step 3: Implement Amazon Rekognition integration
Connect the Flask backend to Amazon Rekognition for face attribute detection.
- Implement `rekognition_service.py` to send the uploaded image to Rekognition's `detect_faces` API.
- Extract key attributes: age range, gender, smile, glasses, facial hair, emotions, and pose (yaw, pitch, roll).
- Handle errors gracefully: no face detected, API timeout, or rate limiting.
- Return face attributes as a structured JSON object to the recommendation engine.

### ✓ Step 4: Build recommendation engine and results page
Create the rule-based recommendation engine and the results display page.
- Implement `recommender.py` with logic that maps face attributes + selected style to makeup recommendations:
  - **Face shape** (inferred from pose/attributes) → foundation, blush placement, contouring tips.
  - **Gender/age** → product type suggestions.
  - **Style (Natural/Full Face/Glam)** → intensity of each recommendation (e.g., Natural = tinted moisturizer, Glam = full coverage + bold lips).
- Build `results.html` to display the user's photo alongside categorized recommendations (foundation, eyes, lips, techniques).
- Implement `api.js` to send the photo + style to Flask's `/analyze` endpoint and render the results.
- Wire up the full flow: capture → style select → analyze → display results.

### ✓ Step 5: Generate synthetic training data from rule engine
Create a script that generates a synthetic training dataset by running the existing rule-based engine across many combinations of face attributes and styles.
- Create `backend/scripts/generate_training_data.py` that iterates over all combinations of age ranges, genders, face shapes, emotions, and styles.
- Each combination produces one training example: input = face attributes + style, output = the JSON recommendations from the rule engine.
- Format the data as OpenAI fine-tuning format (JSONL with `messages` array containing system, user, and assistant turns).
- Save the dataset to `backend/data/training_data.jsonl` with at least 500 diverse examples.
- Run the script to generate the initial training dataset.

### ✓ Step 6: Implement OpenAI LLM service
Create the OpenAI integration that replaces the rule-based recommendation engine.
- Add `openai` to `requirements.txt` and update `config.py` with `OPENAI_API_KEY` environment variable and model configuration (`gpt-4o-mini`).
- Create `backend/llm_service.py` with a function that sends face attributes + style to OpenAI's chat completions API.
- Implement a well-crafted system prompt that instructs the LLM to act as a makeup expert and return structured JSON recommendations.
- Handle errors gracefully: API key missing, rate limits, timeouts, and invalid responses.
- Add a fallback to the rule-based engine if the OpenAI API is unavailable.

### ✓ Step 7: Replace rule engine with LLM in the app
Wire up the LLM service as the main recommendation engine, replacing `recommender.py` in the analysis flow.
- Update `app.py` `/analyze` endpoint to call `llm_service.py` instead of `recommender.py` for generating recommendations.
- Keep `recommender.py` as a fallback when OpenAI is unavailable (no API key or API error).
- Update the response to indicate whether the LLM or fallback was used.
- Add a `/fine-tune-status` endpoint to check the status of any ongoing fine-tuning jobs.
- Test the full flow: capture → style select → LLM analyze → display results.

### ✓ Step 8: Set up fine-tuning pipeline
Create the infrastructure for fine-tuning the LLM on the synthetic dataset and future user feedback.
- Create `backend/scripts/fine_tune.py` that uploads the training data to OpenAI and starts a fine-tuning job.
- Implement functions to check fine-tuning job status and retrieve the fine-tuned model ID.
- Store the fine-tuned model ID in `config.py` so the app uses it instead of the base model.
- Add a `/collect-feedback` endpoint so users can rate recommendations (thumbs up/down), building a real training dataset over time.
- Create `backend/data/feedback_data.jsonl` to store user feedback for future re-training.
- Document the fine-tuning workflow in `README.md`.

### ✓ Step 9: Redesign face attributes for makeup-relevant features
Replace age and emotions with makeup-relevant features: eye shape, lip type, skin tone, and eyebrow shape.
- Update `rekognition_service.py` to detect eye shape, lip type, skin tone, and eyebrow shape from face landmarks and image analysis.
- Rewrite `recommender.py` with feature-specific recommendations (e.g., almond eyes → thin eyeliner, thin lips → overlining advice).
- Update `llm_service.py` prompt and validation to use the new attributes.
- Update `app.py` test endpoint mock data with the new attributes.
- Regenerate training data with 19,440 examples covering all feature combinations.
- Update frontend `results.html` and `api.js` to display the new categories (eyebrows, feature tips).

### ✓ Step 10: Add skin undertone detection and undertone-based recommendations
Add skin undertone (Cool, Warm, Neutral, Olive) as a new facial feature with tailored makeup shade recommendations.
- Update `rekognition_service.py` with `_infer_skin_undertone()` using RGB pixel analysis and mock undertone generation.
- Rewrite `recommender.py` foundation, lip, cheek, and feature tips to factor in undertone (e.g., cool → berry/rose, warm → peach/coral/golden, olive → terracotta/muted berry).
- Update `llm_service.py` system prompt and user prompt to include undertone-aware recommendations.
- Update `app.py` test endpoint mock data with `skin_undertone` field.
- Update frontend `api.js` to display detected undertone in the results page.
- Regenerate training data with 77,760 examples covering all feature combinations including undertones.

### ✓ Step 11: Fix MediaPipe face detection accuracy
Fix the face detection so it returns accurate, person-specific features instead of the same defaults for everyone.
- Root cause: `classify_lip_shape` used absolute MediaPipe landmark indices (e.g., 61 for mouth corner) on a filtered subset of only 20 lip points, causing `IndexError: index 61 out of bounds for axis 0 with size 20`.
- Fixed lip indices to use relative positions within the LIPS_IDS subset.
- Fixed `_round_metrics` to skip non-numeric values (undertone string).
- Re-downloaded the MediaPipe model to ensure it's not corrupted.
- Verified detection returns real features from all 478 landmarks.

### ✓ Step 12: Fix Render missing `libGLESv2.so.2` runtime dependency
Resolve the Linux shared-library error preventing the deployed website from starting, and verify the backend's dependency setup for Render.
