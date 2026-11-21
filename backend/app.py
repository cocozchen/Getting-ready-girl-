import os
import io
import json
import base64
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from llm_service import (
    generate_recommendations as get_recommendations, has_openai_credentials,
    detect_faces_from_base64, detect_faces_from_image,
    NoFaceDetectedError, InvalidImageError
)
from recommender import get_recommendations as rule_based_recommendations
from config import SECRET_KEY, UPLOAD_FOLDER

app = Flask(__name__, static_folder='../frontend', static_url_path='')
app.secret_key = SECRET_KEY
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max

# Enable CORS for all routes
CORS(app)


@app.route('/')
def index():
    """Serve the main landing page."""
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/<path:filename>')
def serve_static(filename):
    """Serve static files from the frontend directory."""
    return send_from_directory(app.static_folder, filename)


@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Analyze a face photo and return makeup recommendations.
    
    Expected JSON body:
    {
        "image": "base64-encoded-image-data",
        "style": "Natural" | "Full Face" | "Glam"
    }
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        image = data.get('image')
        style = data.get('style')
        
        if not image:
            return jsonify({'error': 'No image provided'}), 400
        
        if not style:
            return jsonify({'error': 'No style selected'}), 400
        
        valid_styles = ['Natural', 'Full Face', 'Glam']
        if style not in valid_styles:
            return jsonify({
                'error': f'Invalid style. Choose from: {", ".join(valid_styles)}'
            }), 400
        
        # Step 1: Detect face attributes using MediaPipe (local, no API key needed)
        try:
            face_attributes = detect_faces_from_base64(image)
        except (NoFaceDetectedError, InvalidImageError) as e:
            return jsonify({'error': str(e)}), 400
        
        # Step 2: Generate recommendations using the LLM (with rule-based fallback)
        recommendations = get_recommendations(face_attributes, style)
        
        # Step 3: Return the results
        result = {
            'success': True,
            'face_attributes': face_attributes,
            'recommendations': recommendations
        }
        
        # Indicate which engine was used
        if has_openai_credentials():
            result['engine'] = 'llm'
            result['message'] = 'Powered by AI. Set OPENAI_FINE_TUNED_MODEL to use your fine-tuned model.'
        else:
            result['engine'] = 'rule-based'
            result['message'] = 'Using rule-based recommendations. Set OPENAI_API_KEY to enable AI-powered recommendations.'
        
        result['face_detection'] = 'MediaPipe (local)'
        
        return jsonify(result)
    
    except NoFaceDetectedError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except InvalidImageError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        error_message = str(e)
        status_code = 500
        
        # Handle specific error cases
        if 'No face detected' in error_message:
            status_code = 400
        elif 'credentials' in error_message.lower() or 'access denied' in error_message.lower():
            status_code = 503
        elif 'rate limit' in error_message.lower():
            status_code = 429
        
        return jsonify({
            'success': False,
            'error': error_message
        }), status_code


@app.route('/test-recommendations', methods=['POST'])
def test_recommendations():
    """
    Test endpoint for the recommendation engine without Rekognition.
    Uses mock face attributes for testing.
    
    Expected JSON body:
    {
        "style": "Natural" | "Full Face" | "Glam"
    }
    """
    try:
        data = request.get_json()
        
        if not data or not data.get('style'):
            return jsonify({'error': 'Style is required'}), 400
        
        style = data['style']
        valid_styles = ['Natural', 'Full Face', 'Glam']
        
        if style not in valid_styles:
            return jsonify({
                'error': f'Invalid style. Choose from: {", ".join(valid_styles)}'
            }), 400
        
        # Mock face attributes for testing
        mock_face_attributes = {
            'eye_shape': 'Almond',
            'lip_type': 'Balanced',
            'skin_tone': 'Medium',
            'skin_undertone': 'Warm',
            'eyebrow_shape': 'Arched',
            'face_shape': 'Oval',
            'smile': True,
            'glasses': False
        }
        
        recommendations = get_recommendations(mock_face_attributes, style)
        
        result = {
            'success': True,
            'face_attributes': mock_face_attributes,
            'recommendations': recommendations
        }
        
        if has_openai_credentials():
            result['engine'] = 'llm'
        else:
            result['engine'] = 'rule-based'
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/fine-tune-status', methods=['GET'])
def fine_tune_status():
    """
    Check the status of OpenAI fine-tuning and configuration.
    
    Returns:
        - Whether OpenAI is configured
        - Current model being used
        - Fine-tuned model status
        - Training data info
    """
    from config import OPENAI_MODEL, OPENAI_FINE_TUNED_MODEL
    
    result = {
        'openai_configured': has_openai_credentials(),
        'base_model': OPENAI_MODEL,
        'fine_tuned_model': OPENAI_FINE_TUNED_MODEL if OPENAI_FINE_TUNED_MODEL else None,
        'active_model': OPENAI_FINE_TUNED_MODEL if OPENAI_FINE_TUNED_MODEL else OPENAI_MODEL,
    }
    
    # Check training data
    training_data_path = os.path.join(os.path.dirname(__file__), 'data', 'training_data.jsonl')
    if os.path.exists(training_data_path):
        with open(training_data_path, 'r') as f:
            line_count = sum(1 for _ in f)
        result['training_data'] = {
            'file': 'data/training_data.jsonl',
            'examples': line_count,
            'ready_for_fine_tuning': True
        }
    else:
        result['training_data'] = {
            'file': 'data/training_data.jsonl',
            'examples': 0,
            'ready_for_fine_tuning': False,
            'message': 'Run python scripts/generate_training_data.py to create training data'
        }
    
    # Check feedback data
    feedback_data_path = os.path.join(os.path.dirname(__file__), 'data', 'feedback_data.jsonl')
    if os.path.exists(feedback_data_path):
        with open(feedback_data_path, 'r') as f:
            feedback_count = sum(1 for _ in f)
        result['feedback_data'] = {
            'file': 'data/feedback_data.jsonl',
            'entries': feedback_count
        }
    else:
        result['feedback_data'] = {
            'file': 'data/feedback_data.jsonl',
            'entries': 0
        }
    
    return jsonify(result)


@app.route('/collect-feedback', methods=['POST'])
def collect_feedback():
    """
    Collect user feedback on recommendations for future fine-tuning.
    
    Expected JSON body:
    {
        "rating": "up" | "down",
        "face_attributes": {...},
        "style": "Natural" | "Full Face" | "Glam",
        "recommendations": {...}
    }
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        rating = data.get('rating')
        if rating not in ('up', 'down'):
            return jsonify({'error': 'Rating must be "up" or "down"'}), 400
        
        face_attributes = data.get('face_attributes', {})
        style = data.get('style', '')
        recommendations = data.get('recommendations', {})
        
        # Format as a training example for future fine-tuning
        from llm_service import SYSTEM_PROMPT, format_user_prompt
        
        feedback_entry = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": format_user_prompt(face_attributes, style)},
                {"role": "assistant", "content": json.dumps(recommendations, indent=2)},
                {"role": "user", "content": f"Rating: {rating}"}
            ]
        }
        
        # Append to feedback file
        feedback_path = os.path.join(os.path.dirname(__file__), 'data', 'feedback_data.jsonl')
        os.makedirs(os.path.dirname(feedback_path), exist_ok=True)
        
        with open(feedback_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(feedback_entry) + '\n')
        
        return jsonify({
            'success': True,
            'message': 'Feedback recorded. Thank you!'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


if __name__ == '__main__':
    # Create upload directory if it doesn't exist
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    
    # Run the Flask development server
    app.run(debug=True, host='0.0.0.0', port=5000)
