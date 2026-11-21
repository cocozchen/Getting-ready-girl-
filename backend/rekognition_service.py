import base64
import random
import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from config import AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION


def has_aws_credentials() -> bool:
    """Check if AWS credentials are configured."""
    return bool(AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY)


def get_rekognition_client():
    """Create and return an Amazon Rekognition client."""
    if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY:
        return boto3.client(
            'rekognition',
            region_name=AWS_REGION,
            aws_access_key_id=AWS_ACCESS_KEY_ID,
            aws_secret_access_key=AWS_SECRET_ACCESS_KEY
        )
    else:
        # Use default credentials chain (IAM roles, ~/.aws/credentials, etc.)
        return boto3.client('rekognition', region_name=AWS_REGION)


def _generate_mock_face_attributes(image_bytes: bytes) -> dict:
    """
    Generate mock face attributes when AWS credentials are not available.
    Uses image size as a seed for varied but deterministic results.
    Focuses on makeup-relevant features: eye shape, lip type, skin tone, eyebrows, and face shape.
    """
    # Use image length as a simple seed for variety
    seed = len(image_bytes) % 100
    
    eye_shapes = ['Almond', 'Round', 'Hooded', 'Monolid', 'Downturned', 'Upturned']
    lip_types = ['Full', 'Thin', 'Balanced', 'Cupid-sbow', 'Thick-bottom']
    skin_tones = ['Fair', 'Light', 'Medium', 'Olive', 'Tan', 'Dark']
    skin_undertones = ['Cool', 'Warm', 'Neutral', 'Olive']
    eyebrow_shapes = ['Straight', 'Arched', 'Rounded', 'Thin', 'Full', 'S-shaped']
    face_shapes = ['Oval', 'Round', 'Square', 'Long', 'Heart', 'Diamond']
    
    # Deterministic but varied based on image
    random.seed(seed)
    
    eye_shape = random.choice(eye_shapes)
    lip_type = random.choice(lip_types)
    skin_tone = random.choice(skin_tones)
    skin_undertone = random.choice(skin_undertones)
    eyebrow_shape = random.choice(eyebrow_shapes)
    face_shape = random.choice(face_shapes)
    smile = random.random() > 0.5
    glasses = random.random() > 0.7
    
    return {
        'eye_shape': eye_shape,
        'lip_type': lip_type,
        'skin_tone': skin_tone,
        'skin_undertone': skin_undertone,
        'eyebrow_shape': eyebrow_shape,
        'face_shape': face_shape,
        'smile': smile,
        'smile_confidence': random.uniform(70, 99),
        'eyeglasses': glasses,
        'sunglasses': False,
        'eyes_open': True,
        'mouth_open': False,
        'pose': {
            'roll': random.uniform(-10, 10),
            'yaw': random.uniform(-15, 15),
            'pitch': random.uniform(-10, 10)
        },
        'confidence': random.uniform(90, 99),
        'glasses': glasses
    }


def detect_faces(base64_image: str) -> dict:
    """
    Detect face attributes from a base64-encoded image.
    
    If AWS credentials are configured, uses Amazon Rekognition.
    Otherwise, falls back to mock face detection for demo purposes.
    
    Args:
        base64_image: Base64-encoded image string (without data URI prefix).
        
    Returns:
        A dictionary with detected face attributes.
        
    Raises:
        Exception: If no face is detected or the API call fails.
    """
    # Remove data URI prefix if present
    if ',' in base64_image:
        base64_image = base64_image.split(',')[1]
    
    image_bytes = base64.b64decode(base64_image)
    
    # If no AWS credentials, use mock detection
    if not has_aws_credentials():
        return _generate_mock_face_attributes(image_bytes)
    
    client = get_rekognition_client()
    
    try:
        response = client.detect_faces(
            Image={'Bytes': image_bytes},
            Attributes=['ALL']
        )
    except NoCredentialsError:
        raise Exception("AWS credentials not configured. Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY environment variables.")
    except ClientError as e:
        error_code = e.response['Error']['Code']
        if error_code == 'AccessDeniedException':
            raise Exception("AWS access denied. Check your credentials and permissions.")
        elif error_code == 'ThrottlingException':
            raise Exception("API rate limit exceeded. Please try again later.")
        else:
            raise Exception(f"Rekognition API error: {e}")
    except Exception as e:
        raise Exception(f"Failed to analyze image: {e}")
    
    if not response.get('FaceDetails'):
        raise Exception("No face detected in the image. Please try again with a clear photo of your face.")
    
    # Return the largest/most prominent face
    face_details = response['FaceDetails'][0]
    
    # Extract key attributes focused on makeup-relevant features
    face_attributes = {
        'smile': face_details.get('Smile', {}).get('Value', False),
        'smile_confidence': face_details.get('Smile', {}).get('Confidence', 0),
        'eyeglasses': face_details.get('Eyeglasses', {}).get('Value', False),
        'sunglasses': face_details.get('Sunglasses', {}).get('Value', False),
        'eyes_open': face_details.get('EyesOpen', {}).get('Value', False),
        'mouth_open': face_details.get('MouthOpen', {}).get('Value', False),
        'pose': {
            'roll': face_details.get('Pose', {}).get('Roll', 0),
            'yaw': face_details.get('Pose', {}).get('Yaw', 0),
            'pitch': face_details.get('Pose', {}).get('Pitch', 0)
        },
        'confidence': face_details.get('Confidence', 0)
    }
    
    # Detect glasses (any type)
    face_attributes['glasses'] = face_details.get('Eyeglasses', {}).get('Value', False) or face_details.get('Sunglasses', {}).get('Value', False)
    
    # Extract landmarks for feature analysis
    landmarks = face_details.get('Landmarks', [])
    landmark_map = {lm['Type']: lm for lm in landmarks}
    
    # Infer face shape from bounding box and pose
    bounding_box = face_details.get('BoundingBox', {})
    width = bounding_box.get('Width', 0)
    height = bounding_box.get('Height', 0)
    aspect_ratio = height / width if width > 0 else 1
    
    if aspect_ratio > 1.4:
        face_attributes['face_shape'] = 'Oval'
    elif aspect_ratio > 1.2:
        face_attributes['face_shape'] = 'Long'
    elif aspect_ratio < 1.0:
        face_attributes['face_shape'] = 'Round'
    elif aspect_ratio > 0.9:
        face_attributes['face_shape'] = 'Heart'
    else:
        face_attributes['face_shape'] = 'Square'
    
    # Infer eye shape from landmarks
    face_attributes['eye_shape'] = _infer_eye_shape(landmark_map, bounding_box)
    
    # Infer lip type from landmarks
    face_attributes['lip_type'] = _infer_lip_type(landmark_map)
    
    # Infer skin tone from image analysis (approximate)
    face_attributes['skin_tone'] = _infer_skin_tone(image_bytes, bounding_box)
    
    # Infer skin undertone from image analysis (approximate)
    face_attributes['skin_undertone'] = _infer_skin_undertone(image_bytes, bounding_box)
    
    # Infer eyebrow shape from landmarks
    face_attributes['eyebrow_shape'] = _infer_eyebrow_shape(landmark_map)
    
    return face_attributes


def _infer_eye_shape(landmarks: dict, bounding_box: dict) -> str:
    """Infer eye shape from facial landmarks."""
    # Default to Almond if landmarks are insufficient
    eye_types = ['Almond', 'Round', 'Hooded', 'Monolid', 'Downturned', 'Upturned']
    
    left_eye = landmarks.get('leftEye')
    right_eye = landmarks.get('rightEye')
    
    if not left_eye or not right_eye:
        return 'Almond'  # Most common default
    
    # Calculate eye orientation from inner/outer corners
    left_inner = landmarks.get('leftEyeInnerCorner')
    left_outer = landmarks.get('leftEyeOuterCorner')
    right_inner = landmarks.get('rightEyeInnerCorner')
    right_outer = landmarks.get('rightEyeOuterCorner')
    
    if left_inner and left_outer and right_inner and right_outer:
        # Check if outer corners are higher (upturned) or lower (downturned)
        left_angle = left_outer['Y'] - left_inner['Y']
        right_angle = right_outer['Y'] - right_inner['Y']
        avg_angle = (left_angle + right_angle) / 2
        
        if avg_angle < -0.02:
            return 'Upturned'
        elif avg_angle > 0.02:
            return 'Downturned'
    
    # Check eye openness for hooded/monolid
    left_top = (left_eye['Y'] + left_eye['Y']) / 2  # Approximate
    bbox_height = bounding_box.get('Height', 0)
    
    if left_eye and right_eye:
        eye_width = abs(right_eye['X'] - left_eye['X'])
        eye_height = abs(right_eye['Y'] - left_eye['Y'])
        eye_aspect_ratio = eye_height / eye_width if eye_width > 0 else 0
        
        if eye_aspect_ratio < 0.05:
            return 'Monolid'
        elif eye_aspect_ratio < 0.08:
            return 'Hooded'
        elif eye_aspect_ratio > 0.12:
            return 'Round'
    
    return 'Almond'


def _infer_lip_type(landmarks: dict) -> str:
    """Infer lip type from facial landmarks."""
    lip_types = ['Full', 'Thin', 'Balanced', 'Cupid-bow', 'Thick-bottom']
    
    upper_lip = landmarks.get('nose')  # Approximate reference
    mouth_left = landmarks.get('mouthLeft')
    mouth_right = landmarks.get('mouthRight')
    
    if not mouth_left or not mouth_right:
        return 'Balanced'  # Default
    
    # Estimate lip fullness from mouth width vs height ratio
    mouth_width = abs(mouth_right['X'] - mouth_left['X'])
    if mouth_width > 0.15:
        return 'Full'
    elif mouth_width < 0.1:
        return 'Thin'
    
    return 'Balanced'


def _infer_skin_tone(image_bytes: bytes, bounding_box: dict) -> str:
    """
    Infer skin tone from the image pixels within the face bounding box.
    Uses a simple average color approach.
    """
    skin_tones = ['Fair', 'Light', 'Medium', 'Olive', 'Tan', 'Dark']
    
    try:
        from PIL import Image
        import io
        
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        w, h = img.size
        
        # Extract face region from bounding box
        x = int(bounding_box.get('Left', 0.3) * w)
        y = int(bounding_box.get('Top', 0.2) * h)
        bw = int(bounding_box.get('Width', 0.4) * w)
        bh = int(bounding_box.get('Height', 0.5) * h)
        
        # Sample center of face region for skin tone
        face_region = img.crop((x + bw//4, y + bh//4, x + 3*bw//4, y + 3*bh//4))
        pixels = list(face_region.getdata())
        
        if not pixels:
            return 'Medium'
        
        # Average RGB
        avg_r = sum(p[0] for p in pixels) / len(pixels)
        avg_g = sum(p[1] for p in pixels) / len(pixels)
        avg_b = sum(p[2] for p in pixels) / len(pixels)
        
        # Convert to approximate brightness
        brightness = (avg_r + avg_g + avg_b) / 3
        
        # Classify skin tone based on brightness
        if brightness > 200:
            return 'Fair'
        elif brightness > 170:
            return 'Light'
        elif brightness > 140:
            if avg_g > avg_r:
                return 'Olive'
            return 'Medium'
        elif brightness > 110:
            return 'Tan'
        else:
            return 'Dark'
    
    except Exception:
        # Fallback if PIL is not available or image processing fails
        return 'Medium'


def _infer_skin_undertone(image_bytes: bytes, bounding_box: dict) -> str:
    """
    Infer skin undertone from the image pixels within the face bounding box.
    Undertones: Cool (pink/red/blue), Warm (yellow/golden/peach), Neutral (balanced), Olive (green).
    """
    undertones = ['Cool', 'Warm', 'Neutral', 'Olive']

    try:
        from PIL import Image
        import io

        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        w, h = img.size

        # Extract face region from bounding box
        x = int(bounding_box.get('Left', 0.3) * w)
        y = int(bounding_box.get('Top', 0.2) * h)
        bw = int(bounding_box.get('Width', 0.4) * w)
        bh = int(bounding_box.get('Height', 0.5) * h)

        # Sample center of face region for undertone
        face_region = img.crop((x + bw // 4, y + bh // 4, x + 3 * bw // 4, y + 3 * bh // 4))
        pixels = list(face_region.getdata())

        if not pixels:
            return 'Neutral'

        # Average RGB
        avg_r = sum(p[0] for p in pixels) / len(pixels)
        avg_g = sum(p[1] for p in pixels) / len(pixels)
        avg_b = sum(p[2] for p in pixels) / len(pixels)

        # Undertone detection based on color channel relationships:
        # - Cool: R > G and B is relatively high (pink/red/blue cast)
        # - Warm: R > B and G is relatively high (yellow/golden cast)
        # - Olive: G > R (green cast)
        # - Neutral: balanced channels

        if avg_g > avg_r + 5:
            # Green dominance suggests olive undertone
            return 'Olive'
        elif avg_r > avg_b + 10 and avg_g > avg_b:
            # Red and green higher than blue suggests warm (yellow/golden)
            return 'Warm'
        elif avg_r > avg_g and avg_b >= avg_g - 5:
            # Red higher than green, blue not too low suggests cool (pink/red)
            return 'Cool'
        else:
            # Balanced channels suggest neutral
            return 'Neutral'

    except Exception:
        # Fallback if PIL is not available or image processing fails
        return 'Neutral'


def _infer_eyebrow_shape(landmarks: dict) -> str:
    """Infer eyebrow shape from facial landmarks."""
    eyebrow_shapes = ['Straight', 'Arched', 'Rounded', 'Thin', 'Full', 'S-shaped']
    
    left_eyebrow = landmarks.get('leftEyebrow')
    right_eyebrow = landmarks.get('rightEyebrow')
    
    if not left_eyebrow or not right_eyebrow:
        return 'Arched'  # Default
    
    # Check eyebrow curvature
    left_inner = landmarks.get('leftEyebrowInnerCorner')
    left_outer = landmarks.get('leftEyebrowOuterCorner')
    right_inner = landmarks.get('rightEyebrowInnerCorner')
    right_outer = landmarks.get('rightEyebrowOuterCorner')
    
    if left_inner and left_outer and right_inner and right_outer:
        # Check arch height
        left_center = landmarks.get('leftEyebrowCenter')
        right_center = landmarks.get('rightEyebrowCenter')
        
        if left_center and right_center:
            left_arch = abs(left_center['Y'] - (left_inner['Y'] + left_outer['Y']) / 2)
            right_arch = abs(right_center['Y'] - (right_inner['Y'] + right_outer['Y']) / 2)
            avg_arch = (left_arch + right_arch) / 2
            
            if avg_arch > 0.03:
                return 'Arched'
            elif avg_arch < 0.01:
                return 'Straight'
    
    return 'Rounded'
