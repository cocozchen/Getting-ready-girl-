"""Test the /analyze endpoint with a real webcam-style image."""
import urllib.request
import json
import base64
from PIL import Image
import io

# Create a skin-tone image that might trigger face detection
img = Image.new('RGB', (400, 400), (210, 180, 150))
buf = io.BytesIO()
img.save(buf, format='JPEG')
image_b64 = base64.b64encode(buf.getvalue()).decode()

# Test /analyze endpoint
payload = json.dumps({'image': image_b64, 'style': 'Natural'}).encode('utf-8')
req = urllib.request.Request(
    'http://127.0.0.1:5000/analyze',
    data=payload,
    headers={'Content-Type': 'application/json'},
    method='POST'
)
try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode())
        print(f"Status: {resp.status}")
        if data.get('success'):
            print("SUCCESS!")
            print("Face attributes:", json.dumps(data.get('face_attributes'), indent=2))
        else:
            print("Error:", data.get('error', 'Unknown error'))
except urllib.error.HTTPError as e:
    print(f"HTTP Error: {e.code}")
    print(e.read().decode())
except Exception as e:
    print(f"Exception: {e}")
    import traceback
    traceback.print_exc()
