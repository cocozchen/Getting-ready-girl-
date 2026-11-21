// Camera.js — Handles webcam access, photo capture, and preview




document.addEventListener('DOMContentLoaded', function() {
    const startCameraBtn = document.getElementById('start-camera-btn');
    const captureBtn = document.getElementById('capture-btn');
    const retakeBtn = document.getElementById('retake-btn');
    const continueBtn = document.getElementById('continue-btn');
    const closeErrorBtn = document.getElementById('close-error');
    const webcam = document.getElementById('webcam');
    const canvas = document.getElementById('canvas');
    const preview = document.getElementById('preview');
    const cameraPlaceholder = document.getElementById('camera-placeholder');
    const previewSection = document.getElementById('preview-section');
    const errorMessage = document.getElementById('error-message');
    const errorText = document.getElementById('error-text');
    let stream = null;
    let capturedImage = null;
    // Start camera
    if (startCameraBtn) {
        startCameraBtn.addEventListener('click', async function() {
            try {
                stream = await navigator.mediaDevices.getUserMedia({
                    video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
                    audio: false
                });
                webcam.srcObject = stream;
                cameraPlaceholder.style.display = 'none';
                captureBtn.disabled = false;
            } catch (err) {
                showError('Camera access denied. Please allow camera permissions and try again.');
                console.error('Camera error:', err);
            }
        });
    }
    // Capture photo
    if (captureBtn) {
        captureBtn.addEventListener('click', function() {
            if (!stream) return;
            // Set canvas size to match video
            canvas.width = webcam.videoWidth;
            canvas.height = webcam.videoHeight;


            // Draw current frame to canvas with horizontal flip
            const ctx = canvas.getContext('2d');
            ctx.save();
            ctx.translate(canvas.width, 0);
            ctx.scale(-1, 1);
            ctx.drawImage(webcam, 0, 0, canvas.width, canvas.height); // Draw the mirrored video frame
            ctx.restore();


            // Convert to base64
            capturedImage = canvas.toDataURL('image/jpeg', 0.8);
            // Stop camera stream
            stopCamera();
            // Show preview
            preview.src = capturedImage;
            previewSection.style.display = 'block';
            captureBtn.style.display = 'none';
            retakeBtn.style.display = 'inline-block';
            // Store in sessionStorage for next page
            sessionStorage.setItem('capturedPhoto', capturedImage);
        });
    }
    // Retake photo
    if (retakeBtn) {
        retakeBtn.addEventListener('click', async function() {
            // Reset UI
            previewSection.style.display = 'none';
            captureBtn.style.display = 'inline-block';
            retakeBtn.style.display = 'none';
            cameraPlaceholder.style.display = 'none';
            // Clear stored photo
            sessionStorage.removeItem('capturedPhoto');
            // Restart camera
            try {
                stream = await navigator.mediaDevices.getUserMedia({
                    video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
                    audio: false
                });
                webcam.srcObject = stream;
                captureBtn.disabled = false;
            } catch (err) {
                showError('Camera access denied. Please allow camera permissions and try again.');
            }
        });
    }
    // Continue to style selection
    if (continueBtn) {
        continueBtn.addEventListener('click', function() {
            if (sessionStorage.getItem('capturedPhoto')) {
                window.location.href = '/style-select.html';
            } else {
                showError('No photo captured. Please take a photo first.');
            }
        });
    }
    // Close error
    if (closeErrorBtn) {
        closeErrorBtn.addEventListener('click', function() {
            errorMessage.style.display = 'none';
        });
    }
    function stopCamera() {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            stream = null;
        }
    }
    function showError(message) {
        errorText.textContent = message;
        errorMessage.style.display = 'flex';
    }
});



