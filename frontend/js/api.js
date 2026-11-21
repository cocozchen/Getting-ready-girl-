// api.js — Handles style selection, API calls, and results rendering




document.addEventListener('DOMContentLoaded', function() {
    const closeErrorBtn = document.getElementById('close-error');
    const errorMessage = document.getElementById('error-message');
    const errorText = document.getElementById('error-text');
    // Check which page we're on and initialize accordingly
    const isStyleSelect = document.querySelector('.style-cards');
    const isResults = document.querySelector('.recommendations-grid');
    if (isStyleSelect) {
        initStyleSelect();
    } else if (isResults) {
        initResults();
    }
    // Close error handler
    if (closeErrorBtn) {
        closeErrorBtn.addEventListener('click', function() {
            errorMessage.style.display = 'none';
        });
    }
    function showError(message) {
        if (errorText) errorText.textContent = message;
        if (errorMessage) errorMessage.style.display = 'flex';
    }
    // ===== Style Selection Page =====
    function initStyleSelect() {
        const capturedPhoto = sessionStorage.getItem('capturedPhoto');
        const photoPreview = document.getElementById('captured-photo');
        const loading = document.getElementById('loading');
        const styleCards = document.querySelector('.style-cards');
        // Show captured photo
        if (capturedPhoto && photoPreview) {
            photoPreview.src = capturedPhoto;
        } else {
            // No photo captured, redirect to home
            window.location.href = '/';
            return;
        }
        // Handle style selection
        const selectButtons = document.querySelectorAll('.btn-select');
        selectButtons.forEach(button => {
            button.addEventListener('click', function() {
                const card = this.closest('.style-card');
                const style = card.getAttribute('data-style');
                analyzePhoto(capturedPhoto, style);
            });
        });
        async function analyzePhoto(image, style) {
            // Show loading
            if (loading) loading.style.display = 'block';
            if (styleCards) styleCards.style.opacity = '0.5';
            try {
                const response = await fetch('/analyze', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        image: image,
                        style: style
                    })
                });
                const data = await response.json();
                if (!response.ok) {
                    throw new Error(data.error || 'Failed to analyze photo');
                }
                // Store results in sessionStorage
                sessionStorage.setItem('analysisResults', JSON.stringify(data));
                sessionStorage.setItem('selectedStyle', style);
                // Redirect to results page
                window.location.href = '/results.html';
            } catch (error) {
                console.error('Analysis error:', error);
                showError(error.message || 'Something went wrong. Please try again.');
                if (loading) loading.style.display = 'none';
                if (styleCards) styleCards.style.opacity = '1';
            }
        }
    }
    // ===== Results Page =====
    function initResults() {
        const results = sessionStorage.getItem('analysisResults');
        const style = sessionStorage.getItem('selectedStyle');
        const capturedPhoto = sessionStorage.getItem('capturedPhoto');
        if (!results) {
            // No results, redirect to style selection
            window.location.href = '/style-select.html';
            return;
        }
        const data = JSON.parse(results);
        const recommendations = data.recommendations;
        const faceAttributes = data.face_attributes;
        // Display photo
        const resultsPhoto = document.getElementById('results-photo-img');
        if (resultsPhoto && capturedPhoto) {
            resultsPhoto.src = capturedPhoto;
        }
        // Display style badge
        const styleBadge = document.getElementById('style-badge');
        if (styleBadge) {
            styleBadge.textContent = 'Style: ' + (style || recommendations.style || 'Custom');
        }
        // Display face attributes
        displayFaceAttributes(faceAttributes);
        // Display recommendations
        displayList('foundation-list', recommendations.foundation);
        displayList('eyes-list', recommendations.eyes);
        displayList('lips-list', recommendations.lips);
        displayList('cheeks-list', recommendations.cheeks);
        displayList('eyebrows-list', recommendations.eyebrows);
        displayList('feature-tips-list', recommendations.feature_tips);
        displayList('techniques-list', recommendations.techniques);
    }
    function displayFaceAttributes(attributes) {
        const container = document.getElementById('face-attributes-list');
        if (!container) return;
        const tags = [];
        // Eye shape
        if (attributes.eye_shape) {
            tags.push(attributes.eye_shape + ' eyes');
        }
        // Lip type
        if (attributes.lip_type) {
            tags.push(attributes.lip_type + ' lips');
        }
        // Skin tone
        if (attributes.skin_tone) {
            tags.push(attributes.skin_tone + ' skin');
        }
        // Skin undertone
        if (attributes.skin_undertone) {
            tags.push(attributes.skin_undertone + ' undertone');
        }
        // Eyebrow shape
        if (attributes.eyebrow_shape) {
            tags.push(attributes.eyebrow_shape + ' brows');
        }
        // Face shape
        if (attributes.face_shape) {
            tags.push(attributes.face_shape + ' face');
        }
        // Smile
        if (attributes.smile) {
            tags.push('Smiling');
        }
        // Glasses
        if (attributes.glasses) {
            if (attributes.sunglasses) {
                tags.push('Sunglasses');
            } else if (attributes.eyeglasses) {
                tags.push('Eyeglasses');
            }
        }
        // Render tags
        container.innerHTML = tags.map(tag =>
            '<span class="attribute-tag">' + tag + '</span>'
        ).join('');
    }
    function displayList(elementId, items) {
        const list = document.getElementById(elementId);
        if (!list || !items || items.length === 0) return;
        list.innerHTML = items.map(item =>
            '<li>' + item + '</li>'
        ).join('');
    }
});

