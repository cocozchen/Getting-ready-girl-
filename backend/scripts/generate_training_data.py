"""
Generate synthetic training data from the rule-based recommendation engine.

Iterates over all combinations of face features and makeup styles,
runs the rule engine, and outputs the results in OpenAI fine-tuning format (JSONL).

Focuses on makeup-relevant features: eye shape, lip type, skin tone, skin undertone, eyebrow shape, and face shape.

Usage:
    python scripts/generate_training_data.py
"""

import json
import os
import sys
import random
from itertools import product

# Add parent directory to path so we can import recommender
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from recommender import get_recommendations

# System prompt that will be used for fine-tuning
SYSTEM_PROMPT = (
    "You are an expert makeup artist and beauty consultant with years of professional experience. "
    "Based on a person's facial features and their preferred makeup style, "
    "you provide personalized, actionable, and specific makeup recommendations. "
    "Your recommendations should be tailored to the person's specific eye shape, lip type, "
    "skin tone, skin undertone, eyebrow shape, and face shape. "
    "Always return your response as a valid JSON object with these exact keys: "
    "'foundation' (list of strings), 'eyes' (list of strings), 'lips' (list of strings), "
    "'cheeks' (list of strings), 'eyebrows' (list of strings), 'techniques' (list of strings), "
    "'feature_tips' (list of strings), and 'style' (string). "
    "Each list should contain 3-5 specific, practical recommendations."
)

# Define the ranges of face features to sample
EYE_SHAPES = ['Almond', 'Round', 'Hooded', 'Monolid', 'Downturned', 'Upturned']
LIP_TYPES = ['Full', 'Thin', 'Balanced', 'Cupid-bow', 'Thick-bottom']
SKIN_TONES = ['Fair', 'Light', 'Medium', 'Olive', 'Tan', 'Dark']
SKIN_UNDERTONES = ['Cool', 'Warm', 'Neutral', 'Olive']
EYEBROW_SHAPES = ['Straight', 'Arched', 'Rounded', 'Thin', 'Full', 'S-shaped']
FACE_SHAPES = ['Oval', 'Round', 'Square', 'Long', 'Heart', 'Diamond']
STYLES = ['Natural', 'Full Face', 'Glam']


def generate_face_attributes(eye_shape, lip_type, skin_tone, skin_undertone, eyebrow_shape, face_shape):
    """Generate a face attributes dict matching the format expected by the recommender."""
    return {
        'eye_shape': eye_shape,
        'lip_type': lip_type,
        'skin_tone': skin_tone,
        'skin_undertone': skin_undertone,
        'eyebrow_shape': eyebrow_shape,
        'face_shape': face_shape,
        'smile': random.random() > 0.5,
        'glasses': random.random() > 0.7
    }


def format_user_prompt(face_attributes, style):
    """Format the face attributes and style into a natural language prompt."""
    eye_shape = face_attributes['eye_shape']
    lip_type = face_attributes['lip_type']
    skin_tone = face_attributes['skin_tone']
    skin_undertone = face_attributes['skin_undertone']
    eyebrow_shape = face_attributes['eyebrow_shape']
    face_shape = face_attributes['face_shape']

    return (
        f"Analyze this person's face and recommend makeup for a {style} look.\n"
        f"Face features:\n"
        f"- Eye shape: {eye_shape}\n"
        f"- Lip type: {lip_type}\n"
        f"- Skin tone: {skin_tone}\n"
        f"- Skin undertone: {skin_undertone}\n"
        f"- Eyebrow shape: {eyebrow_shape}\n"
        f"- Face shape: {face_shape}\n\n"
        f"Provide specific, personalized makeup recommendations in JSON format. "
        f"Focus on how each feature should influence the makeup choices. "
        f"Make sure shade recommendations match the {skin_undertone.lower()} undertone."
    )


def generate_training_data():
    """Generate synthetic training data by running the rule engine over all feature combinations."""
    training_examples = []

    # Generate examples for all combinations
    for eye_shape, lip_type, skin_tone, skin_undertone, eyebrow_shape, face_shape, style in product(
        EYE_SHAPES, LIP_TYPES, SKIN_TONES, SKIN_UNDERTONES, EYEBROW_SHAPES, FACE_SHAPES, STYLES
    ):
        face_attributes = generate_face_attributes(eye_shape, lip_type, skin_tone, skin_undertone, eyebrow_shape, face_shape)
        recommendations = get_recommendations(face_attributes, style)

        # Format as OpenAI fine-tuning message structure
        example = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": format_user_prompt(face_attributes, style)},
                {"role": "assistant", "content": json.dumps(recommendations, indent=2)}
            ]
        }
        training_examples.append(example)

    return training_examples


def save_training_data(examples, output_path):
    """Save training examples as JSONL (one JSON object per line)."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')

    return len(examples)


if __name__ == '__main__':
    print("Generating synthetic training data from rule-based recommendation engine...")
    print(f"Eye shapes: {len(EYE_SHAPES)}")
    print(f"Lip types: {len(LIP_TYPES)}")
    print(f"Skin tones: {len(SKIN_TONES)}")
    print(f"Skin undertones: {len(SKIN_UNDERTONES)}")
    print(f"Eyebrow shapes: {len(EYEBROW_SHAPES)}")
    print(f"Face shapes: {len(FACE_SHAPES)}")
    print(f"Styles: {len(STYLES)}")
    total = len(EYE_SHAPES) * len(LIP_TYPES) * len(SKIN_TONES) * len(SKIN_UNDERTONES) * len(EYEBROW_SHAPES) * len(FACE_SHAPES) * len(STYLES)
    print(f"Total combinations: {total}")
    print()

    examples = generate_training_data()
    print(f"Generated {len(examples)} training examples.")

    output_file = os.path.join(os.path.dirname(__file__), '..', 'data', 'training_data.jsonl')
    count = save_training_data(examples, output_file)
    print(f"Saved {count} examples to {output_file}")
    print()
    print("This file is ready for OpenAI fine-tuning.")
    print("To fine-tune, run: python scripts/fine_tune.py")
