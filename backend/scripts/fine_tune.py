"""
Fine-tune an OpenAI model on the synthetic makeup recommendation dataset.

This script uploads the training data to OpenAI and starts a fine-tuning job.
Once complete, it prints the fine-tuned model ID for use in config.py.

Usage:
    python scripts/fine_tune.py              # Start a new fine-tuning job
    python scripts/fine_tune.py --status     # Check status of the latest job
    python scripts/fine_tune.py --list       # List all fine-tuning jobs
"""

import os
import sys
import json
import time
import argparse

# Add parent directory to path so we can import config
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from openai import OpenAI
from config import OPENAI_API_KEY, OPENAI_MODEL


def get_client():
    """Create and return an OpenAI client."""
    if not OPENAI_API_KEY:
        print("ERROR: OpenAI API key not configured.")
        print("Set the OPENAI_API_KEY environment variable and try again.")
        sys.exit(1)
    return OpenAI(api_key=OPENAI_API_KEY)


def get_training_file_path():
    """Return the path to the training data file."""
    return os.path.join(os.path.dirname(__file__), '..', 'data', 'training_data.jsonl')


def start_fine_tuning():
    """Upload training data and start a fine-tuning job."""
    client = get_client()
    training_file = get_training_file_path()
    
    if not os.path.exists(training_file):
        print(f"ERROR: Training data not found at {training_file}")
        print("Run 'python scripts/generate_training_data.py' first to create the dataset.")
        sys.exit(1)
    
    # Count examples
    with open(training_file, 'r') as f:
        line_count = sum(1 for _ in f)
    print(f"Training data: {line_count} examples in {training_file}")
    
    # Upload the file
    print("Uploading training data to OpenAI...")
    with open(training_file, 'rb') as f:
        file_response = client.files.create(file=f, purpose='fine-tune')
    file_id = file_response.id
    print(f"File uploaded: {file_id}")
    
    # Start fine-tuning job
    print(f"Starting fine-tuning job on base model {OPENAI_MODEL}...")
    fine_tuning_job = client.fine_tuning.jobs.create(
        training_file=file_id,
        model=OPENAI_MODEL,
        hyperparameters={
            "n_epochs": 3,
            "learning_rate_multiplier": 1,
            "batch_size": "auto"
        },
        suffix="makeup-recommendation"
    )
    
    job_id = fine_tuning_job.id
    print(f"\nFine-tuning job started: {job_id}")
    print(f"Status: {fine_tuning_job.status}")
    print(f"\nThis may take 10-30 minutes. Check status with:")
    print(f"  python scripts/fine_tune.py --status")
    
    # Save job ID for later reference
    job_file = os.path.join(os.path.dirname(__file__), '..', 'data', 'fine_tune_job_id.txt')
    os.makedirs(os.path.dirname(job_file), exist_ok=True)
    with open(job_file, 'w') as f:
        f.write(job_id)
    
    print(f"\nJob ID saved to {job_file}")
    return job_id


def check_status():
    """Check the status of the latest fine-tuning job."""
    client = get_client()
    
    job_file = os.path.join(os.path.dirname(__file__), '..', 'data', 'fine_tune_job_id.txt')
    if not os.path.exists(job_file):
        print("No fine-tuning job found. Start one with:")
        print("  python scripts/fine_tune.py")
        return
    
    with open(job_file, 'r') as f:
        job_id = f.read().strip()
    
    job = client.fine_tuning.jobs.retrieve(job_id)
    
    print(f"Job ID: {job.id}")
    print(f"Status: {job.status}")
    print(f"Model: {job.model}")
    print(f"Created at: {job.created_at}")
    
    if job.finished_at:
        print(f"Finished at: {job.finished_at}")
    
    if job.fine_tuned_model:
        print(f"\n✅ Fine-tuned model ID: {job.fine_tuned_model}")
        print(f"\nTo use this model, set in your environment:")
        print(f"  export OPENAI_FINE_TUNED_MODEL={job.fine_tuned_model}")
        print(f"\nOr add to config.py:")
        print(f"  OPENAI_FINE_TUNED_MODEL = '{job.fine_tuned_model}'")
    
    # Show training events
    if hasattr(job, 'trained_tokens') and job.trained_tokens:
        print(f"\nTrained tokens: {job.trained_tokens}")
    
    events = client.fine_tuning.jobs.list_events(id=job.id, limit=10)
    if events.data:
        print("\nRecent events:")
        for event in events.data:
            print(f"  [{event.created_at}] {event.message}")


def list_jobs():
    """List all fine-tuning jobs."""
    client = get_client()
    
    jobs = client.fine_tuning.jobs.list(limit=10)
    
    if not jobs.data:
        print("No fine-tuning jobs found.")
        return
    
    print(f"Recent fine-tuning jobs ({len(jobs.data)}):")
    print("-" * 80)
    
    for job in jobs.data:
        status = job.status
        model = job.fine_tuned_model or "N/A"
        print(f"  {job.id}")
        print(f"    Status: {status}")
        print(f"    Model: {job.model}")
        print(f"    Fine-tuned model: {model}")
        print(f"    Created: {job.created_at}")
        print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fine-tune OpenAI model on makeup recommendation data')
    parser.add_argument('--status', action='store_true', help='Check status of the latest fine-tuning job')
    parser.add_argument('--list', action='store_true', help='List all fine-tuning jobs')
    
    args = parser.parse_args()
    
    if args.status:
        check_status()
    elif args.list:
        list_jobs()
    else:
        start_fine_tuning()
