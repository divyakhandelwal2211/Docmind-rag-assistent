import whisper

# Load once
model = whisper.load_model("tiny")

def speech_to_text(audio_path: str) -> str:
    """
    Convert speech audio to text using Whisper.
    """
    result = model.transcribe(audio_path)
    return result["text"]