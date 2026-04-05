from gtts import gTTS
import os

def text_to_speech(text: str, filename="response.mp3"):
    """
    Convert text to speech and save as MP3.
    """
    tts = gTTS(text=text, lang='en')
    tts.save(filename)
    return filename