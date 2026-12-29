from config import get_language_code, STT_config, TTS_config
from sarvamai import SarvamAI
from dotenv import load_dotenv
import os
from sarvamai.play import save

load_dotenv()

class Companion:
    def __init__(self,language : str):
        self.language_code = get_language_code(language)
        self.client = SarvamAI(
           api_subscription_key = os.getenv("SARVAM_API_KEY")
        )
    def stt(self,audio):
        with open(audio,"rb") as audio:
            response = self.client.speech_to_text.transcribe(
                file=audio,
                model= STT_config["model"],
                mode=STT_config["mode"]
        )
        return response.transcript
    
    def tts(self,text):
        response = self.client.text_to_speech.convert(
            text=text,
            model=TTS_config["model"],
            language_code=self.language_code,
            speaker=TTS_config["speaker"]
        )
        return save(response,"output/audio.wav")
    
# c = Companion("English")
# text = "hi , i am sarthi ai build for elderly people"
# c.tts(text)
# print(c.stt("output/audio.wav"))