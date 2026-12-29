language = "English"

language_code = {
    "English": "en-IN",
    "Hindi": "hi-IN",
    "Bengali": "bn-IN",
    "Gujarati": "gu-IN",
    "Kannada": "kn-IN",
    "Malayalam": "ml-IN",
    "Marathi": "mr-IN",
    "Odia": "od-IN",
    "Punjabi": "pa-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
}
def get_language_code(language : str) -> str:
    
    return language_code.get(language, "en-IN")

STT_config = {
    "model" : "saaras:v4",
    "mode" : "transcribe"
}

TTS_config = {
    "model" : "bulbul:v4-flash",
    "speaker" : "simran_en_customer"
}