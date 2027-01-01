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
    "model" : "saaras:v3",
    "mode" : "transcribe"
}

TTS_config = {
    "model" : "bulbul:v4-flash",
    "speaker" : "simran_en_customer"
}

#rnnoise
TARGET_SR = 48000

POLICY_VIOLATION_MESSAGES = {
    "en-IN": "It seems policies have been violated. Please try something else.",
    "hi-IN": "लगता है नीतियों का उल्लंघन हुआ है। कृपया कुछ और प्रयास करें।",
    "bn-IN": "মনে হচ্ছে নীতিমালা লঙ্ঘন হয়েছে। অনুগ্রহ করে অন্য কিছু চেষ্টা করুন।",
    "gu-IN": "લાગે છે કે નીતિઓનું ઉલ્લંઘન થયું છે. કૃપા કરીને કંઈક બીજું પ્રયાસ કરો.",
    "kn-IN": "ನೀತಿಗಳನ್ನು ಉಲ್ಲಂಘಿಸಲಾಗಿದೆ ಎಂದು ತೋರುತ್ತದೆ. ದಯವಿಟ್ಟು ಬೇರೆ ಏನಾದರೂ ಪ್ರಯತ್ನಿಸಿ.",
    "ml-IN": "നയങ്ങൾ ലംഘിക്കപ്പെട്ടതായി തോന്നുന്നു. ദയവായി മറ്റെന്തെങ്കിലും ശ്രമിക്കുക.",
    "mr-IN": "असे दिसते की धोरणांचे उल्लंघन झाले आहे. कृपया दुसरे काहीतरी करून पहा.",
    "od-IN": "ନୀତି ଉଲ୍ଲଙ୍ଘନ ହୋଇଥିବା ପରି ମନେହୁଏ। ଦୟାକରି ଅନ୍ୟ କିଛି ଚେଷ୍ଟା କରନ୍ତୁ।",
    "pa-IN": "ਲੱਗਦਾ ਹੈ ਕਿ ਨੀਤੀਆਂ ਦੀ ਉਲੰਘਣਾ ਹੋਈ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਕੁਝ ਹੋਰ ਕੋਸ਼ਿਸ਼ ਕਰੋ।",
    "ta-IN": "கொள்கைகள் மீறப்பட்டதாகத் தெரிகிறது. தயவுசெய்து வேறு ஏதாவது முயற்சிக்கவும்.",
    "te-IN": "నియమాలు ఉల్లంఘించబడినట్లు కనిపిస్తోంది. దయచేసి వేరే ఏదైనా ప్రయత్నించండి.",
}


def get_policy_violation_message(code: str) -> str:
    return POLICY_VIOLATION_MESSAGES.get(code, POLICY_VIOLATION_MESSAGES["en-IN"])
