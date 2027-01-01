from pathlib import Path
import io
import os
import shutil
import subprocess
import time

from dotenv import load_dotenv
load_dotenv()
os.environ.setdefault("NEMOGUARDRAILS_LLM_FRAMEWORK", "langchain")
os.environ.setdefault("LANGSMITH_OTEL_ENABLED", "true")
os.environ.setdefault("LANGSMITH_OTEL_ONLY", "true")
os.environ.setdefault("LANGSMITH_TRACING", "true")

import logfire

logfire.configure(send_to_logfire="if-token-present")

from config import (
    STT_config,
    TARGET_SR,
    TTS_config,
    get_language_code,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_sarvam import ChatSarvam
import librosa
from nemoguardrails import RailsConfig
import numpy as np
from pyrnnoise import RNNoise
from sarvamai import SarvamAI
from sarvamai.errors import ServiceUnavailableError
import soundfile as sf

GUARDRAILS_DIR = Path(__file__).resolve().parent.parent / "gardrail_config"
SENTENCE_ENDINGS = (".", "!", "?", "।", "\n")


class Companion:
    def __init__(self, language: str):
        self.language_code = get_language_code(language)
        self.client = SarvamAI(
            api_subscription_key=os.getenv("SARVAM_API_KEY")
        )
        self.chat_client = ChatSarvam(
            model="sarvam-105b-conversations",
            api_key=os.getenv("SARVAM_CHAT_API_KEY") or os.getenv("SARVAM_API_KEY"),
            temperature=0.6,
            max_tokens=100,
        )
        self.denoiser = RNNoise(sample_rate=TARGET_SR)
        rails_config = RailsConfig.from_path(str(GUARDRAILS_DIR))
        self.guardrails_prompt = next(
            p.content for p in (rails_config.prompts or []) if p.task == "self_check_input"
        )
        self.guardrails_llm = ChatGoogleGenerativeAI(
            model="gemini-3-flash-preview",
            temperature=0.2,
            max_output_tokens=500,
        )

    def stt(self, audio, retries: int = 3) -> str:
        with logfire.span("companion.stt", language_code=self.language_code):
            for attempt in range(retries):
                try:
                    if isinstance(audio, (str, Path)):
                        with open(audio, "rb") as f:
                            response = self.client.speech_to_text.transcribe(
                                file=f,
                                model=STT_config["model"],
                                mode=STT_config["mode"],
                            )

                    else:
                        if isinstance(audio, (bytes, bytearray)):
                            audio = io.BytesIO(audio)
                        else:
                            audio.seek(0)
                        if not getattr(audio, "name", None):
                            audio.name = "audio.wav"
                        response = self.client.speech_to_text.transcribe(
                            file=audio,
                            model=STT_config["model"],
                            mode=STT_config["mode"],
                        )
                    return response.transcript
                except ServiceUnavailableError:
                    if attempt == retries - 1:
                        raise
                    time.sleep(1.5 * (attempt + 1))

    def clean_audio(self, audio_file):
        with logfire.span("companion.clean_audio", target_sr=TARGET_SR):
            # Read audio file from memory
            audio, sr = sf.read(audio_file, dtype="float32")

            # Convert stereo to mono
            if audio.ndim == 2:
                audio = audio.mean(axis=1)

            # Resample to 48 kHz
            if sr != TARGET_SR:
                audio = librosa.resample(
                    audio,
                    orig_sr=sr,
                    target_sr=TARGET_SR,
                )

            # Convert to int16
            audio_int16 = (
                np.clip(audio, -1, 1) * 32767
            ).astype(np.int16)

            frames = []

            for frame, vad_probability in self.denoiser.denoise_chunk(audio_int16):
                frames.append(frame)

            if not frames:
                raise ValueError("Audio contains no processable frames")

            cleaned = np.concatenate(frames)
            del frames
            # Return audio as an in-memory WAV file
            output = io.BytesIO()

            sf.write(
                output,
                cleaned,
                TARGET_SR,
                format="WAV",
                subtype="PCM_16",
            )

            output.seek(0)

            return output

    def guardrails(self, text: str) -> str:
        """Run user input through guardrails and return only yes/no"""
        with logfire.span("companion.guardrails"):
            prompt = self.guardrails_prompt.replace("{{ user_input }}", text)
            response = self.guardrails_llm.invoke(prompt)
            return response.content

    def _open_speaker(self) -> subprocess.Popen:
        if not shutil.which("ffplay"):
            raise ValueError("ffplay from ffmpeg not found; install ffmpeg to play audio")
        return subprocess.Popen(
            ["ffplay", "-nodisp", "-autoexit", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _stream_tts(self, text: str, speaker_stdin) -> None:
        if not text.strip():
            return
        for chunk in self.client.text_to_speech.convert_stream(
            text=text,
            model=TTS_config["model"],
            language_code=self.language_code,
            speaker=TTS_config["speaker"],
            output_audio_codec="mp3",
        ):
            speaker_stdin.write(chunk)
        speaker_stdin.flush()

    def speak(self, text: str) -> None:
        """Stream TTS audio directly through the speaker."""
        with logfire.span("companion.speak", language_code=self.language_code):
            proc = self._open_speaker()
            try:
                self._stream_tts(text, proc.stdin)
            finally:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait()

    def chat_and_tts(self, messages) -> str:
        """Stream chat response and stream TTS audio through the speaker."""
        with logfire.span("companion.chat_and_tts", language_code=self.language_code):
            proc = self._open_speaker()
            full_response = ""
            buffer = ""

            try:
                for chunk in self.chat_client.stream(messages):
                    token = chunk.content or ""
                    if not token:
                        continue
                    full_response += token
                    buffer += token

                    if buffer.endswith(SENTENCE_ENDINGS) and buffer.strip():
                        self._stream_tts(buffer.strip(), proc.stdin)
                        buffer = ""

                if buffer.strip():
                    self._stream_tts(buffer.strip(), proc.stdin)
            finally:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait()

            return full_response

# import time

# t1 = time.perf_counter()
# c = Companion(language="English")
# t2 = time.perf_counter()

# response = c.chat_and_tts("Tell me a short story")
# t3 = time.perf_counter()

# print(f"Initialization: {t2-t1:.2f}s")
# print(f"Chat + TTS:     {t3-t2:.2f}s")
# print(f"Total:          {t3-t1:.2f}s")