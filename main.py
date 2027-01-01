from importlib import resources
import io
import os
from pathlib import Path
import queue
import threading

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("LANGSMITH_OTEL_ENABLED", "true")
os.environ.setdefault("LANGSMITH_OTEL_ONLY", "true")
os.environ.setdefault("LANGSMITH_TRACING", "true")

import logfire
import numpy as np
import sherpa_onnx
import sounddevice as sd
import soundfile as sf

from src.AICompanion import Companion
from src.graph import create_langgraph_graph

logfire.configure(send_to_logfire="if-token-present")

SAMPLE_RATE = 16000
SAMPLE_CONFIG = {"configurable": {"thread_id": "2"}}


def get_vad_model_path() -> str:
    local_model = Path("models/silero_vad.onnx")
    if local_model.exists():
        return str(local_model)
    return str(resources.files("silero_vad.data").joinpath("silero_vad.onnx"))


def main():
    ai_companion = Companion("English")
    graph = create_langgraph_graph(ai_companion)

    vad_config = sherpa_onnx.VadModelConfig()
    vad_config.silero_vad.model = get_vad_model_path()
    vad_config.silero_vad.threshold = 0.5
    vad_config.silero_vad.min_silence_duration = 1.2
    vad_config.silero_vad.min_speech_duration = 0.25
    vad_config.silero_vad.max_speech_duration = 30.0
    vad_config.sample_rate = SAMPLE_RATE

    window_size = vad_config.silero_vad.window_size
    vad = sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=30)

    audio_queue = queue.Queue(maxsize=5)

    def worker():
        """Process completed utterances through the LangGraph pipeline."""
        while True:
            completed_audio = audio_queue.get()
            try:
                with logfire.span("voice.turn"):
                    wav_buffer = io.BytesIO()
                    sf.write(wav_buffer, completed_audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
                    # wav_buffer.seek(0)
                    wav_bytes = wav_buffer.getvalue()

                    result = graph.invoke({"audio_input": wav_bytes}, config=SAMPLE_CONFIG)
                    if result.get("response"):
                        print("Sarthi:", result["response"])
            except Exception as e:
                logfire.error("Pipeline error: {error}", error=str(e))
                print("Pipeline error:", e)
            finally:
                audio_queue.task_done()

    threading.Thread(target=worker, daemon=True).start()
    print("Sarthi AI is listening continuously (sherpa-onnx VAD)...")

    samples_per_read = int(0.1 * SAMPLE_RATE)
    buffer = np.array([], dtype=np.float32)

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=samples_per_read,
        ) as stream:
            while True:
                samples, overflowed = stream.read(samples_per_read)
                buffer = np.concatenate([buffer, samples.reshape(-1)])

                while len(buffer) >= window_size:
                    vad.accept_waveform(buffer[:window_size])
                    buffer = buffer[window_size:]

                while not vad.empty():
                    completed_audio = np.array(vad.front.samples, dtype=np.float32)
                    vad.pop()
                    try:
                        audio_queue.put_nowait(completed_audio)
                        logfire.info("Speech ended - queued")
                        print("Speech ended - queued")
                    except queue.Full:
                        logfire.warning("Queue full - dropping utterance")
                        print("Queue full - dropping utterance")

                if overflowed:
                    print("Warning: microphone buffer overflow")

    except KeyboardInterrupt:
        print("Stopping microphone...")
        vad.flush()

    finally:
        vad.reset()


if __name__ == "__main__":
    main()
