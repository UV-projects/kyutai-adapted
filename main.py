"""
Real-time Speech-to-Text using Moshi STT model with microphone input
Adapted for macOS with PyCharm
"""

from dataclasses import dataclass
import time
import queue
import threading
import numpy as np
import sentencepiece
import torch
import pyaudio

from moshi.models import loaders, MimiModel, LMGen

import sys
print(sys.executable)  # Shows which Python interpreter is being used

import numpy as np
print(f"NumPy version: {np.__version__}")


@dataclass
class InferenceState:
    mimi: MimiModel
    text_tokenizer: sentencepiece.SentencePieceProcessor
    lm_gen: LMGen

    def __post_init__(self):
        """Initialize streaming context after dataclass initialization"""
        self.streaming_context = self.lm_gen.streaming(batch_size=1)
        self.streaming_context.__enter__()

    def process_chunk(self, chunk: torch.Tensor, first_frame: bool = False):
        """Process a single audio chunk and return transcribed text"""
        codes = self.mimi.encode(chunk)

        if first_frame:
            # Ensure that the first slice of codes is properly seen by the transformer
            tokens = self.lm_gen.step(codes)

        tokens = self.lm_gen.step(codes)

        if tokens is None:
            return None

        assert tokens.shape[1] == 1
        one_text = tokens[0, 0].cpu()

        if one_text.item() not in [0, 3]:
            text = self.text_tokenizer.id_to_piece(one_text.item())
            text = text.replace("▁", " ")
            return text

        return None

    def cleanup(self):
        """Clean up streaming context"""
        if hasattr(self, 'streaming_context'):
            self.streaming_context.__exit__(None, None, None)


class RealtimeSTT:
    def __init__(self, device="cpu", model_repo="kyutai/stt-1b-en_fr"):
        """
        Initialize real-time STT system

        Args:
            device: "cpu" for Intel Mac, "mps" for Apple Silicon
            model_repo: HuggingFace model repository
        """
        print(f"Loading model from {model_repo}...")
        self.device = device

        # Load model
        checkpoint_info = loaders.CheckpointInfo.from_hf_repo(model_repo)
        self.mimi = checkpoint_info.get_mimi(device=device)
        self.text_tokenizer = checkpoint_info.get_text_tokenizer()
        lm = checkpoint_info.get_moshi(device=device)

        # Get padding configuration
        stt_config = checkpoint_info.stt_config
        self.pad_left = int(stt_config.get("audio_silence_prefix_seconds", 0.0) * 24000)
        self.pad_right = int((stt_config.get("audio_delay_seconds", 0.0) + 1.0) * 24000)

        # Create LMGen instance
        lm_gen = LMGen(lm, temp=0.8, temp_text=0.7, top_k=250)

        # Initialize inference state
        self.state = InferenceState(
            mimi=self.mimi,
            text_tokenizer=self.text_tokenizer,
            lm_gen=lm_gen
        )

        # Audio configuration
        self.sample_rate = int(self.mimi.sample_rate)
        self.chunk_duration = 1.0 / self.mimi.frame_rate  # Duration per chunk
        self.chunk_samples = int(self.sample_rate * self.chunk_duration)

        # Queue for audio data
        self.audio_queue = queue.Queue()
        self.running = False
        self.first_frame = True

        # Buffer for accumulating audio
        self.audio_buffer = np.array([], dtype=np.float32)

        print(f"Model loaded. Sample rate: {self.sample_rate}Hz")
        print(f"Chunk size: {self.chunk_samples} samples ({self.chunk_duration * 1000:.1f}ms)")

    def audio_callback(self, in_data, frame_count, time_info, status):
        """Callback for PyAudio stream"""
        if status:
            print(f"Audio status: {status}")

        # Convert bytes to numpy array
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        self.audio_queue.put(audio_data)

        return (in_data, pyaudio.paContinue)

    def process_audio(self):
        """Process audio from the queue"""
        print("\nListening... (Press Ctrl+C to stop)")
        print("-" * 50)

        while self.running:
            try:
                # Get audio data from queue with timeout
                audio_chunk = self.audio_queue.get(timeout=0.1)

                # Add to buffer
                self.audio_buffer = np.concatenate([self.audio_buffer, audio_chunk])

                # Process when we have enough samples
                while len(self.audio_buffer) >= self.chunk_samples:
                    # Extract one chunk
                    chunk = self.audio_buffer[:self.chunk_samples]
                    self.audio_buffer = self.audio_buffer[self.chunk_samples:]

                    # Convert to torch tensor with proper type handling
                    try:
                        # Ensure chunk is contiguous and the right type
                        chunk = np.ascontiguousarray(chunk, dtype=np.float32)
                        chunk_tensor = torch.from_numpy(chunk).float()

                        # Move to device after tensor creation
                        chunk_tensor = chunk_tensor.to(device=self.device)
                        chunk_tensor = chunk_tensor.unsqueeze(0).unsqueeze(0)  # Add batch and channel dims

                        # Process chunk
                        text = self.state.process_chunk(chunk_tensor, self.first_frame)
                        self.first_frame = False

                        if text:
                            print(text, end='', flush=True)

                    except Exception as tensor_error:
                        print(f"\nTensor conversion error: {tensor_error}")
                        continue

            except queue.Empty:
                continue
            except Exception as e:
                print(f"\nError processing audio: {e}")
                import traceback
                traceback.print_exc()

    def start(self):
        """Start real-time transcription"""
        self.running = True

        # Initialize PyAudio
        p = pyaudio.PyAudio()

        # Open stream
        stream = p.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_samples,
            stream_callback=self.audio_callback
        )

        # Start processing thread
        process_thread = threading.Thread(target=self.process_audio)
        process_thread.start()

        # Start stream
        stream.start_stream()

        try:
            # Keep running until interrupted
            while stream.is_active() and self.running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n\nStopping...")
        finally:
            self.running = False
            stream.stop_stream()
            stream.close()
            p.terminate()
            process_thread.join()
            print("Stopped.")

    def stop(self):
        """Stop transcription"""
        self.running = False


def main():
    # Determine device (use MPS for Apple Silicon, CPU for Intel)
    if torch.backends.mps.is_available():
        device = "mps"
        print("Using Apple Silicon GPU (MPS)")
    else:
        device = "cpu"
        print("Using CPU")

    # Initialize and start STT
    stt = RealtimeSTT(device=device, model_repo="kyutai/stt-1b-en_fr")
    stt.start()


if __name__ == "__main__":
    main()