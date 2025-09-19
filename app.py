import gradio as gr
import threading
import numpy as np
import sounddevice as sd
import queue
import time
import json
from pathlib import Path
import sentencepiece
import mlx.core as mx
import rustymimi
import mlx.nn as nn
from moshi_mlx import models, utils
import sphn

MODEL_CONFIGS = {
    "Kyutai STT 1B": {
        "config": "models/kyutai-stt-1b-en_fr-mlx/config.json",
        "weights": "models/kyutai-stt-1b-en_fr-mlx/model.safetensors",
        "mimi": "models/kyutai-stt-1b-en_fr-mlx/mimi-pytorch-e351c8d8%40125.safetensors",
        "tokenizer": "models/kyutai-stt-1b-en_fr-mlx/tokenizer_en_fr_audio_8000.model",
    },
    "Kyutai STT 2.6B": {
        "config": "models/kyutai-stt-2.6b-en-mlx/config.json",
        "weights": "models/kyutai-stt-2.6b-en-mlx/model.safetensors",
        "mimi": "models/kyutai-stt-2.6b-en-mlx/mimi-pytorch-e351c8d8%40125.safetensors",
        "tokenizer": "models/kyutai-stt-2.6b-en-mlx/tokenizer_en_audio_4000.model",
    },
}

model = None
audio_tokenizer = None
text_tokenizer = None
gen = None
other_codebooks = None

# Global variables for mic streaming
stop_event = threading.Event()
mic_streaming = False
streaming_thread = None
current_transcript = ""

def load_model(model_name, progress=gr.Progress()):
    global model, audio_tokenizer, text_tokenizer, gen, other_codebooks
    progress(0, desc="Loading config...")
    cfg = MODEL_CONFIGS[model_name]
    with open(cfg["config"], "r") as f:
        lm_config = json.load(f)
    lm_config = models.LmConfig.from_config_dict(lm_config)
    model = models.Lm(lm_config)
    model.set_dtype(mx.bfloat16)
    progress(0.2, desc="Loading weights...")
    model.load_weights(cfg["weights"], strict=True)
    progress(0.5, desc="Loading tokenizer...")
    text_tokenizer = sentencepiece.SentencePieceProcessor(cfg["tokenizer"])
    progress(0.7, desc="Loading audio tokenizer...")
    generated_codebooks = lm_config.generated_codebooks
    other_codebooks = lm_config.other_codebooks
    mimi_codebooks = max(generated_codebooks, other_codebooks)
    audio_tokenizer = rustymimi.Tokenizer(cfg["mimi"], num_codebooks=mimi_codebooks)  # type: ignore
    progress(0.9, desc="Warming up model...")
    model.warmup()
    gen = models.LmGen(
        model=model,
        max_steps=4096,
        text_sampler=utils.Sampler(top_k=25, temp=0),
        audio_sampler=utils.Sampler(top_k=250, temp=0.8),
        check=False,
    )
    progress(1, desc="Model loaded.")
    return "Model loaded!"

def transcribe_file(audio_file):
    """Generator function for streaming file transcription"""
    global model, audio_tokenizer, text_tokenizer, gen
    
    if audio_file is None:
        yield "No audio file provided"
        return
    
    try:
        
        # Load audio using speechbrain (matching your approach)
        audio, _ = sphn.read(audio_file, sample_rate=24000)
        
        # Add padding and ensure proper shape
        audio = mx.concat([mx.array(audio), mx.zeros((1, 48000))], axis=-1)
        
        transcript = ""
        audio_len = audio.shape[-1]
        
        # Process in blocks of 1920 samples, but check bounds
        for start_idx in range(0, audio_len, 1920):
            # Make sure we don't go past the end of the audio
            end_idx = min(start_idx + 1920, audio_len)
            
            # Skip if we don't have enough samples for a meaningful block
            if end_idx - start_idx < 100:  # Skip very small blocks
                break
                
            # Extract block with proper shape for rustymimi
            block = audio[:, None, start_idx:end_idx]
            
            # Pad block to 1920 if it's shorter (for the last block)
            if block.shape[-1] < 1920:
                padding_needed = 1920 - block.shape[-1]
                padding = mx.zeros((1, 1, padding_needed))
                block = mx.concat([block, padding], axis=-1)
            
            # Convert MLX to numpy
            block_np = np.array(block)
            other_audio_tokens = audio_tokenizer.encode_step(block_np)
            
            # Convert to mlx and transpose
            other_audio_tokens = mx.array(other_audio_tokens).transpose(0, 2, 1)
            
            text_token = gen.step(other_audio_tokens[0])
            text_token = text_token[0].item()
            if text_token not in (0, 3):
                _text = text_tokenizer.id_to_piece(text_token)
                _text = _text.replace("▁", " ")
                transcript += _text
                # Yield the updated transcript for streaming
                yield transcript
        
        # Final yield
        if transcript:
            yield transcript
            print(f"Final Transcript: {transcript}")
        else:
            yield "No speech detected in the audio file."
        
    except Exception as e:
        yield f"Error processing audio: {str(e)}"

def transcribe_mic_thread():
    """Thread function for live mic transcription"""
    global model, audio_tokenizer, text_tokenizer, gen, other_codebooks, stop_event, current_transcript
    block_queue = queue.Queue()
    current_transcript = ""

    def audio_callback(indata, _frames, _time, _status):
        if not stop_event.is_set():
            block_queue.put(indata.copy())

    try:
        with sd.InputStream(
            channels=1,
            dtype="float32",
            samplerate=24000,
            blocksize=1920,
            callback=audio_callback,
        ):
            while not stop_event.is_set():
                try:
                    block = block_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                
                if stop_event.is_set():
                    break
                
                block = block[None, :, 0]
                other_audio_tokens = audio_tokenizer.encode_step(block[None, 0:1])
                other_audio_tokens = mx.array(other_audio_tokens).transpose(0, 2, 1)[:, :, :other_codebooks]
                text_token = gen.step(other_audio_tokens[0])
                text_token = text_token[0].item()
                
                if text_token not in (0, 3):
                    _text = text_tokenizer.id_to_piece(text_token)
                    _text = _text.replace("▁", " ")
                    current_transcript += _text
    except Exception as e:
        print(f"Error in mic transcription: {e}")
        current_transcript = f"Error: {e}"

def start_mic_streaming():
    """Start mic streaming in a separate thread"""
    global mic_streaming, stop_event, streaming_thread, current_transcript
    
    if mic_streaming:
        return gr.update(value="⏹️ Stop Live Mic", interactive=True)
    
    print("Starting mic stream...")
    stop_event.clear()
    mic_streaming = True
    current_transcript = ""
    
    # Start transcription in a separate thread
    streaming_thread = threading.Thread(target=transcribe_mic_thread)
    streaming_thread.daemon = True
    streaming_thread.start()
    
    return gr.update(value="⏹️ Stop Live Mic", interactive=True)

def stop_mic_streaming():
    """Stop mic streaming"""
    global mic_streaming, stop_event, streaming_thread
    
    if not mic_streaming:
        return gr.update(value="🎤 Start Live Mic", interactive=True)
    
    print("Stopping mic stream...")
    stop_event.set()
    mic_streaming = False
    
    # Wait for thread to finish (with timeout)
    if streaming_thread and streaming_thread.is_alive():
        streaming_thread.join(timeout=1.0)
    
    return gr.update(value="🎤 Start Live Mic", interactive=True)

def toggle_mic_stream():
    """Toggle between start and stop mic streaming"""
    global mic_streaming
    
    if mic_streaming:
        return stop_mic_streaming()
    else:
        return start_mic_streaming()

def get_current_transcript():
    """Get the current transcript (for periodic updates)"""
    global current_transcript
    return current_transcript

def record_and_save(audio_data):
    # Save recorded audio to project directory
    save_path = f"recordings/recorded_{int(time.time())}.wav"
    Path("recordings").mkdir(exist_ok=True)
    import soundfile as sf
    sf.write(save_path, audio_data, 24000)
    return save_path

with gr.Blocks() as demo:
    gr.Markdown("# Kyutai STT Transcription Demo")
    with gr.Row():
        with gr.Column():
            model_choice = gr.Dropdown(
                choices=list(MODEL_CONFIGS.keys()),
                value="Kyutai STT 1B",
                label="Select Model",
            )
            load_btn = gr.Button("Load Model")
            progress_bar = gr.Textbox(label="Model Loading Progress", interactive=False)
            audio_input = gr.Audio(type="filepath", label="Record or Upload Audio", interactive=False)
            transcribe_btn = gr.Button("Transcribe Audio", interactive=False)
            mic_toggle_btn = gr.Button("🎤 Start Live Mic", interactive=False)
        with gr.Column():
            transcript_box = gr.Textbox(label="Transcription", lines=10)

    def on_model_select(model_name, progress=gr.Progress()):
        msg = load_model(model_name, progress)
        return msg, gr.update(interactive=True), gr.update(interactive=True), gr.update(interactive=True)

    load_btn.click(
        on_model_select,
        inputs=[model_choice],
        outputs=[progress_bar, audio_input, transcribe_btn, mic_toggle_btn],
    )

    def on_audio_transcribe(audio_file):
        # Generator function for streaming transcription
        for transcript in transcribe_file(audio_file):
            yield transcript

    transcribe_btn.click(
        on_audio_transcribe,
        inputs=[audio_input],
        outputs=[transcript_box],
    )

    # Connect the toggle button
    mic_toggle_btn.click(
        toggle_mic_stream,
        inputs=[],
        outputs=[mic_toggle_btn],
    )

    # Auto-refresh transcript every 500ms when streaming
    def update_transcript():
        global mic_streaming
        if mic_streaming:
            return get_current_transcript()
        else:
            return gr.update()

    # Set up automatic transcript updates using Timer
    timer = gr.Timer(0.5)
    timer.tick(
        update_transcript,
        inputs=[],
        outputs=[transcript_box],
    )

if __name__ == "__main__":
    demo.launch()