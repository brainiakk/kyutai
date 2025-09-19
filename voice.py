import json
import queue
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import moshi
import numpy as np
import pygame
import sentencepiece
import rustymimi
import sounddevice as sd
import sphn
from moshi_mlx import models, utils
from moshi_mlx.client_utils import make_log
from moshi_mlx.models.tts import (
    DEFAULT_DSM_TTS_REPO,
    DEFAULT_DSM_TTS_VOICE_REPO,
    TTSModel as TTSModelMLX,
)

from pathlib import Path
import sys

import numpy as np
import sphn
import torch
from moshi.models.loaders import CheckpointInfo
from moshi.models.tts import DEFAULT_DSM_TTS_REPO, DEFAULT_DSM_TTS_VOICE_REPO, TTSModel

from moshi_mlx.utils.loaders import hf_get

DEFAULT_DSM_STT_REPO = "kyutai/stt-1b-en_fr"
def log(level: str, msg: str):
    print(make_log(level, msg))

def tts(text: str):
    voice = "ex03-ex01_angry_001_channel1_201s.wav.1e68beda%40240.safetensors"

    # Set everything up
    checkpoint_info = CheckpointInfo.from_hf_repo(DEFAULT_DSM_TTS_REPO, moshi_weights="models/kyutai-tts-1.6b-en_fr/dsm_tts_1e68beda%40240.safetensors", tokenizer="models/kyutai-tts-1.6b-en_fr/tokenizer_spm_8k_en_fr_audio.model", mimi_weights="models/kyutai-tts-1.6b-en_fr/tokenizer-e351c8d8-checkpoint125.safetensors", config_path="models/kyutai-tts-1.6b-en_fr/config.json")
    tts_model = TTSModel.from_checkpoint_info(
        checkpoint_info, n_q=32, temp=0.6, device=torch.device("cpu")
    )

    # If you want to make a dialog, you can pass more than one turn [text_speaker_1, text_speaker_2, text_2_speaker_1, ...]
    entries = tts_model.prepare_script([text], padding_between=1)
    voice_path = Path(voice)
    # CFG coef goes here because the model was trained with CFG distillation,
    # so it's not _actually_ doing CFG at inference time.
    # Also, if you are generating a dialog, you should have two voices in the list.
    condition_attributes = tts_model.make_condition_attributes(
        [voice_path], cfg_coef=2.0
    )

    print("Generating audio...")

    pcms = []
    def _on_frame(frame):
        print("Step", len(pcms), end="\r")
        if (frame != -1).all():
            pcm = tts_model.mimi.decode(frame[:, 1:, :]).cpu().numpy()
            pcms.append(np.clip(pcm[0, 0], -1, 1))

    # You could also generate multiple audios at once by extending the following lists.
    all_entries = [entries]
    all_condition_attributes = [condition_attributes]
    with tts_model.mimi.streaming(len(all_entries)):
        result = tts_model.generate(all_entries, all_condition_attributes, on_frame=_on_frame)

    print("Done generating.")
    audio = np.concatenate(pcms, axis=-1)
    sphn.write_wav("output.wav", audio, tts_model.mimi.sample_rate)
    play("output.wav")


def tts_mlx(text: str):
    mx.random.seed(299792458)
    voice = "579_2548_000015-0001.wav.1e68beda%40240.safetensors"

    log("info", "retrieving checkpoints")

    raw_config = Path("models/kyutai-tts-1.6b-en_fr/config.json")
    with open(raw_config, "r") as fobj:
        raw_config = json.load(fobj)

    mimi_weights = Path("models/kyutai-tts-1.6b-en_fr/tokenizer-e351c8d8-checkpoint125.safetensors")
    moshi_name = raw_config.get("moshi_name", "model.safetensors")
    moshi_weights = Path("models/kyutai-tts-1.6b-en_fr/dsm_tts_1e68beda%40240.safetensors")
    tokenizer = Path("models/kyutai-tts-1.6b-en_fr/tokenizer_spm_8k_en_fr_audio.model")
    lm_config = models.LmConfig.from_config_dict(raw_config)
    # There is a bug in moshi_mlx <= 0.3.0 handling of the ring kv cache.
    # The following line gets around it for now.
    lm_config.transformer.max_seq_len = lm_config.transformer.context
    model = models.Lm(lm_config)
    model.set_dtype(mx.bfloat16)

    log("info", f"loading model weights from {moshi_weights}")
    model.load_pytorch_weights(str(moshi_weights), lm_config, strict=True)

    # if args.quantize is not None:
    #     log("info", f"quantizing model to {args.quantize} bits")
    #     nn.quantize(model.depformer, bits=args.quantize)
    #     for layer in model.transformer.layers:
    #         nn.quantize(layer.self_attn, bits=args.quantize)
    #         nn.quantize(layer.gating, bits=args.quantize)

    log("info", f"loading the text tokenizer from {tokenizer}")
    text_tokenizer = sentencepiece.SentencePieceProcessor(str(tokenizer))  # type: ignore

    log("info", f"loading the audio tokenizer {mimi_weights}")
    generated_codebooks = lm_config.generated_codebooks
    audio_tokenizer = models.mimi.Mimi(models.mimi_202407(generated_codebooks))
    audio_tokenizer.load_pytorch_weights(str(mimi_weights), strict=True)

    cfg_coef_conditioning = None
    tts_model = TTSModelMLX(
        model,
        audio_tokenizer,
        text_tokenizer,
        voice_repo=DEFAULT_DSM_TTS_VOICE_REPO,
        temp=0.6,
        cfg_coef=1,
        max_padding=8,
        initial_padding=2,
        final_padding=2,
        padding_bonus=0,
        raw_config=raw_config,
    )
    if tts_model.valid_cfg_conditionings:
        # Model was trained with CFG distillation.
        cfg_coef_conditioning = tts_model.cfg_coef
        tts_model.cfg_coef = 1.0
        cfg_is_no_text = False
        cfg_is_no_prefix = False
    else:
        cfg_is_no_text = True
        cfg_is_no_prefix = True
    mimi = tts_model.mimi



    all_entries = [tts_model.prepare_script([text])]
    if tts_model.multi_speaker:
        voices = [Path(voice)]
    else:
        voices = []
    all_attributes = [
        tts_model.make_condition_attributes(voices, cfg_coef_conditioning)
    ]

    wav_frames = queue.Queue()
    _frames_cnt = 0

    def _on_frame(frame):
        nonlocal _frames_cnt
        if (frame == -1).any():
            return
        _pcm = tts_model.mimi.decode_step(frame[:, :, None])
        _pcm = np.array(mx.clip(_pcm[0, 0], -1, 1))
        wav_frames.put_nowait(_pcm)
        _frames_cnt += 1
        print(f"generated {_frames_cnt / 12.5:.2f}s", end="\r", flush=True)

    def run():
        log("info", "starting the inference loop")
        begin = time.time()
        result = tts_model.generate(
            all_entries,
            all_attributes,
            cfg_is_no_prefix=cfg_is_no_prefix,
            cfg_is_no_text=cfg_is_no_text,
            on_frame=_on_frame,
        )
        frames = mx.concat(result.frames, axis=-1)
        total_duration = frames.shape[0] * frames.shape[-1] / mimi.frame_rate
        time_taken = time.time() - begin
        total_speed = total_duration / time_taken
        log("info", f"[LM] took {time_taken:.2f}s, total speed {total_speed:.2f}x")
        return result

    # if args.out == "-":

    #     def audio_callback(outdata, _a, _b, _c):
    #         try:
    #             pcm_data = wav_frames.get(block=False)
    #             outdata[:, 0] = pcm_data
    #         except queue.Empty:
    #             outdata[:] = 0

    #     with sd.OutputStream(
    #         samplerate=mimi.sample_rate,
    #         blocksize=1920,
    #         channels=1,
    #         callback=audio_callback,
    #     ):
    #         run()
    #         time.sleep(3)
    #         while True:
    #             if wav_frames.qsize() == 0:
    #                 break
    #             time.sleep(1)
    # else:
    run()
    frames = []
    while True:
        try:
            frames.append(wav_frames.get_nowait())
        except queue.Empty:
            break
    wav = np.concat(frames, -1)
    sphn.write_wav("output_mlx.wav", wav, mimi.sample_rate)
    play("output_mlx.wav")


def stt(vad: bool=False):

    info = moshi.models.loaders.CheckpointInfo.from_hf_repo(
        DEFAULT_DSM_STT_REPO,
        moshi_weights="models/kyutai-stt-1b-en_fr/model.safetensors",
        mimi_weights="models/kyutai-stt-1b-en_fr/mimi-pytorch-e351c8d8%40125.safetensors",
        tokenizer="models/kyutai-stt-1b-en_fr/tokenizer_en_fr_audio_8000.model",
        config_path="models/kyutai-stt-1b-en_fr/config.json",
    )

    mimi = info.get_mimi(device="cpu")
    tokenizer = info.get_text_tokenizer()
    lm = info.get_moshi(
        device="cpu",
        dtype=torch.bfloat16,
    )
    lm_gen = moshi.models.LMGen(lm, temp=0, temp_text=0.0)

    audio_silence_prefix_seconds = info.stt_config.get(
        "audio_silence_prefix_seconds", 1.0
    )
    block_queue = queue.Queue()

    def audio_callback(indata, _frames, _time, _status):
        block_queue.put(indata.copy())

    print("recording audio from microphone, speak to get your words transcribed")
    last_print_was_vad = False
    with sd.InputStream(
        channels=1,
        dtype="float32",
        samplerate=24000,
        blocksize=1920,
        callback=audio_callback,
    ), mimi.streaming(1), lm_gen.streaming(1):
        while True:
            block = block_queue.get()
            block = torch.from_numpy(block).float().cpu()  # Use PyTorch tensor
            block = block[None, :, 0]
            audio_tokens = mimi.encode(block[None, 0:1])
            # No mx.array or transpose needed, keep audio_tokens as PyTorch tensor
            if vad:
                text_token, vad_heads = lm_gen.step_with_extra_heads(audio_tokens)
                if vad_heads:
                    pr_vad = vad_heads[2][0, 0, 0].item()
                    if pr_vad > 0.5 and not last_print_was_vad:
                        print(" [end of turn detected]")
                        last_print_was_vad = True
            else:
                text_token = lm_gen.step(audio_tokens)
            text_token = text_token[0, 0, 0].item()
            # audio_tokens = lm_gen.last_audio_tokens()
            _text = None
            if text_token not in (0, 3):
                _text = tokenizer.id_to_piece(text_token)  # type: ignore
                _text = _text.replace("▁", " ")
                print(_text, end="", flush=True)
                last_print_was_vad = False
                
                
def stt_mlx(vad: bool=False):
    
    lm_config = Path("models/kyutai-stt-1b-en_fr-mlx/config.json")
    with open(lm_config, "r") as fobj:
        lm_config = json.load(fobj)
        
    mimi_weights = Path("models/kyutai-stt-1b-en_fr-mlx/mimi-pytorch-e351c8d8%40125.safetensors")
    moshi_name = lm_config.get("moshi_name", "model.safetensors")
    moshi_weights = "models/kyutai-stt-1b-en_fr-mlx/model.safetensors"
    tokenizer = "models/kyutai-stt-1b-en_fr-mlx/tokenizer_en_fr_audio_8000.model"

    lm_config = models.LmConfig.from_config_dict(lm_config)
    model = models.Lm(lm_config)
    model.set_dtype(mx.bfloat16)
    if moshi_weights.endswith(".q4.safetensors"):
        nn.quantize(model, bits=4, group_size=32)
    elif moshi_weights.endswith(".q8.safetensors"):
        nn.quantize(model, bits=8, group_size=64)

    print(f"loading model weights from {moshi_weights}")
    
    model.load_weights(moshi_weights, strict=True)

    print(f"loading the text tokenizer from {tokenizer}")
    text_tokenizer = sentencepiece.SentencePieceProcessor(tokenizer)  # type: ignore

    print(f"loading the audio tokenizer {mimi_weights}")
    generated_codebooks = lm_config.generated_codebooks
    other_codebooks = lm_config.other_codebooks
    mimi_codebooks = max(generated_codebooks, other_codebooks)
    audio_tokenizer = rustymimi.Tokenizer(mimi_weights, num_codebooks=mimi_codebooks)  # type: ignore
    print("warming up the model")
    model.warmup()
    gen = models.LmGen(
        model=model,
        max_steps=4096,
        text_sampler=utils.Sampler(top_k=25, temp=0),
        audio_sampler=utils.Sampler(top_k=250, temp=0.8),
        check=False,
    )

    block_queue = queue.Queue()

    def audio_callback(indata, _frames, _time, _status):
        block_queue.put(indata.copy())

    print("recording audio from microphone, speak to get your words transcribed")
    last_print_was_vad = False
    with sd.InputStream(
        channels=1,
        dtype="float32",
        samplerate=24000,
        blocksize=1920,
        callback=audio_callback,
    ):
        while True:
            block = block_queue.get()
            block = block[None, :, 0]
            other_audio_tokens = audio_tokenizer.encode_step(block[None, 0:1])
            other_audio_tokens = mx.array(other_audio_tokens).transpose(0, 2, 1)[
                :, :, :other_codebooks
            ]
            if vad:
                text_token, vad_heads = gen.step_with_extra_heads(other_audio_tokens[0])
                if vad_heads:
                    pr_vad = vad_heads[2][0, 0, 0].item()
                    if pr_vad > 0.5 and not last_print_was_vad:
                        print(" [end of turn detected]")
                        last_print_was_vad = True
            else:
                text_token = gen.step(other_audio_tokens[0])
            text_token = text_token[0].item()
            audio_tokens = gen.last_audio_tokens()
            _text = None
            if text_token not in (0, 3):
                _text = text_tokenizer.id_to_piece(text_token)  # type: ignore
                _text = _text.replace("▁", " ")
                print(_text, end="", flush=True)
                last_print_was_vad = False


def play(temp_audio_file):

    pygame.mixer.quit()
    pygame.mixer.init()
    pygame.mixer.music.load(temp_audio_file)
    pygame.mixer.music.stop()
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

    pygame.mixer.music.stop()
    if pygame.mixer.quit():
        self.set_input_volume(60)

    # os.remove(temp_audio_file)