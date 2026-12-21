"""
voice_input.py
Push-to-talk voice recognition, lightweight NLP post-processing, and safe
text injection into whichever desktop text box currently has focus.

Backends (auto-selected in priority order):
  1. faster-whisper (local/offline, accurate, auto-punctuated)
  2. SpeechRecognition (Google Web Speech fallback if installed)

Audio capture uses sounddevice (16 kHz mono float32) in a non-blocking stream
so the webcam gesture loop never stalls while the user is speaking.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except ImportError:
    sd = None
    SOUNDDEVICE_AVAILABLE = False
    logger.warning("sounddevice not available — voice recording disabled")

try:
    import pyperclip
    PYPERCLIP_AVAILABLE = True
except ImportError:
    pyperclip = None
    PYPERCLIP_AVAILABLE = False

try:
    import pyautogui
    PYAUTOGUI_AVAILABLE = True
except ImportError:
    pyautogui = None
    PYAUTOGUI_AVAILABLE = False


# Spoken punctuation replacements (longest phrases first).
_PUNCTUATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bquestion\s+mark\b", re.IGNORECASE), "?"),
    (re.compile(r"\bexclamation\s+(?:mark|point)\b", re.IGNORECASE), "!"),
    (re.compile(r"\bfull\s+stop\b", re.IGNORECASE), "."),
    (re.compile(r"\bnew\s+paragraph\b", re.IGNORECASE), "\n\n"),
    (re.compile(r"\bnew\s+line\b", re.IGNORECASE), "\n"),
    (re.compile(r"\bnewline\b", re.IGNORECASE), "\n"),
    (re.compile(r"\bsemicolon\b", re.IGNORECASE), ";"),
    (re.compile(r"\bcolon\b", re.IGNORECASE), ":"),
    (re.compile(r"\bcomma\b", re.IGNORECASE), ","),
    (re.compile(r"\bperiod\b", re.IGNORECASE), "."),
]

# Bounded allowlist of standalone editing/control intents.
_VOICE_COMMANDS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"^(?:press|hit)\s+enter$|^enter$"), "press_enter", "key:enter"),
    (re.compile(r"^(?:click|press)?\s*search(?:\s+(?:it|now|button))?$"), "search", "key:enter"),
    (re.compile(r"^(?:click|press)?\s*go$"), "go", "key:enter"),
    (re.compile(r"^(?:send|submit)(?:\s+(?:it|now|the\s+message|message|form))?$"), "send_message", "key:enter"),
    (re.compile(r"^clear(?:\s+(?:all|text|box|that))?$"), "clear_box", "clear_box"),
    (re.compile(r"^(?:press\s+)?backspace$"), "backspace", "key:backspace"),
    (re.compile(r"^delete\s+(?:that|last)$"), "delete_last", "key:backspace"),
    (re.compile(r"^undo(?:\s+that)?$"), "undo", "key:ctrl+z"),
    (re.compile(r"^select\s+all$"), "select_all", "key:ctrl+a"),
    (re.compile(r"^copy(?:\s+that)?$"), "copy", "key:ctrl+c"),
    (re.compile(r"^paste(?:\s+that)?$"), "paste", "key:ctrl+v"),
]

# Trailing phrases attached to dictation that type the text AND submit it.
_TRAILING_SUBMIT_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"[,.;\s]+(?:and|then)\s+(?:click|press|hit)?\s*search(?:\s+(?:it|now))?[.!?]*$", re.IGNORECASE), "search_submit", "key:enter"),
    (re.compile(r"[,.;\s]+(?:click|press)\s+search(?:\s+(?:it|now))?[.!?]*$", re.IGNORECASE), "search_submit", "key:enter"),
    (re.compile(r"[,.;\s]+search\s+it[.!?]*$", re.IGNORECASE), "search_submit", "key:enter"),
    (re.compile(r"[,.;\s]+(?:and|then)\s+(?:press|hit)\s+enter[.!?]*$", re.IGNORECASE), "enter_submit", "key:enter"),
    (re.compile(r"[,.;\s]+(?:press|hit)\s+enter[.!?]*$", re.IGNORECASE), "enter_submit", "key:enter"),
    (re.compile(r"[,.;\s]+(?:and|then)\s+(?:send|submit)(?:\s+(?:it|now|the\s+message|message))?[.!?]*$", re.IGNORECASE), "send_submit", "key:enter"),
    (re.compile(r"[,.;\s]+(?:send|submit)\s+(?:it|message)[.!?]*$", re.IGNORECASE), "send_submit", "key:enter"),
    (re.compile(r"[,.;\s]+(?:and|then)\s+(?:click\s+)?go[.!?]*$", re.IGNORECASE), "search_submit", "key:enter"),
]

# Leading phrases for direct search dictation ("search for python tutorials").
_LEADING_SEARCH_RE = re.compile(r"^(?:search\s+for|look\s+up|google)\s+(.+)$", re.IGNORECASE)

_FILLER_RE = re.compile(r"\b(?:um+|uh+|er+|hmm+)\b,?\s*", re.IGNORECASE)
_BRACKETED_NOISE_RE = re.compile(r"\[[^\]]*\]|\([^)]*(?:silence|music|noise|blank|inaudible)[^)]*\)", re.IGNORECASE)


@dataclass(frozen=True)
class ProcessedUtterance:
    """Result of NLP post-processing on a raw speech transcript."""
    raw_text: str
    text: str
    intent: str                   # "dictate" | "search_submit" | command name | "empty"
    action: str | None            # standalone action_executor string
    post_action: str | None = None # follow-up action run after typing `text`


class VoiceNLPProcessor:
    """
    Lightweight rule-based NLP post-processor for dictated speech.

    - Strips non-speech markers (e.g. ``[BLANK_AUDIO]``, ``[Music]``).
    - Optionally trims standalone filler sounds (``um``, ``uh``, ``er``, ``hmm``).
    - Maps spoken punctuation words (``comma``, ``question mark``, ``new line``).
    - Separates bounded allowlisted voice commands from free-form dictation.
    - Normalizes whitespace and sentence capitalization.
    """

    def __init__(
        self,
        remove_fillers: bool = True,
        spoken_punctuation: bool = True,
        voice_commands_enabled: bool = True,
        capitalize_sentences: bool = True,
        trailing_space: bool = False,
    ):
        self.remove_fillers = remove_fillers
        self.spoken_punctuation = spoken_punctuation
        self.voice_commands_enabled = voice_commands_enabled
        self.capitalize_sentences = capitalize_sentences
        self.trailing_space = trailing_space

    def process(self, raw_text: str) -> ProcessedUtterance:
        if not raw_text:
            return ProcessedUtterance(raw_text="", text="", intent="empty", action=None)

        cleaned = _BRACKETED_NOISE_RE.sub(" ", raw_text).strip()
        if self.remove_fillers:
            cleaned = _FILLER_RE.sub("", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        if not cleaned:
            return ProcessedUtterance(raw_text=raw_text, text="", intent="empty", action=None)

        # Check standalone allowlisted voice commands before punctuation/formatting.
        if self.voice_commands_enabled:
            cmd_probe = re.sub(r"[.,!?]+$", "", cleaned.lower()).strip()
            for pattern, intent_name, action in _VOICE_COMMANDS:
                if pattern.match(cmd_probe):
                    return ProcessedUtterance(
                        raw_text=raw_text,
                        text=cleaned,
                        intent=intent_name,
                        action=action,
                    )

        # Check trailing inline submit phrases ("weather tomorrow and search")
        # and leading search phrases ("search for weather tomorrow").
        post_intent: str | None = None
        post_action: str | None = None
        text = cleaned
        if self.voice_commands_enabled:
            for pattern, intent_name, action in _TRAILING_SUBMIT_PATTERNS:
                if pattern.search(text):
                    stripped = pattern.sub("", text).strip(" ,.;")
                    if stripped:
                        text = stripped
                        post_intent = intent_name
                        post_action = action
                        break
            if post_action is None:
                m = _LEADING_SEARCH_RE.match(text)
                if m:
                    query = m.group(1).strip(" .,!?")
                    if query:
                        text = query
                        post_intent = "search_submit"
                        post_action = "key:enter"

        if self.spoken_punctuation:
            for pattern, replacement in _PUNCTUATION_PATTERNS:
                text = pattern.sub(replacement, text)

        # Clean whitespace around punctuation and newlines.
        text = re.sub(r"[ \t]+([,.;:?!])", r"\1", text)
        text = re.sub(r"([,.;:?!])([A-Za-z0-9])", r"\1 \2", text)
        text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = text.strip()

        if not text:
            return ProcessedUtterance(raw_text=raw_text, text="", intent="empty", action=None)

        # For search queries, drop an accidental trailing period added by Whisper.
        if post_intent == "search_submit":
            text = text.rstrip(".")

        if self.capitalize_sentences:
            text = _capitalize_sentences(text)

        if self.trailing_space and post_action is None and not text.endswith(("\n", " ")):
            text += " "

        return ProcessedUtterance(
            raw_text=raw_text,
            text=text,
            intent=post_intent or "dictate",
            action=None,
            post_action=post_action,
        )


def _capitalize_sentences(text: str) -> str:
    """Capitalize the first letter of the text and after sentence breaks."""
    chars = list(text)
    cap_next = True
    for i, ch in enumerate(chars):
        if cap_next and ch.isalpha():
            chars[i] = ch.upper()
            cap_next = False
        elif ch in ".!?\n":
            cap_next = True
    return "".join(chars)


def _trim_silence(
    audio: np.ndarray,
    sample_rate: int,
    rms_threshold: float = 0.004,
    pad_ms: int = 120,
    chunk_ms: int = 20,
) -> np.ndarray:
    """
    Fast (<1 ms) NumPy leading/trailing silence trimmer.

    Replaces the slow ONNX Silero VAD pass inside faster-whisper so short
    push-to-talk utterances return noticeably faster.
    """
    if audio.size == 0:
        return audio
    chunk_size = max(1, int(sample_rate * chunk_ms / 1000))
    n_chunks = audio.size // chunk_size
    if n_chunks == 0:
        return audio
    reshaped = audio[: n_chunks * chunk_size].reshape(n_chunks, chunk_size)
    chunk_rms = np.sqrt(np.mean(reshaped * reshaped, axis=1))
    # Adaptive floor handles quiet microphones while ignoring flat dead air.
    peak_rms = float(np.max(chunk_rms))
    if peak_rms < rms_threshold:
        return np.empty(0, dtype=np.float32)
    active = np.where(chunk_rms >= max(rms_threshold * 0.75, peak_rms * 0.12))[0]
    if active.size == 0:
        return np.empty(0, dtype=np.float32)
    pad_samples = int(sample_rate * pad_ms / 1000)
    start = max(0, int(active[0]) * chunk_size - pad_samples)
    end = min(audio.size, (int(active[-1]) + 1) * chunk_size + pad_samples)
    return audio[start:end]


def inject_text_into_focused_box(text: str, use_clipboard: bool = True) -> bool:
    """
    Type ``text`` into the currently focused desktop text box.

    Uses clipboard paste (Ctrl+V) by default so Unicode, punctuation, and
    multi-word dictation enter reliably and instantaneously; restores the
    user's previous clipboard content afterwards.
    """
    if not text or not PYAUTOGUI_AVAILABLE:
        return False

    if use_clipboard and PYPERCLIP_AVAILABLE:
        previous_clip = None
        try:
            previous_clip = pyperclip.paste()
        except Exception:
            previous_clip = None

        try:
            pyperclip.copy(text)
            time.sleep(0.015)
            pyautogui.hotkey("ctrl", "v")
            # Restore prior clipboard in the background after target app reads it.
            if previous_clip is not None:
                def _restore():
                    time.sleep(0.35)
                    try:
                        if pyperclip.paste() == text:
                            pyperclip.copy(previous_clip)
                    except Exception:
                        pass
                threading.Thread(target=_restore, daemon=True).start()
            return True
        except Exception as e:
            logger.warning("Clipboard paste failed, falling back to write(): %s", e)

    try:
        pyautogui.write(text, interval=0.005)
        return True
    except Exception as e:
        logger.error("Text injection failed: %s", e)
        return False


class VoiceDictationController:
    """
    Manages push-to-talk microphone capture, background STT transcription,
    NLP post-processing, and text/command output into the active application.
    """

    def __init__(
        self,
        backend: str = "auto",
        model_size: str = "tiny.en",
        language: str = "en",
        sample_rate: int = 16000,
        min_recording_seconds: float = 0.20,
        max_recording_seconds: float = 20.0,
        min_rms_energy: float = 0.0025,
        cpu_threads: int = 6,
        pre_roll_seconds: float = 0.20,
        use_clipboard: bool = True,
        nlp_processor: VoiceNLPProcessor | None = None,
        on_command: Callable[[str, str], None] | None = None,
        on_text: Callable[[str], None] | None = None,
    ):
        self.backend_pref = backend
        self.model_size = model_size
        self.language = language
        self.sample_rate = sample_rate
        self.min_recording_seconds = min_recording_seconds
        self.max_recording_seconds = max_recording_seconds
        self.min_rms_energy = min_rms_energy
        self.cpu_threads = max(1, int(cpu_threads))
        self.pre_roll_samples = max(0, int(sample_rate * pre_roll_seconds))
        self.use_clipboard = use_clipboard
        self.nlp = nlp_processor or VoiceNLPProcessor()
        self.on_command = on_command
        self.on_text = on_text

        self._lock = threading.Lock()
        self._stream = None
        self._pre_roll: deque[np.ndarray] = deque()
        self._pre_roll_count = 0
        self._frames: list[np.ndarray] = []
        self._recording_started_at = 0.0

        self._recording = False
        self._transcribing = False
        self._status = "IDLE"
        self._last_text = ""
        self._backend_name: str | None = None
        self._whisper_model = None
        self._model_error: str | None = None

        self._resolve_backend()

    def _resolve_backend(self) -> None:
        if self.backend_pref in ("auto", "faster_whisper"):
            try:
                import faster_whisper  # noqa: F401
                self._backend_name = "faster_whisper"
                return
            except ImportError:
                if self.backend_pref == "faster_whisper":
                    logger.warning("faster-whisper requested but not installed.")
        if self.backend_pref in ("auto", "speech_recognition"):
            try:
                import speech_recognition  # noqa: F401
                self._backend_name = "speech_recognition"
                return
            except ImportError:
                if self.backend_pref == "speech_recognition":
                    logger.warning("SpeechRecognition requested but not installed.")
        self._backend_name = None
        logger.warning(
            "No STT backend installed. Install faster-whisper (recommended) "
            "or SpeechRecognition to enable voice dictation."
        )

    @property
    def available(self) -> bool:
        return SOUNDDEVICE_AVAILABLE and self._backend_name is not None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def is_transcribing(self) -> bool:
        with self._lock:
            return self._transcribing

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def last_text(self) -> str:
        with self._lock:
            return self._last_text

    def preload_model_async(self) -> None:
        """Warm up the microphone stream and STT model in the background."""
        if self.available:
            self._ensure_stream()
        if self._backend_name != "faster_whisper":
            return
        threading.Thread(target=self._ensure_whisper_model, daemon=True).start()

    def _ensure_stream(self) -> bool:
        """Keep a single low-latency audio input stream open across utterances."""
        with self._lock:
            if self._stream is not None:
                return True
        if not SOUNDDEVICE_AVAILABLE:
            return False

        def _audio_cb(indata, frames, time_info, status):
            if status:
                logger.debug("Audio input status: %s", status)
            chunk = indata[:, 0].copy()
            with self._lock:
                if self._recording:
                    self._frames.append(chunk)
                elif self.pre_roll_samples > 0:
                    self._pre_roll.append(chunk)
                    self._pre_roll_count += chunk.size
                    while self._pre_roll_count > self.pre_roll_samples and self._pre_roll:
                        dropped = self._pre_roll.popleft()
                        self._pre_roll_count -= dropped.size

        try:
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=1024,
                callback=_audio_cb,
            )
            stream.start()
            with self._lock:
                self._stream = stream
            logger.info("Voice input stream opened (persistent, sr=%d).", self.sample_rate)
            return True
        except Exception as e:
            logger.error("Failed to open microphone: %s", e)
            with self._lock:
                self._stream = None
                self._status = "MIC ERROR"
            return False

    def _ensure_whisper_model(self):
        if self._whisper_model is not None or self._model_error is not None:
            return self._whisper_model
        try:
            from faster_whisper import WhisperModel
            with self._lock:
                self._status = "LOADING MODEL..."
            logger.info(
                "Loading faster-whisper model '%s' (cpu, int8, threads=%d)...",
                self.model_size,
                self.cpu_threads,
            )
            self._whisper_model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=self.cpu_threads,
            )
            logger.info("faster-whisper model '%s' ready.", self.model_size)
            with self._lock:
                if not self._recording and not self._transcribing:
                    self._status = "READY"
            return self._whisper_model
        except Exception as e:
            self._model_error = str(e)
            logger.error("Could not load faster-whisper model: %s", e)
            with self._lock:
                self._status = "MODEL ERROR"
            return None

    def start_recording(self) -> bool:
        """Start capturing microphone audio immediately using the warm stream."""
        if not self.available:
            with self._lock:
                self._status = "MIC/STT UNAVAILABLE"
            return False
        if not self._ensure_stream():
            return False

        with self._lock:
            if self._recording or self._transcribing:
                return False
            self._frames = list(self._pre_roll)
            self._pre_roll.clear()
            self._pre_roll_count = 0
            self._recording = True
            self._recording_started_at = time.monotonic()
            self._status = "LISTENING..."
        logger.info("Voice recording started.")
        return True

    def stop_and_transcribe(self) -> None:
        """Stop capturing and process the recorded utterance on a background thread."""
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            frames = self._frames
            self._frames = []
            duration = time.monotonic() - self._recording_started_at

        if not frames or duration < self.min_recording_seconds:
            with self._lock:
                self._status = "TOO SHORT"
            return

        audio = np.concatenate(frames).astype(np.float32, copy=False)
        trimmed = _trim_silence(audio, self.sample_rate, rms_threshold=self.min_rms_energy)
        if trimmed.size < int(self.sample_rate * 0.12):
            with self._lock:
                self._status = "NO SPEECH"
            rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
            logger.info("Voice capture discarded (low RMS=%.5f, dur=%.2fs).", rms, duration)
            return

        with self._lock:
            self._transcribing = True
            self._status = "TRANSCRIBING..."

        threading.Thread(
            target=self._transcribe_worker,
            args=(trimmed,),
            daemon=True,
        ).start()

    def check_max_duration(self) -> None:
        """Auto-stop if recording reaches ``max_recording_seconds``."""
        with self._lock:
            if not self._recording:
                return
            elapsed = time.monotonic() - self._recording_started_at
        if elapsed >= self.max_recording_seconds:
            logger.info("Max recording duration reached (%.1fs); transcribing.", self.max_recording_seconds)
            self.stop_and_transcribe()

    def _transcribe_worker(self, audio: np.ndarray) -> None:
        t0 = time.monotonic()
        try:
            raw_text = self._run_stt(audio)
            stt_ms = int((time.monotonic() - t0) * 1000)
            result = self.nlp.process(raw_text)
            logger.info(
                "Voice STT (%dms) raw=%r -> intent=%s text=%r post=%s",
                stt_ms,
                raw_text,
                result.intent,
                result.text,
                result.post_action,
            )

            if result.intent == "empty":
                with self._lock:
                    self._status = "NO SPEECH"
                return

            if result.intent != "dictate" and result.action:
                if self.on_command is not None:
                    self.on_command(result.action, result.intent)
                with self._lock:
                    self._last_text = result.text
                    self._status = f"CMD: {result.intent.upper()}"
                return

            ok = inject_text_into_focused_box(result.text, use_clipboard=self.use_clipboard)
            if ok and result.post_action:
                time.sleep(0.06)
                if self.on_command is not None:
                    self.on_command(result.post_action, result.intent)
            if ok and self.on_text is not None:
                self.on_text(result.text)
            preview = result.text[:24] + ("..." if len(result.text) > 24 else "")
            if ok and result.post_action:
                tag = "SEARCHED" if "search" in result.intent else "SENT"
                status_msg = f"{tag}: {preview}"
            else:
                status_msg = f"TYPED: {preview}" if ok else "TYPE FAILED"
            with self._lock:
                self._last_text = result.text
                self._status = status_msg
        except Exception as e:
            logger.error("Voice transcription failed: %s", e)
            with self._lock:
                self._status = "STT ERROR"
        finally:
            with self._lock:
                self._transcribing = False

    def _run_stt(self, audio: np.ndarray) -> str:
        if self._backend_name == "faster_whisper":
            model = self._ensure_whisper_model()
            if model is None:
                raise RuntimeError(self._model_error or "Whisper model unavailable")
            lang = None if self.language in ("", "auto") else self.language
            segments, _ = model.transcribe(
                audio,
                language=lang,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
                without_timestamps=True,
            )
            return " ".join(seg.text.strip() for seg in segments if seg.text.strip())

        if self._backend_name == "speech_recognition":
            import speech_recognition as sr
            pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16).tobytes()
            recognizer = sr.Recognizer()
            audio_data = sr.AudioData(pcm16, self.sample_rate, 2)
            lang = self.language if self.language not in ("", "auto") else "en-US"
            return recognizer.recognize_google(audio_data, language=lang)

        raise RuntimeError("No STT backend available")

    def close(self) -> None:
        """Release the microphone stream cleanly on shutdown."""
        with self._lock:
            self._recording = False
            stream = self._stream
            self._stream = None
            self._frames = []
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
