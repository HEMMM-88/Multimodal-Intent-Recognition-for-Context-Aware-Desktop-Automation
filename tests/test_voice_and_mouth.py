"""
tests/test_voice_and_mouth.py
Unit tests for mouth-pinch detection and voice NLP post-processing.

Runs completely offline without requiring a camera, microphone, or model download.
"""

import pathlib
import sys
import unittest
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mouth_detector import MouthTracker, compute_mouth_region, evaluate_mouth_pinch
from voice_input import VoiceNLPProcessor, _trim_silence
import numpy as np


def _pt(x: float, y: float):
    return SimpleNamespace(x=x, y=y, z=0.0)


def _make_face_landmarks(cx: float = 0.5, cy: float = 0.5, width: float = 0.08):
    lms = [_pt(0.0, 0.0) for _ in range(300)]
    lms[13] = _pt(cx, cy - 0.005)
    lms[14] = _pt(cx, cy + 0.005)
    lms[61] = _pt(cx - width / 2.0, cy)
    lms[291] = _pt(cx + width / 2.0, cy)
    return lms


def _make_hand_landmarks(pinch_x: float, pinch_y: float, pinch_gap: float = 0.01, palm_span: float = 0.10):
    lms = [_pt(pinch_x, pinch_y + 0.1) for _ in range(21)]
    lms[4] = _pt(pinch_x - pinch_gap / 2.0, pinch_y)
    lms[8] = _pt(pinch_x + pinch_gap / 2.0, pinch_y)
    lms[5] = _pt(pinch_x - palm_span / 2.0, pinch_y + 0.08)
    lms[17] = _pt(pinch_x + palm_span / 2.0, pinch_y + 0.08)
    return lms


class TestMouthPinchDetection(unittest.TestCase):
    def test_pinch_near_mouth_triggers(self):
        mouth = compute_mouth_region(_make_face_landmarks(0.5, 0.5, 0.08), timestamp=1.0)
        hand = _make_hand_landmarks(0.52, 0.52, pinch_gap=0.015, palm_span=0.10)
        matched, norm_dist, mid = evaluate_mouth_pinch(hand, mouth, pinch_ratio=0.50, proximity_ratio=1.8)
        self.assertTrue(matched)
        self.assertLess(norm_dist, 1.0)
        self.assertIsNotNone(mid)

    def test_pinch_far_from_mouth_does_not_trigger(self):
        mouth = compute_mouth_region(_make_face_landmarks(0.5, 0.5, 0.08), timestamp=1.0)
        hand = _make_hand_landmarks(0.85, 0.85, pinch_gap=0.015, palm_span=0.10)
        matched, _, _ = evaluate_mouth_pinch(hand, mouth, pinch_ratio=0.50, proximity_ratio=1.8)
        self.assertFalse(matched)

    def test_open_fingers_near_mouth_do_not_trigger(self):
        mouth = compute_mouth_region(_make_face_landmarks(0.5, 0.5, 0.08), timestamp=1.0)
        hand = _make_hand_landmarks(0.50, 0.50, pinch_gap=0.09, palm_span=0.10)
        matched, _, _ = evaluate_mouth_pinch(hand, mouth, pinch_ratio=0.50, proximity_ratio=1.8)
        self.assertFalse(matched)

    def test_mouth_tracker_caches_when_hand_covers_lips(self):
        tracker = MouthTracker(cache_seconds=2.0, detect_every_n_frames=2, pinch_ratio=0.50, proximity_ratio=1.8)
        tracker.update_from_landmarks(_make_face_landmarks(0.5, 0.5, 0.08), now=10.0)
        # FaceMesh returns None because the hand covers the mouth at t=11.0
        tracker.update_from_landmarks(None, now=11.0)
        hand = _make_hand_landmarks(0.50, 0.51, pinch_gap=0.015, palm_span=0.10)
        matched, _, _, mouth = tracker.check_hands([hand], now=11.0)
        self.assertTrue(matched)
        self.assertIsNotNone(mouth)
        # After cache expires, no match should occur.
        matched_expired, _, _, mouth_expired = tracker.check_hands([hand], now=12.5)
        self.assertFalse(matched_expired)
        self.assertIsNone(mouth_expired)


class TestVoiceNLPProcessor(unittest.TestCase):
    def setUp(self):
        self.nlp = VoiceNLPProcessor()

    def test_basic_dictation_capitalization(self):
        res = self.nlp.process("hello world how are you")
        self.assertEqual(res.intent, "dictate")
        self.assertEqual(res.text, "Hello world how are you")
        self.assertIsNone(res.action)

    def test_filler_removal_and_spoken_punctuation(self):
        res = self.nlp.process("um hello comma uh how are you question mark")
        self.assertEqual(res.intent, "dictate")
        self.assertEqual(res.text, "Hello, how are you?")

    def test_new_line_and_sentence_capitalization(self):
        res = self.nlp.process("first line new line second line period next sentence")
        self.assertEqual(res.intent, "dictate")
        self.assertEqual(res.text, "First line\nSecond line. Next sentence")

    def test_strips_whisper_noise_markers(self):
        res = self.nlp.process("[BLANK_AUDIO] (silence)")
        self.assertEqual(res.intent, "empty")
        self.assertEqual(res.text, "")

    def test_standalone_voice_commands_detected(self):
        self.assertEqual(self.nlp.process("send message.").intent, "send_message")
        self.assertEqual(self.nlp.process("send message.").action, "key:enter")
        self.assertEqual(self.nlp.process("undo that").action, "key:ctrl+z")
        self.assertEqual(self.nlp.process("select all").action, "key:ctrl+a")

    def test_command_words_inside_sentence_stay_dictation(self):
        res = self.nlp.process("please send message to alex tomorrow")
        self.assertEqual(res.intent, "dictate")
        self.assertEqual(res.text, "Please send message to alex tomorrow")
        self.assertIsNone(res.post_action)

    def test_trailing_search_and_send_submit(self):
        r1 = self.nlp.process("best laptops under 50000 and search")
        self.assertEqual(r1.intent, "search_submit")
        self.assertEqual(r1.text, "Best laptops under 50000")
        self.assertEqual(r1.post_action, "key:enter")

        r2 = self.nlp.process("weather tomorrow, click search.")
        self.assertEqual(r2.intent, "search_submit")
        self.assertEqual(r2.text, "Weather tomorrow")
        self.assertEqual(r2.post_action, "key:enter")

        r3 = self.nlp.process("good morning bro and send")
        self.assertEqual(r3.intent, "send_submit")
        self.assertEqual(r3.text, "Good morning bro")
        self.assertEqual(r3.post_action, "key:enter")

    def test_leading_search_for_query(self):
        res = self.nlp.process("search for python tutorials.")
        self.assertEqual(res.intent, "search_submit")
        self.assertEqual(res.text, "Python tutorials")
        self.assertEqual(res.post_action, "key:enter")

    def test_standalone_search_and_clear_box(self):
        self.assertEqual(self.nlp.process("search").action, "key:enter")
        self.assertEqual(self.nlp.process("click search").action, "key:enter")
        self.assertEqual(self.nlp.process("clear box").action, "clear_box")

    def test_search_phrase_inside_dictation_stays_dictation(self):
        res = self.nlp.process("binary search algorithm")
        self.assertEqual(res.intent, "dictate")
        self.assertIsNone(res.post_action)

    def test_trim_silence_removes_dead_air(self):
        sr = 16000
        silence = np.zeros(sr, dtype=np.float32)
        tone = 0.05 * np.sin(2 * np.pi * 440 * np.arange(sr // 2, dtype=np.float32) / sr)
        clip = np.concatenate([silence, tone, silence])
        trimmed = _trim_silence(clip, sr, rms_threshold=0.003, pad_ms=60)
        self.assertGreater(trimmed.size, 0)
        self.assertLess(trimmed.size, sr)
        self.assertEqual(_trim_silence(silence, sr, rms_threshold=0.003).size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
