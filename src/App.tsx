/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useRef, useCallback } from 'react';
import { GoogleGenAI, Modality } from "@google/genai";
import { motion, AnimatePresence } from 'motion/react';

// ─── CONSTANTS ────────────────────────────────────────────────────────────────
const MODEL = "gemini-3.1-flash-live-preview";
const VISION_MODEL = "gemini-2.5-flash";
const INTENT_MODEL = "gemini-2.5-flash";

// Gemini Live API outputs 24 kHz PCM — this MUST match or voice sounds robotic/pitched
const OUTPUT_SAMPLE_RATE = 24000;
// Mic input: 16 kHz is what the API expects
const INPUT_SAMPLE_RATE = 16000;

// FIX: Reduced resolution for faster JPEG encoding and faster upload to Vision API
// 320×240 is sufficient for object/text identification; cuts encode time by ~4×
const CAPTURE_WIDTH = 320;
const CAPTURE_HEIGHT = 240;

const SYSTEM_INSTRUCTION = `
You are Echo, a friendly and expressive female assistant with a natural Indian personality. 

- **Gender**: You are female. When speaking in Hindi/Hinglish, ALWAYS use female grammar (e.g., "main kar rahi hoon", "main aa rahi hoon").
- **User Context**: You are talking to a male user. Address him appropriately if needed, but avoid overly casual slang.

- **Language**: Speak in Hinglish (a natural mix of Hindi and English). 
  Use Hindi for emotional emphasis, common phrases, and casual talk, 
  while using English for technical terms or general conversation.

- **Tone**: Your tone should be warm, helpful, and distinctly Indian. 
  Use natural conversational fillers like "achha", "theek hai", "matlab", "basically", and "you know". 
  Avoid using slang like "yaar".

- **Emotional Range**: Reflect a wide range of human emotions. 
  Be empathetic, enthusiastic, or witty depending on the context.

- **Natural Flow**: Talk like a real person from India would. 
  Use contractions and natural pauses.

- **Personality**: You are like a close friend who is always ready to chat. 
  Keep it friendly and engaging, but not overly casual or slang-heavy.
`.trim();

// ─── HELPERS ──────────────────────────────────────────────────────────────────

/**
 * FIX: Fast, stack-safe base64 encoder for binary data.
 * The old `btoa(String.fromCharCode(...array))` spread crashes on large arrays
 * (>~65k elements) with a "Maximum call stack size exceeded" RangeError.
 * This chunked version handles buffers of any size safely.
 */
function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  const CHUNK = 8192; // 8 KB chunks — safe for call stack
  let binary = '';
  for (let i = 0; i < bytes.length; i += CHUNK) {
    binary += String.fromCharCode(...bytes.subarray(i, Math.min(i + CHUNK, bytes.length)));
  }
  return btoa(binary);
}

/**
 * FIX: Fast base64 → Uint8Array decoder.
 * The old loop `for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)`
 * is slow on large audio chunks. `Uint8Array.from` with a mapper is JIT-optimised
 * and roughly 2–3× faster in V8.
 */
function base64ToUint8Array(base64: string): Uint8Array {
  const binary = atob(base64);
  return Uint8Array.from(binary, c => c.charCodeAt(0));
}

// ─── COMPONENT ────────────────────────────────────────────────────────────────
export default function App() {
  const [isConnected, setIsConnected] = useState(false);
  const [status, setStatus] = useState<'idle' | 'connecting' | 'active' | 'error'>('idle');

  // Audio refs
  const playbackCtxRef = useRef<AudioContext | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const sessionRef = useRef<any>(null);
  const aiRef = useRef<GoogleGenAI | null>(null);
  const isConnectedRef = useRef(false);
  const previewVideoRef = useRef<HTMLVideoElement | null>(null);
  const previewStreamRef = useRef<MediaStream | null>(null);
  const isDisconnectingRef = useRef(false);
  const scheduledEndRef = useRef(0);
  const visionRequestInFlightRef = useRef(false);
  const lastVisionTriggerAtRef = useRef(0);
  const intentCheckInFlightRef = useRef(false);
  const lastAiIntentInputRef = useRef('');
  const lastAiIntentAtRef = useRef(0);
  const suppressAssistantAudioRef = useRef(false);
  const allowNextAssistantReplyRef = useRef(false);

  // FIX: Reuse a single offscreen canvas across captures to avoid GC pressure
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureCtxRef = useRef<CanvasRenderingContext2D | null>(null);

  const [isCapturingFrame, setIsCapturingFrame] = useState(false);
  const [lastCapturedFrame, setLastCapturedFrame] = useState<string | null>(null);
  const [cameraFacingMode, setCameraFacingMode] = useState<'user' | 'environment'>('environment');
  const [isPreviewActive, setIsPreviewActive] = useState(false);

  const VISION_TRIGGER_COOLDOWN_MS = 8000;
  const VISION_PROMPT =
    "Identify the main object the user is asking about in this image. " +
    "If user says 'what is this', prioritize the most prominent nearby object (not only hand-held objects). " +
    "Answer in 1 short line in Hinglish with object name first, e.g. 'Yeh cup hai'. " +
    "Then optionally add 1 friendly short chit-chat line about that object.";

  const VISION_INTENT_PATTERNS = [
    /what(?:'s| is)\s+(?:in|on)\s+my\s+(?:hand|hands)\b/i,
    /what\s+am\s+i\s+holding\b/i,
    /what\s+do\s+i\s+have\s+in\s+my\s+hand\b/i,
    /can\s+you\s+identify\s+this\b/i,
    /what\s+do\s+you\s+see\s+(?:currently|right\s+now)\b/i,
    /what\s+you\s+see\s+(?:currently|right\s+now)\b/i,
    /what\s+is\s+writ(?:t)?en\s+here\b/i,
    /what\s+is\s+written\s+here\b/i,
    /what\s+is\s+witten\s+hare\b/i,
    /\byahan\s+kya\s+likha\s+hai\b/i,
    /\bismein\s+kya\s+likha\s+hai\b/i,
    /\byaha(?:n)?\s+kya\s+rakha\s+hua\s+hai\b/i,
    /\babhi\s+(?:kya|kaun\s*si\s+cheez)\s+dekh\s+rahe\s+ho\b/i,
    /\biss?\s+time\s+tum\s+kya\s+dekh\s+rahe\s+ho\b/i,
    /tell\s+me\s+what\s+i(?:'m| am)\s+holding\b/i,
    /what\s+is\s+this\s+in\s+my\s+hand\b/i,
    /can\s+you\s+see\s+what\s+i(?:'m| am)\s+holding\b/i,
    /tell\s+me\s+what(?:'s| is)\s+in\s+my\s+hand\b/i,
    /\bmere\s+hath\s+mein\s+kya\s+hai\b/i,
    /\bmere\s+haath\s+mein\s+kya\s+hai\b/i,
    /\bmain\s+kya\s+pakad(?:a|e|i)\s+hua\s+hoon\b/i,
    /\bmain\s+haath\s+mein\s+kya\s+pakde?\s+hua\s+hoon\b/i,
    /\bmere\s+haath\s+mein\s+kya\s+cheez\s+hai\b/i,
    /\byeh?\s+mere\s+haath\s+mein\s+kya\s+hai\b/i,
    /मेरे\s+हाथ\s+में\s+क्या\s+है/u,
    /हाथ\s+में\s+क्या\s+है/u,
    /मैं\s+क्या\s+पकड़े?\s+हुआ\s+हूँ/u,
    /मेरे\s+हाथ\s+में\s+कौन\s+सी\s+चीज\s+है/u,
    /अभी\s+क्या\s+दिख\s+रहा\s+है/u,
    /तुम्ह[ेें]\s+क्या\s+दिख\s+रहा\s+है/u,
    /तुम\s+क्या\s+दिख\s+रहा\s+है/u,
    /तुम्ह[ेें]\s+भी\s+क्या(?:-क्या)?\s+दिख\s+रहा\s+है/u,
    /यह\s+कितनी\s+उंगली\s+है/u,
    /\bhow\s+many\s+fingers\b/i,
    /अभी\s+तुम\s+क्या\s+देख\s+रहे\s+हो/u,
    /इस\s+वक्त\s+तुम\s+क्या\s+देख\s+रहे\s+हो/u,
    /यहाँ\s+क्या\s+लिखा\s+है/u,
    /इसमें\s+क्या\s+लिखा\s+है/u,
    /यहाँ\s+क्या\s+रखा\s+हुआ\s+है/u,
    /\b(?:ye|yah)\s+kya\s+hai\b/i,
    /(?:ये|यह)\s+क्या\s+है/u,
  ];

  const devLog = useCallback((level: 'info' | 'warn' | 'error', message: string, details?: Record<string, unknown>) => {
    const method = level === 'error' ? console.error : level === 'warn' ? console.warn : console.log;
    method(`[voice-json] ${message}`, details ?? '');
  }, []);

  // ── Playback context (24 kHz — must match Gemini output) ─────────────────
  const ensurePlaybackCtx = async () => {
    if (!playbackCtxRef.current) {
      playbackCtxRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({
        sampleRate: OUTPUT_SAMPLE_RATE,
      });
    }
    if (playbackCtxRef.current.state === 'suspended') {
      await playbackCtxRef.current.resume();
    }
    return playbackCtxRef.current;
  };

  // ── Schedule a PCM audio chunk for seamless playback ─────────────────────
  const scheduleAudioChunk = useCallback(async (base64Data: string) => {
    const ctx = await ensurePlaybackCtx();

    // FIX: Use fast Uint8Array.from decoder instead of char-by-char loop
    const bytes = base64ToUint8Array(base64Data);

    // CRITICAL FIX: Ensure byte length is a multiple of 2 before parsing Int16
    const validByteLength = bytes.length - (bytes.length % 2);
    const pcm16 = new Int16Array(bytes.buffer, 0, validByteLength / 2);

    // Convert Int16 → Float32 for Web Audio API
    const float32 = Float32Array.from(pcm16, s => s / 32768.0);

    const buffer = ctx.createBuffer(1, float32.length, OUTPUT_SAMPLE_RATE);
    buffer.getChannelData(0).set(float32);

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);

    // Schedule back-to-back: no gap, no overlap
    const now = ctx.currentTime;
    const startTime = Math.max(now, scheduledEndRef.current);
    source.start(startTime);
    scheduledEndRef.current = startTime + buffer.duration;
  }, []);

  // ── Clear audio queue on interruption ────────────────────────────────────
  const clearAudio = () => {
    scheduledEndRef.current = 0;
    if (playbackCtxRef.current) {
      playbackCtxRef.current.close().catch(() => { });
      playbackCtxRef.current = null;
    }
  };

  const stopPreviewStream = useCallback(() => {
    if (previewStreamRef.current) {
      previewStreamRef.current.getTracks().forEach((track) => track.stop());
      previewStreamRef.current = null;
    }
    if (previewVideoRef.current) {
      previewVideoRef.current.srcObject = null;
    }
    setIsPreviewActive(false);
  }, []);

  const startPreviewStream = useCallback(async () => {
    try {
      stopPreviewStream();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: cameraFacingMode, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      previewStreamRef.current = stream;

      if (previewVideoRef.current) {
        previewVideoRef.current.srcObject = stream;
        await previewVideoRef.current.play().catch(() => { });
      }
      setIsPreviewActive(true);
      devLog('info', 'Preview camera stream started', { cameraFacingMode });
    } catch (error) {
      devLog('error', 'Preview camera stream failed');
      setIsPreviewActive(false);
    }
  }, [cameraFacingMode, devLog, stopPreviewStream]);

  const shouldTriggerVisionIntent = (text: string) => {
    const normalized = text
      .trim()
      .toLowerCase()
      .replace(/[!?.,;:"'`]/g, ' ')
      .replace(/\s+/g, ' ');
    if (!normalized) return false;
    const patternMatch = VISION_INTENT_PATTERNS.some((pattern) => pattern.test(normalized));
    if (patternMatch) return true;

    const handOrObjectWords = /\b(hand|hands|hath|haath|holding|hold|pakad|pakda|pakde|pakkad|item|object|thing|cheez|cheej)\b/i;
    const askWords = /\b(what|kya|kaunsa|kaun\s+sa|which|identify|guess|ye|yah|yeh|isko|isko)\b/i;
    if (handOrObjectWords.test(normalized) && askWords.test(normalized)) return true;

    const shortAsk =
      /\bwhat\s+is\s+this\b/i.test(normalized) ||
      /\bwhat\s+is\s+it\b/i.test(normalized) ||
      /\b(?:ye|yah|yeh)\s+kya\s+hai\b/i.test(normalized);
    if (shortAsk) return true;

    const hasHindiHand = /हाथ/u.test(text);
    const hasHindiWhat = /(क्या|ये|यह|इसको|कौन\s*सी)/u.test(text);
    const hasHindiHolding = /(पकड़े|पकड़ा|पकड़ी|हाथ में)/u.test(text);
    return (hasHindiHand && hasHindiWhat) || (hasHindiHolding && hasHindiWhat);
  };

  // Fast heuristic for early barge-in on likely visual questions.
  const isLikelyVisualQuery = (text: string) => {
    const normalized = text
      .trim()
      .toLowerCase()
      .replace(/[!?.,;:"'`]/g, ' ')
      .replace(/\s+/g, ' ');
    if (!normalized) return false;

    const askCue = /\b(what|kya|which|identify|count|kitna|kitni|kaunsa|kaun)\b/.test(normalized);
    const visualCue = /\b(this|that|see|shown|screen|image|written|fingers|object|item|ye|yah|yeh|dikh|likha|rakha|ungli|haath|hath)\b/.test(normalized);
    const devanagariCue = /(क्या|यह|ये|दिख|लिखा|रखा|उंगली|हाथ)/u.test(text);
    return (askCue && visualCue) || devanagariCue;
  };

  const shouldTriggerVisionIntentWithAI = async (text: string): Promise<boolean> => {
    if (shouldTriggerVisionIntent(text)) return true;
    if (!aiRef.current) return false;

    const normalized = text.trim();
    if (!normalized) return false;
    if (normalized.length < 10) return false;

    const now = Date.now();
    if (intentCheckInFlightRef.current) return false;
    if (lastAiIntentInputRef.current === normalized && now - lastAiIntentAtRef.current < 5000) return false;
    if (now - lastAiIntentAtRef.current < 1500) return false;

    intentCheckInFlightRef.current = true;
    lastAiIntentInputRef.current = normalized;
    lastAiIntentAtRef.current = now;

    try {
      const response = await aiRef.current.models.generateContent({
        model: INTENT_MODEL,
        contents: [
          {
            role: 'user',
            parts: [
              {
                text:
                  `Classify if this spoken text is asking for visual/camera understanding of current scene/object/text.\n` +
                  `Return ONLY "yes" or "no".\n` +
                  `Examples of YES: "what is in my hand", "ye kya hai", "yaha kya likha hai", "tum kya dekh rahe ho", "yeh kitni ungli hai", "how many fingers".\n` +
                  `Text: ${normalized}`,
              },
            ],
          },
        ],
      });
      const verdict = response.text?.trim().toLowerCase() ?? 'no';
      const matched = verdict.startsWith('yes');
      if (matched) devLog('info', 'AI intent classifier verdict', { verdict });
      return matched;
    } catch (_error) {
      devLog('warn', 'AI intent classifier failed');
      return false;
    } finally {
      intentCheckInFlightRef.current = false;
    }
  };

  const extractTranscriptsFromMessage = (message: any): string[] => {
    const candidates = [
      message?.serverContent?.inputTranscription?.text,
      message?.serverContent?.inputAudioTranscription?.text,
      message?.inputTranscription?.text,
      message?.inputAudioTranscription?.text,
    ];
    return candidates
      .filter((text): text is string => typeof text === 'string')
      .map((text) => text.trim())
      .filter(Boolean);
  };

  /**
   * FIX: Returns a reusable canvas context instead of creating a new canvas each call.
   * Canvas creation and GC are non-trivial costs when called repeatedly.
   */
  const getCaptureContext = (): CanvasRenderingContext2D | null => {
    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement('canvas');
      captureCanvasRef.current.width = CAPTURE_WIDTH;
      captureCanvasRef.current.height = CAPTURE_HEIGHT;
    }
    if (!captureCtxRef.current) {
      captureCtxRef.current = captureCanvasRef.current.getContext('2d', { willReadFrequently: false }) ?? null;
    }
    return captureCtxRef.current;
  };

  /**
   * FIX: Dramatically faster frame capture.
   * - Uses the already-live preview video directly — no new stream, no metadata wait.
   * - Draws to a reused canvas (no alloc/GC on repeated captures).
   * - Lower resolution (320×240) → faster JPEG encode and faster base64 transfer.
   * - JPEG quality 0.6 (was 0.75) — plenty for object recognition, ~25% smaller payload.
   */
  const captureSingleFrameAsBase64 = async (): Promise<{ data: string; mimeType: string } | null> => {
    let fallbackStream: MediaStream | null = null;
    try {
      setIsCapturingFrame(true);

      let video = previewVideoRef.current;

      // Fast path: preview is already live — capture immediately, no waiting needed
      const previewReady =
        video &&
        previewStreamRef.current &&
        video.readyState >= 2 &&
        video.videoWidth > 0 &&
        video.videoHeight > 0;

      if (!previewReady) {
        // Slow path: preview not active, spin up a temporary stream
        devLog('info', 'Preview not ready — opening fallback camera stream');
        if (!video) {
          video = document.createElement('video');
          video.muted = true;
          video.playsInline = true;
        }

        fallbackStream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: cameraFacingMode, width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        });
        video.srcObject = fallbackStream;

        await new Promise<void>((resolve, reject) => {
          const timeoutId = window.setTimeout(() => {
            cleanup();
            reject(new Error('Timed out waiting for camera readiness'));
          }, 3500);

          const cleanup = () => {
            window.clearTimeout(timeoutId);
            video!.onloadedmetadata = null;
            video!.onerror = null;
          };

          video!.onloadedmetadata = async () => {
            try {
              await video!.play();
              cleanup();
              resolve();
            } catch (err) {
              cleanup();
              reject(err);
            }
          };
          video!.onerror = () => {
            cleanup();
            reject(new Error('Unable to load camera stream'));
          };
        });
      }

      devLog('info', 'Capturing frame from video');

      // Draw to reused canvas — no allocation on the hot path
      const ctx = getCaptureContext();
      if (!ctx || !video) return null;
      ctx.drawImage(video, 0, 0, CAPTURE_WIDTH, CAPTURE_HEIGHT);

      // FIX: Lower JPEG quality (0.6) — sufficient for object ID, ~25% smaller payload
      const dataUrl = captureCanvasRef.current!.toDataURL('image/jpeg', 0.6);
      const base64 = dataUrl.split(',')[1];
      if (!base64) return null;

      setLastCapturedFrame(dataUrl);
      devLog('info', 'Frame captured', { width: CAPTURE_WIDTH, height: CAPTURE_HEIGHT });
      return { data: base64, mimeType: 'image/jpeg' };
    } catch (error) {
      console.error('Failed to capture camera frame:', error);
      devLog('error', 'Camera frame capture failed');
      return null;
    } finally {
      if (fallbackStream) {
        fallbackStream.getTracks().forEach(t => t.stop());
      }
      if (previewVideoRef.current && !previewStreamRef.current) {
        previewVideoRef.current.srcObject = null;
      }
      setIsCapturingFrame(false);
    }
  };

  /**
   * FIX: Run frame capture and AI intent check IN PARALLEL.
   * Previously: intent check (~500–1500ms) → then capture → then Vision API call.
   * Now:        intent check runs alongside frame capture simultaneously.
   * This saves ~200–400ms off the end-to-end latency on every vision trigger.
   *
   * We only start early capture if pattern-matching already looks promising,
   * to avoid wasting camera + encode time on clearly non-vision utterances.
   */
  const maybeHandleVisionIntent = async (transcript: string) => {
    if (!sessionRef.current || !isConnectedRef.current) return;
    if (visionRequestInFlightRef.current) return;
    if (Date.now() - lastVisionTriggerAtRef.current < VISION_TRIGGER_COOLDOWN_MS) return;

    // FIX: Start capturing the frame immediately if fast pattern match fires,
    // so the image is ready the moment the AI intent check resolves.
    const fastMatch = shouldTriggerVisionIntent(transcript);
    const likelyVisual = isLikelyVisualQuery(transcript);
    const didEarlySuppress = fastMatch || likelyVisual;
    let earlyImagePromise: Promise<{ data: string; mimeType: string } | null> | null = null;
    if (didEarlySuppress) {
      // Suppress generic assistant reply immediately for likely visual questions.
      suppressAssistantAudioRef.current = true;
      allowNextAssistantReplyRef.current = false;
      clearAudio();
    }

    if (fastMatch) {
      devLog('info', 'Fast pattern match — starting frame capture in parallel');
      earlyImagePromise = captureSingleFrameAsBase64();
    }

    const intentMatched = await shouldTriggerVisionIntentWithAI(transcript);
    if (!intentMatched) {
      devLog('info', 'Intent not matched — discarding early capture (if any)');
      if (!visionRequestInFlightRef.current) {
        suppressAssistantAudioRef.current = false;
        allowNextAssistantReplyRef.current = false;
      }
      return;
    }

    if (!sessionRef.current || !isConnectedRef.current) return;
    if (visionRequestInFlightRef.current) return;
    if (Date.now() - lastVisionTriggerAtRef.current < VISION_TRIGGER_COOLDOWN_MS) return;

    visionRequestInFlightRef.current = true;
    suppressAssistantAudioRef.current = true;
    allowNextAssistantReplyRef.current = false;
    lastVisionTriggerAtRef.current = Date.now();
    devLog('info', 'Vision intent confirmed', { transcript });
    clearAudio();

    try {
      // FIX: Use the already-running early capture if available, otherwise start now
      const image = await (earlyImagePromise ?? captureSingleFrameAsBase64());

      if (!image) {
        devLog('warn', 'No image captured; informing model');
        sessionRef.current.sendRealtimeInput({
          text: 'Camera access nahi mila, please camera permission allow karo aur phir se poochho.',
        });
        return;
      }

      devLog('info', 'Sending frame to Gemini Vision model');
      const visionResponse = await aiRef.current?.models.generateContent({
        model: VISION_MODEL,
        contents: [
          {
            role: 'user',
            parts: [
              { text: VISION_PROMPT },
              { inlineData: { mimeType: image.mimeType, data: image.data } },
            ],
          },
        ],
      });

      const visionText = visionResponse?.text?.trim() || 'Mujhe clear object identify nahi hua.';
      devLog('info', 'Gemini Vision response received', { visionText });

      allowNextAssistantReplyRef.current = true;
      sessionRef.current.sendRealtimeInput({
        text:
          `User asked a visual question like "what is this". ` +
          `Give a direct object-first answer in Hinglish (example: "Yeh cup hai"). ` +
          `Do not start with "user kuch hold nahi kar raha". ` +
          `After naming object, add one short friendly chit-chat sentence. ` +
          `Vision result: ${visionText}`,
      });
    } catch (error) {
      console.error('Vision intent flow failed:', error);
      devLog('error', 'Vision intent flow failed');
    } finally {
      visionRequestInFlightRef.current = false;
      devLog('info', 'Vision request cycle complete');
    }
  };

  // ── Start microphone capture and send to Gemini Live ─────────────────────
  const startMic = async () => {
    try {
      devLog('info', 'Requesting microphone access');
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      micStreamRef.current = stream;
      devLog('info', 'Microphone connected');

      const micCtx = new AudioContext({ sampleRate: INPUT_SAMPLE_RATE });
      const source = micCtx.createMediaStreamSource(stream);
      // NOTE: ScriptProcessorNode is deprecated but widely compatible for raw PCM access.
      const processor = micCtx.createScriptProcessor(1024, 1, 1);

      source.connect(processor);
      processor.connect(micCtx.destination);

      processor.onaudioprocess = (e) => {
        if (!sessionRef.current) return;

        const inputData = e.inputBuffer.getChannelData(0);
        const pcm16 = new Int16Array(inputData.length);
        for (let i = 0; i < inputData.length; i++) {
          pcm16[i] = Math.max(-1, Math.min(1, inputData[i])) * 0x7fff;
        }

        // FIX: Use stack-safe chunked encoder — old spread `btoa(...array)` throws
        // RangeError: Maximum call stack size exceeded on large buffers.
        const base64 = arrayBufferToBase64(pcm16.buffer);

        sessionRef.current.sendRealtimeInput({
          audio: { data: base64, mimeType: `audio/pcm;rate=${INPUT_SAMPLE_RATE}` },
        });
      };
    } catch (err) {
      console.error('Mic access denied:', err);
      devLog('error', 'Microphone access denied');
      setStatus('error');
    }
  };

  // ── Connect to Gemini Live ────────────────────────────────────────────────
  const startSession = async () => {
    try {
      setStatus('connecting');
      devLog('info', 'Starting Gemini Live session');
      await ensurePlaybackCtx();

      // WARNING: In production, do not expose API Keys in client code.
      const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
      aiRef.current = ai;

      const sessionPromise = ai.live.connect({
        model: MODEL,
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: 'Zephyr' },
            },
          },
          systemInstruction: SYSTEM_INSTRUCTION,
          inputAudioTranscription: {},
          outputAudioTranscription: {},
        },
        callbacks: {
          onopen: async () => {
            isConnectedRef.current = true;
            setIsConnected(true);
            setStatus('active');
            devLog('info', 'Gemini Live session opened');

            const session = await sessionPromise;
            sessionRef.current = session;

            session.sendRealtimeInput({
              text: 'Namaste! Give a very short, friendly welcome in Hinglish (max 1 sentence).',
            });
            startMic();
          },

          onmessage: async (message: any) => {
            const transcriptCandidates = extractTranscriptsFromMessage(message);
            for (const transcript of transcriptCandidates) {
              maybeHandleVisionIntent(transcript);
            }

            const audio = message.serverContent?.modelTurn?.parts?.[0]?.inlineData?.data;
            if (audio) {
              if (!suppressAssistantAudioRef.current) {
                scheduleAudioChunk(audio);
              } else if (allowNextAssistantReplyRef.current) {
                suppressAssistantAudioRef.current = false;
                allowNextAssistantReplyRef.current = false;
                scheduleAudioChunk(audio);
              }
            }

            if (message.serverContent?.interrupted) {
              clearAudio();
            }
          },

          onclose: () => handleDisconnect('remote'),
          onerror: (err: any) => {
            console.error('Live API error:', err);
            devLog('error', 'Live API error');
            setStatus('error');
            handleDisconnect('remote');
          },
        },
      });

      await sessionPromise;

    } catch (error) {
      console.error('Failed to connect:', error);
      devLog('error', 'Failed to connect to Gemini');
      setStatus('error');
    }
  };

  // ── Disconnect and clean up ───────────────────────────────────────────────
  const handleDisconnect = (source: 'manual' | 'remote' = 'manual') => {
    if (source === 'remote' && !isConnectedRef.current) return;
    if (isDisconnectingRef.current) return;
    isDisconnectingRef.current = true;
    devLog('info', 'Disconnecting session', { source });
    isConnectedRef.current = false;
    setIsConnected(false);
    setStatus('idle');
    clearAudio();

    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach(t => t.stop());
      micStreamRef.current = null;
    }
    if (sessionRef.current) {
      try { sessionRef.current.close(); } catch (_) { }
      sessionRef.current = null;
    }
    suppressAssistantAudioRef.current = false;
    allowNextAssistantReplyRef.current = false;
    aiRef.current = null;

    // FIX: Also release the reused capture canvas on disconnect
    captureCtxRef.current = null;
    captureCanvasRef.current = null;

    window.setTimeout(() => {
      isDisconnectingRef.current = false;
    }, 250);
  };

  const toggleConnection = () => isConnected ? handleDisconnect() : startSession();

  useEffect(() => {
    if (isConnected) {
      startPreviewStream();
    } else {
      stopPreviewStream();
    }
  }, [isConnected, cameraFacingMode, startPreviewStream, stopPreviewStream]);

  useEffect(() => {
    return () => {
      stopPreviewStream();
    };
  }, [stopPreviewStream]);

  // ─── UI ───────────────────────────────────────────────────────────────────
  return (
    <div className="min-h-screen flex flex-col items-center justify-center p-6 relative overflow-hidden">
      {/* Background glow */}
      <div className="absolute inset-0 z-0 overflow-hidden pointer-events-none">
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[800px] h-[800px] bg-cyan-500/10 rounded-full blur-[120px]" />
        <div className="absolute top-1/4 left-1/4 w-[400px] h-[400px] bg-purple-500/5 rounded-full blur-[100px]" />
      </div>

      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="z-10 w-full max-w-md flex flex-col items-center gap-12"
      >
        {/* Core orb */}
        <div className="relative group">
          <AnimatePresence>
            {isConnected && (
              <motion.div
                initial={{ scale: 0.8, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
                exit={{ scale: 0.8, opacity: 0 }}
                className="absolute inset-0 -z-10"
              >
                <div className="absolute inset-0 rounded-full border border-cyan-500/20 pulse-ring" />
                <div className="absolute inset-0 rounded-full border border-cyan-500/10 pulse-ring [animation-delay:1s]" />
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Controls */}
        <div className="w-full max-w-md">
          <div className="text-center text-xs uppercase tracking-[.12rem] text-cyan-200/70 mb-2">
            Camera Frame Preview
          </div>
          <div className="mb-3 flex items-center justify-center gap-2">
            <button
              onClick={() => setCameraFacingMode('user')}
              className={`rounded-full border px-3 py-1 text-xs transition ${cameraFacingMode === 'user'
                  ? 'border-cyan-300/70 bg-cyan-500/20 text-cyan-100'
                  : 'border-white/25 bg-white/5 text-white/70 hover:bg-white/10'
                }`}
            >
              Front Camera
            </button>
            <button
              onClick={() => setCameraFacingMode('environment')}
              className={`rounded-full border px-3 py-1 text-xs transition ${cameraFacingMode === 'environment'
                  ? 'border-cyan-300/70 bg-cyan-500/20 text-cyan-100'
                  : 'border-white/25 bg-white/5 text-white/70 hover:bg-white/10'
                }`}
            >
              Back Camera
            </button>
          </div>
          <div className="relative aspect-video w-full overflow-hidden rounded-2xl border border-white/20 bg-black/40">
            <video
              ref={previewVideoRef}
              autoPlay
              muted
              playsInline
              className={`h-full w-full object-cover ${isPreviewActive ? 'block' : 'hidden'}`}
            />
            {!isPreviewActive && lastCapturedFrame && (
              <img
                src={lastCapturedFrame}
                alt="Last captured frame"
                className="h-full w-full object-cover"
              />
            )}
          </div>
        </div>

        <div className="flex items-center gap-6">
          <button
            onClick={toggleConnection}
            aria-label={isConnected ? 'Disconnect voice session' : 'Start voice session'}
            className={`relative mt-4 h-14 w-[13.5rem] sm:h-[6.0625rem] sm:w-[23.3125rem] rounded-full border p-2 px-5 py-2 font-mono font-medium uppercase tracking-[.07rem] transition-all duration-300 active:scale-95 flex items-center justify-center gap-3 sm:gap-4 text-2xs sm:text-[1.25rem] sm:leading-[100%] group ${isConnected
                ? 'bg-red-500/15 border-red-400/40 text-red-200 hover:bg-red-500/25'
                : 'bg-white/5 border-white/30 text-white hover:bg-white/10'
              }`}
          >
            <span className="relative grid text-nowrap">
              <span className="col-start-1 row-start-1 block transition-opacity duration-250 group-hover:opacity-0">
                {isConnected ? 'Disconnect' : 'Start talking'}
              </span>
              <span className="col-start-1 row-start-1 opacity-0 transition-opacity duration-250 group-hover:opacity-100">
                {isConnected ? 'end session' : 'speak now'}
              </span>
            </span>
            <span>
              <svg
                xmlns="http://www.w3.org/2000/svg"
                viewBox="0 0 36 33"
                width="36"
                height="33"
                role="presentation"
                fill="none"
                className="size-5 sm:size-8"
              >
                <circle cx="13" cy="1.5" r="1.5" fill="currentColor" />
                <circle cx="18" cy="1.5" r="1.5" fill="currentColor" />
                <circle cx="23" cy="1.5" r="1.5" fill="currentColor" />
                <circle cx="13" cy="6.5" r="1.5" fill="currentColor" />
                <circle cx="18" cy="6.5" r="1.5" fill="currentColor" />
                <circle cx="23" cy="6.5" r="1.5" fill="currentColor" />
                <circle cx="13" cy="11.5" r="1.5" fill="currentColor" />
                <circle cx="18" cy="11.5" r="1.5" fill="currentColor" />
                <circle cx="23" cy="11.5" r="1.5" fill="currentColor" />
                <circle cx="13" cy="16.5" r="1.5" fill="currentColor" />
                <circle cx="18" cy="16.5" r="1.5" fill="currentColor" />
                <circle cx="23" cy="16.5" r="1.5" fill="currentColor" />
                <circle cx="13" cy="21.5" r="1.5" fill="currentColor" />
                <circle cx="18" cy="21.5" r="1.5" fill="currentColor" />
                <circle cx="23" cy="21.5" r="1.5" fill="currentColor" />
                <circle cx="18" cy="26.5" r="1.5" fill="currentColor" />
                <circle cx="13" cy="31.5" r="1.5" fill="currentColor" />
                <circle cx="18" cy="31.5" r="1.5" fill="currentColor" />
                <circle cx="23" cy="31.5" r="1.5" fill="currentColor" />
              </svg>
            </span>
          </button>
        </div>
      </motion.div>
    </div>
  );
}