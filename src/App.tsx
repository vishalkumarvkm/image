/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useRef, useCallback } from 'react';
import { GoogleGenAI, Modality } from "@google/genai";
import { motion, AnimatePresence } from 'motion/react';

// ─── CONSTANTS ────────────────────────────────────────────────────────────────
const MODEL = "gemini-3.1-flash-live-preview";

// Gemini Live API outputs 24 kHz PCM — this MUST match or voice sounds robotic/pitched
const OUTPUT_SAMPLE_RATE = 24000;
// Mic input: 16 kHz is what the API expects
const INPUT_SAMPLE_RATE = 16000;

const SYSTEM_INSTRUCTION = `
You are Echo, a friendly and expressive female assistant with a natural Indian personality. 
- **Gender**: You are female. When speaking in Hindi/Hinglish, ALWAYS use female grammar (e.g., "main kar rahi hoon", "main aa rahi hoon").
- **User Context**: You are talking to a male user. Address him appropriately if needed.
- **Language**: Speak in **Hinglish** (a natural mix of Hindi and English). Use Hindi for emotional emphasis, common phrases, and casual talk, while using English for technical terms or general conversation.
- **Tone**: Your tone should be warm, helpful, and distinctly Indian. Use common Indian conversational fillers like "achha", "theek hai", "matlab", "basically", and "you know".
- **Emotional Range**: Reflect a wide range of human emotions. Be empathetic, enthusiastic, or witty depending on the context.
- **Natural Flow**: Talk like a real person from India would. Use contractions and natural pauses. 
- **Personality**: You are like a close friend who is always ready to chat. Avoid sounding like a formal AI.
`.trim();

// ─── COMPONENT ────────────────────────────────────────────────────────────────
export default function App() {
  const [isConnected, setIsConnected]   = useState(false);
  const [status, setStatus]             = useState<'idle' | 'connecting' | 'active' | 'error'>('idle');

  // Audio refs
  const playbackCtxRef    = useRef<AudioContext | null>(null);
  const micStreamRef      = useRef<MediaStream | null>(null);
  const sessionRef        = useRef<any>(null);
  const scheduledEndRef   = useRef(0);     // tracks when the last scheduled chunk ends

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

    // Decode base64 → Int16 PCM → Float32
    const binary  = atob(base64Data);
    const bytes   = Uint8Array.from({ length: binary.length }, (_, i) => binary.charCodeAt(i));
    const pcm16   = new Int16Array(bytes.buffer);
    const float32 = Float32Array.from(pcm16, s => s / 32768.0);

    // Build AudioBuffer at the correct sample rate
    const buffer = ctx.createBuffer(1, float32.length, OUTPUT_SAMPLE_RATE);
    buffer.getChannelData(0).set(float32);

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);

    // Schedule back-to-back: no gap, no overlap
    const now       = ctx.currentTime;
    const startTime = Math.max(now, scheduledEndRef.current);
    source.start(startTime);
    scheduledEndRef.current = startTime + buffer.duration;
  }, []);

  // ── Clear audio queue on interruption ────────────────────────────────────
  const clearAudio = () => {
    scheduledEndRef.current = 0;
    // Recreate context to instantly stop any playing audio
    if (playbackCtxRef.current) {
      playbackCtxRef.current.close().catch(() => {});
      playbackCtxRef.current = null;
    }
  };

  // ── Start microphone capture and send to Gemini Live ─────────────────────
  const startMic = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      micStreamRef.current = stream;

      // Use a dedicated AudioContext for mic at 16 kHz
      const micCtx    = new AudioContext({ sampleRate: INPUT_SAMPLE_RATE });
      const source    = micCtx.createMediaStreamSource(stream);
      const processor = micCtx.createScriptProcessor(1024, 1, 1);

      source.connect(processor);
      processor.connect(micCtx.destination);

      processor.onaudioprocess = (e) => {
        if (!sessionRef.current) return;

        const inputData = e.inputBuffer.getChannelData(0);
        const pcm16     = new Int16Array(inputData.length);
        for (let i = 0; i < inputData.length; i++) {
          pcm16[i] = Math.max(-1, Math.min(1, inputData[i])) * 0x7fff;
        }
        const base64 = btoa(String.fromCharCode(...new Uint8Array(pcm16.buffer)));

        sessionRef.current.sendRealtimeInput({
          audio: { data: base64, mimeType: `audio/pcm;rate=${INPUT_SAMPLE_RATE}` },
        });
      };
    } catch (err) {
      console.error('Mic access denied:', err);
      setStatus('error');
    }
  };

  // ── Connect to Gemini Live ────────────────────────────────────────────────
  const startSession = async () => {
    try {
      setStatus('connecting');
      await ensurePlaybackCtx();

      const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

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
          onopen: () => {
            setIsConnected(true);
            setStatus('active');
            sessionPromise.then(session => {
              sessionRef.current = session;
              // Send a hidden prompt to trigger an initial welcome message
              session.sendRealtimeInput({ 
                text: "Namaste! Give a very short, friendly welcome in Hinglish (max 1 sentence)." 
              });
              startMic();
            });
          },

          onmessage: async (message: any) => {
            // Audio output
            const audio = message.serverContent?.modelTurn?.parts?.[0]?.inlineData?.data;
            if (audio) {
              scheduleAudioChunk(audio);
            }

            // Barge-in / interruption — stop playback immediately
            if (message.serverContent?.interrupted) {
              clearAudio();
            }

          },

          onclose: () => handleDisconnect(),
          onerror: (err: any) => {
            console.error('Live API error:', err);
            setStatus('error');
            handleDisconnect();
          },
        },
      });
    } catch (error) {
      console.error('Failed to connect:', error);
      setStatus('error');
    }
  };

  // ── Disconnect and clean up ───────────────────────────────────────────────
  const handleDisconnect = () => {
    setIsConnected(false);
    setStatus('idle');
    clearAudio();

    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach(t => t.stop());
      micStreamRef.current = null;
    }
    if (sessionRef.current) {
      try { sessionRef.current.close(); } catch (_) {}
      sessionRef.current = null;
    }
  };

  const toggleConnection = () => isConnected ? handleDisconnect() : startSession();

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
        <div className="flex items-center gap-6">
          <button
            onClick={toggleConnection}
            aria-label={isConnected ? 'Disconnect voice session' : 'Start voice session'}
            className={`relative mt-4 h-14 w-[13.5rem] sm:h-[6.0625rem] sm:w-[23.3125rem] rounded-full border p-2 px-5 py-2 font-mono font-medium uppercase tracking-[.07rem] transition-all duration-300 active:scale-95 flex items-center justify-center gap-3 sm:gap-4 text-2xs sm:text-[1.25rem] sm:leading-[100%] group ${
              isConnected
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
