import { Injectable, signal } from '@angular/core';

export type VoiceState = 'idle' | 'listening' | 'processing' | 'speaking' | 'muted' | 'error';

const IS_LOCAL_HOST =
  typeof window !== 'undefined' &&
  (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1');

const API_BASE =
  IS_LOCAL_HOST && window.location.port !== '4200'
    ? ''
    : IS_LOCAL_HOST
      ? 'http://localhost:8000'
      : 'https://ai-health-assistant-elyr.onrender.com';

@Injectable({ providedIn: 'root' })
export class VoiceModeService {
  readonly active = signal(false);
  readonly state = signal<VoiceState>('idle');
  readonly audioLevel = signal(0);
  readonly lastTranscript = signal('');
  readonly lastReply = signal('');
  readonly errorMessage = signal('');

  private stream?: MediaStream;
  private audioCtx?: AudioContext;
  private analyser?: AnalyserNode;
  private mediaRecorder?: MediaRecorder;
  private chunks: Blob[] = [];
  private activeAudio?: HTMLAudioElement;
  private rafId?: number;
  private silenceTimer?: ReturnType<typeof setTimeout>;
  private hasSpoken = false;
  private speechStartAt = 0;
  private onTranscriptCb?: (text: string) => void;

  async start(onTranscript: (text: string) => void): Promise<void> {
    this.onTranscriptCb = onTranscript;
    this.errorMessage.set('');
    this.lastTranscript.set('');
    this.lastReply.set('');
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      this.audioCtx = new AudioContext();
      const source = this.audioCtx.createMediaStreamSource(this.stream);
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 512;
      source.connect(this.analyser);

      this.active.set(true);
      this.startListening();
    } catch {
      this.errorMessage.set('Microphone permission is required for voice mode.');
      this.state.set('error');
      this.active.set(true);
    }
  }

  startListening(): void {
    if (!this.active() || !this.stream) return;
    this.stopPlaybackOnly();
    this.clearTimers();
    this.hasSpoken = false;
    this.chunks = [];
    this.state.set('listening');

    const recorder = new MediaRecorder(this.stream);
    this.mediaRecorder = recorder;
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) this.chunks.push(e.data);
    };
    recorder.onstop = () => {
      if (!this.active() || this.state() === 'muted') return;
      const blob = new Blob(this.chunks, { type: 'audio/webm' });
      if (!this.hasSpoken || blob.size < 1000) {
        this.startListening();
        return;
      }
      void this.transcribeAndSend(blob);
    };
    recorder.start();
    this.monitorVolume();
  }

  private monitorVolume(): void {
    if (!this.analyser || this.state() !== 'listening') return;
    const data = new Uint8Array(this.analyser.frequencyBinCount);
    const tick = () => {
      if (!this.analyser || this.state() !== 'listening') return;
      this.analyser.getByteTimeDomainData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) {
        const v = (data[i] - 128) / 128;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / data.length);
      this.audioLevel.set(Math.min(100, Math.round(rms * 400)));

      if (rms > 0.035) {
        if (!this.hasSpoken) {
          this.hasSpoken = true;
          this.speechStartAt = Date.now();
        }
        if (this.silenceTimer) {
          clearTimeout(this.silenceTimer);
          this.silenceTimer = undefined;
        }
      } else if (this.hasSpoken && !this.silenceTimer) {
        const elapsed = Date.now() - this.speechStartAt;
        if (elapsed >= 350) {
          this.silenceTimer = setTimeout(() => {
            if (this.mediaRecorder && this.mediaRecorder.state === 'recording') {
              this.state.set('processing');
              this.mediaRecorder.stop();
            }
          }, 1200);
        }
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private async transcribeAndSend(blob: Blob): Promise<void> {
    this.state.set('processing');
    this.audioLevel.set(0);
    try {
      const form = new FormData();
      form.append('file', blob, 'voice.webm');
      const res = await fetch(`${API_BASE}/api/voice/transcribe`, {
        method: 'POST',
        body: form,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as { text?: string };
      const text = (data.text || '').trim();
      if (!text) {
        this.startListening();
        return;
      }
      this.lastTranscript.set(text);
      this.onTranscriptCb?.(text);
    } catch {
      this.errorMessage.set('Could not transcribe audio. Listening again...');
      setTimeout(() => {
        if (this.active()) {
          this.errorMessage.set('');
          this.startListening();
        }
      }, 1500);
    }
  }

  async speak(text: string): Promise<void> {
    const clean = text.trim();
    if (!this.active() || !clean) {
      if (this.active() && this.state() !== 'muted') this.startListening();
      return;
    }
    this.stopRecordingOnly();
    this.stopPlaybackOnly();
    this.state.set('speaking');
    this.lastReply.set(clean);

    const hasTelugu = /[\u0C00-\u0C7F]/.test(clean);
    try {
      const res = await fetch(`${API_BASE}/api/voice/speak`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: clean, language: hasTelugu ? 'telugu' : 'english' }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      this.activeAudio = audio;
      audio.onended = () => {
        URL.revokeObjectURL(url);
        this.activeAudio = undefined;
        if (this.active() && this.state() === 'speaking') {
          this.startListening();
        }
      };
      audio.onerror = () => {
        URL.revokeObjectURL(url);
        this.activeAudio = undefined;
        this.speakWithBrowserFallback(clean, hasTelugu);
      };
      await audio.play();
    } catch {
      this.speakWithBrowserFallback(clean, hasTelugu);
    }
  }

  private speakWithBrowserFallback(text: string, hasTelugu: boolean): void {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
      if (this.active()) this.startListening();
      return;
    }
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = hasTelugu ? 'te-IN' : 'en-IN';
    utter.onend = () => {
      if (this.active() && this.state() === 'speaking') {
        this.startListening();
      }
    };
    window.speechSynthesis.speak(utter);
  }

  interrupt(): void {
    if (!this.active()) return;
    this.stopPlaybackOnly();
    this.startListening();
  }

  toggleMute(): void {
    if (!this.active()) return;
    if (this.state() === 'muted') {
      this.startListening();
    } else {
      this.stopRecordingOnly();
      this.stopPlaybackOnly();
      this.state.set('muted');
      this.audioLevel.set(0);
    }
  }

  exit(): void {
    this.active.set(false);
    this.state.set('idle');
    this.audioLevel.set(0);
    this.errorMessage.set('');
    this.stopRecordingOnly();
    this.stopPlaybackOnly();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = undefined;
    void this.audioCtx?.close();
    this.audioCtx = undefined;
    this.analyser = undefined;
  }

  private stopRecordingOnly(): void {
    this.clearTimers();
    if (this.mediaRecorder && this.mediaRecorder.state === 'recording') {
      this.mediaRecorder.stop();
    }
    this.mediaRecorder = undefined;
  }

  private stopPlaybackOnly(): void {
    if (this.activeAudio) {
      this.activeAudio.pause();
      this.activeAudio.src = '';
      this.activeAudio = undefined;
    }
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  }

  private clearTimers(): void {
    if (this.rafId !== undefined) {
      cancelAnimationFrame(this.rafId);
      this.rafId = undefined;
    }
    if (this.silenceTimer) {
      clearTimeout(this.silenceTimer);
      this.silenceTimer = undefined;
    }
  }
}
