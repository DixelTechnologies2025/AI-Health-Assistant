import { Injectable, signal } from '@angular/core';

export type VoiceState = 'idle' | 'listening' | 'processing' | 'speaking' | 'muted' | 'paused' | 'error';

export interface VoiceOption {
  id: string;
  label: string;
  language: string;
  description: string;
}

export interface FamilyVoiceTurnResponse {
  session_id: string;
  transcript: string;
  reply_text: string;
  spoken_text: string;
  next_action: string;
  topic: string;
  is_emergency: boolean;
  audio_base64: string;
  audio_mime: string;
}

const DEFAULT_VOICES: VoiceOption[] = [
  { id: 'sol', label: 'Sol (American Female)', language: 'en-US', description: 'Warm, natural American female voice' },
];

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
  readonly voiceOptions = signal<VoiceOption[]>(DEFAULT_VOICES);
  readonly selectedVoiceId = signal<string>(this.loadSavedVoice());
  readonly transcriptHistory = signal<Array<{ role: 'user' | 'assistant'; text: string; time: string }>>([]);

  private stream?: MediaStream;
  private audioCtx?: AudioContext;
  private analyser?: AnalyserNode;
  private mediaRecorder?: MediaRecorder;
  private chunks: Blob[] = [];
  private activeAudio?: HTMLAudioElement;
  private speakRequestId = 0;
  private rafId?: number;
  private silenceTimer?: ReturnType<typeof setTimeout>;
  private hasSpoken = false;
  private speechStartAt = 0;
  private onTranscriptCb?: (text: string) => void;
  private onTurnCompleteCb?: (turn: FamilyVoiceTurnResponse) => void;
  private familySessionId = `fv_${Date.now()}`;

  async start(
    onTranscript: (text: string) => void,
    onTurnComplete?: (turn: FamilyVoiceTurnResponse) => void,
  ): Promise<void> {
    this.onTranscriptCb = onTranscript;
    this.onTurnCompleteCb = onTurnComplete;
    this.familySessionId = `fv_${Date.now()}`;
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
      const mime = recorder.mimeType || 'audio/webm';
      const blob = new Blob(this.chunks, { type: mime });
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

  private getUserContext(): { userId: string; userName: string } {
    try {
      const raw =
        localStorage.getItem('carepulse_auth_user') ||
        sessionStorage.getItem('carepulse_auth_user') ||
        '';
      const clean = raw.trim();
      return { userId: clean || 'web_guest', userName: clean };
    } catch {
      return { userId: 'web_guest', userName: '' };
    }
  }

  private async playBase64Audio(base64: string, mime: string, fallbackText: string): Promise<void> {
    const reqId = this.speakRequestId;
    this.state.set('speaking');
    this.lastReply.set(fallbackText);
    const hasTelugu = /[\u0C00-\u0C7F]/.test(fallbackText);

    if (!base64) {
      this.speakWithBrowserFallback(fallbackText, hasTelugu);
      return;
    }

    try {
      const audio = new Audio(`data:${mime || 'audio/mpeg'};base64,${base64}`);
      this.activeAudio = audio;
      audio.onended = () => {
        this.activeAudio = undefined;
        if (this.active() && this.state() === 'speaking') {
          this.startListening();
        }
      };
      audio.onerror = () => {
        this.activeAudio = undefined;
        this.speakWithBrowserFallback(fallbackText, hasTelugu);
      };
      await audio.play();
      void this.startBargeInMonitor(reqId);
    } catch {
      if (reqId === this.speakRequestId && this.active()) {
        this.speakWithBrowserFallback(fallbackText, hasTelugu);
      }
    }
  }

  private async transcribeAndSend(blob: Blob): Promise<void> {
    this.state.set('processing');
    this.audioLevel.set(0);
    try {
      const { userId, userName } = this.getUserContext();
      const form = new FormData();
      form.append('audio', blob, 'voice.webm');
      form.append('user_id', userId);
      form.append('session_id', this.familySessionId);
      if (userName) form.append('user_name', userName);
      form.append('language', this.selectedVoiceId().startsWith('te_') ? 'Telugu' : 'simple English');

      const res = await fetch(`${API_BASE}/api/family-voice/voice-turn`, {
        method: 'POST',
        body: form,
      });
      if (!res.ok) {
        const errBody = await res.text().catch(() => '');
        throw new Error(`HTTP ${res.status}: ${errBody.slice(0, 120)}`);
      }
      const turn = (await res.json()) as FamilyVoiceTurnResponse;
      if (!this.active()) return;

      const text = (turn.transcript || '').trim();
      const meaningful = text.replace(/[.,!??\-_'"\s]/g, '');
      if (meaningful.length < 2) {
        this.startListening();
        return;
      }

      this.familySessionId = turn.session_id || this.familySessionId;
      this.lastTranscript.set(text);
      const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      this.transcriptHistory.update((h) => [
        ...h,
        { role: 'user', text, time },
        { role: 'assistant', text: turn.reply_text, time },
      ]);
      this.onTurnCompleteCb?.(turn);
      await this.playBase64Audio(turn.audio_base64, turn.audio_mime, turn.spoken_text || turn.reply_text);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Voice request failed';
      this.errorMessage.set(`Voice error (${msg}). Retrying...`);
      setTimeout(() => {
        if (this.active()) {
          this.startListening();
        }
      }, 2000);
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
    const reqId = this.speakRequestId;
    this.state.set('speaking');
    this.lastReply.set(clean);

    const hasTelugu = /[\u0C00-\u0C7F]/.test(clean);
    try {
      const res = await fetch(`${API_BASE}/api/voice/speak`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: clean,
          language: hasTelugu ? 'telugu' : 'english',
          voice_id: hasTelugu ? 'te_female' : 'sol',
          tone: this.inferTone(clean),
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      if (reqId !== this.speakRequestId || !this.active()) return;
      this.stopPlaybackOnly();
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
      void this.startBargeInMonitor(reqId);
    } catch {
      if (reqId === this.speakRequestId && this.active()) {
        this.speakWithBrowserFallback(clean, hasTelugu);
      }
    }
  }

  private speakWithBrowserFallback(text: string, hasTelugu: boolean): void {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
      if (this.active()) this.startListening();
      return;
    }
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = hasTelugu ? 'te-IN' : 'en-US';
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

  togglePause(): void {
    if (!this.active()) return;
    if (this.state() === 'paused') {
      this.startListening();
    } else {
      this.stopRecordingOnly();
      this.stopPlaybackOnly();
      this.state.set('paused');
      this.audioLevel.set(0);
    }
  }

  selectVoice(voiceId: string): void {
    this.selectedVoiceId.set(voiceId);
    try {
      localStorage.setItem('carepulse_voice_id', voiceId);
    } catch {
      // ignore storage errors
    }
    const token = this.getAuthToken();
    if (token) {
      void fetch(`${API_BASE}/api/account/voice-preference`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ voice_id: voiceId }),
      }).catch(() => {});
    }
  }

  async syncFromAccount(authToken?: string | null): Promise<void> {
    const token = authToken ?? this.getAuthToken();
    if (!token) return;
    try {
      const res = await fetch(`${API_BASE}/api/account/voice-preference`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (!res.ok) return;
      const data = (await res.json()) as { voice_id?: string };
      if (data.voice_id) {
        this.selectedVoiceId.set(data.voice_id);
        try {
          localStorage.setItem('carepulse_voice_id', data.voice_id);
        } catch {
          // ignore
        }
      }
    } catch {
      // ignore network errors
    }
  }

  private getAuthToken(): string | null {
    try {
      return (
        localStorage.getItem('carepulse_auth_token') ||
        sessionStorage.getItem('carepulse_auth_token') ||
        null
      );
    } catch {
      return null;
    }
  }

  async previewVoice(voiceId: string): Promise<void> {
    this.stopPlaybackOnly();
    const isTelugu = voiceId.startsWith('te_');
    const sample = isTelugu
      ? 'నమస్కారం, నేను కేర్ పల్స్ AI. మీ ఆరోగ్య సందేహాలకు సహాయం చేయడానికి సిద్ధంగా ఉన్నాను.'
      : 'Hello, I am CarePulse AI. How can I help you feel better today?';
    try {
      const res = await fetch(`${API_BASE}/api/voice/speak`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: sample,
          language: isTelugu ? 'telugu' : 'english',
          voice_id: voiceId,
          tone: 'friendly',
        }),
      });
      if (!res.ok) return;
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      this.activeAudio = audio;
      audio.onended = () => {
        URL.revokeObjectURL(url);
        this.activeAudio = undefined;
      };
      await audio.play();
    } catch {
      // ignore preview errors
    }
  }

  private loadSavedVoice(): string {
    try {
      return localStorage.getItem('carepulse_voice_id') || 'in_en_female';
    } catch {
      return 'in_en_female';
    }
  }

  private inferTone(text: string): string {
    const low = text.toLowerCase();
    if (/\b(112|108|emergency|nearest hospital|right away|immediately)\b/.test(low)) return 'serious';
    if (/\b(pain|fever|hurt|uncomfortable|rest|hydrate)\b/.test(low)) return 'empathetic';
    return 'calm';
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


  private bargeInStream?: MediaStream;
  private bargeInCtx?: AudioContext;
  private bargeInRaf?: number;

  private async startBargeInMonitor(reqId: number): Promise<void> {
    this.stopBargeInMonitor();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      if (reqId !== this.speakRequestId || this.state() !== 'speaking') {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      this.bargeInStream = stream;
      const ctx = new AudioContext();
      this.bargeInCtx = ctx;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      src.connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);
      let loudFrames = 0;

      const check = () => {
        if (reqId !== this.speakRequestId || this.state() !== 'speaking') {
          this.stopBargeInMonitor();
          return;
        }
        analyser.getByteTimeDomainData(data);
        let sum = 0;
        for (let i = 0; i < data.length; i++) {
          const v = (data[i] - 128) / 128;
          sum += v * v;
        }
        const rms = Math.sqrt(sum / data.length);
        // Sustained user speech above echo-cancelled noise floor interrupts bot immediately
        if (rms > 0.065) {
          loudFrames++;
          if (loudFrames >= 4) {
            this.stopBargeInMonitor();
            this.stopPlaybackOnly();
            this.startListening();
            return;
          }
        } else {
          loudFrames = Math.max(0, loudFrames - 1);
        }
        this.bargeInRaf = requestAnimationFrame(check);
      };
      this.bargeInRaf = requestAnimationFrame(check);
    } catch {
      // Mic permission or hardware unavailable for parallel monitor; orb tap barge-in still works
    }
  }

  private stopBargeInMonitor(): void {
    if (this.bargeInRaf) {
      cancelAnimationFrame(this.bargeInRaf);
      this.bargeInRaf = undefined;
    }
    if (this.bargeInStream) {
      this.bargeInStream.getTracks().forEach((t) => t.stop());
      this.bargeInStream = undefined;
    }
    if (this.bargeInCtx) {
      void this.bargeInCtx.close().catch(() => {});
      this.bargeInCtx = undefined;
    }
  }

  private stopPlaybackOnly(): void {
    this.stopBargeInMonitor();
    this.speakRequestId++;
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
