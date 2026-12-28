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
  ignored_silence?: boolean;
  user_name?: string;
  usage?: { turn?: { total_tokens?: number }; session_tokens?: number; total_user_tokens?: number };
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
  readonly liveInterimTranscript = signal('');
  readonly lastReply = signal('');
  readonly errorMessage = signal('');
  readonly voiceOptions = signal<VoiceOption[]>(DEFAULT_VOICES);
  readonly selectedVoiceId = signal<string>(this.loadSavedVoice());
  readonly transcriptHistory = signal<Array<{ role: 'user' | 'assistant'; text: string; time: string }>>([]);
  readonly totalTokensUsed = signal<number>(0);

  private stream?: MediaStream;
  private audioCtx?: AudioContext;
  private analyser?: AnalyserNode;
  private processor?: ScriptProcessorNode;
  private pcmChunks: Float32Array[] = [];
  private liveSpeechRec?: any;
  private wakeWordRec?: any;
  private wakeWordGeneration = 0;
  private wakeWordRestartTimer?: ReturnType<typeof setTimeout>;
  readonly wakeWordActive = signal(false);
  private activeAudio?: HTMLAudioElement;
  private speakRequestId = 0;
  private sessionGeneration = 0;
  private rafId?: number;
  private silenceTimer?: ReturnType<typeof setTimeout>;
  private hasSpoken = false;
  private noiseFloor = 0.005;
  private turnController?: AbortController;
  private playbackTimer?: ReturnType<typeof setTimeout>;
  private speechStartAt = 0;
  private onTranscriptCb?: (text: string) => void;
  private onTurnCompleteCb?: (turn: FamilyVoiceTurnResponse) => void;
  onWakeActivated?: () => void;
  onAutoClosed?: () => void;
  private familySessionId = `fv_${Date.now()}`;

  async start(
    onTranscript: (text: string) => void,
    onTurnComplete?: (turn: FamilyVoiceTurnResponse) => void,
    conversationId?: string,
  ): Promise<void> {
    this.stopWakeWordStandby();
    this.exit();
    const generation = this.sessionGeneration;
    this.onTranscriptCb = onTranscript;
    this.onTurnCompleteCb = onTurnComplete;
    this.familySessionId = conversationId?.trim() || crypto.randomUUID();
    this.errorMessage.set('');
    this.lastTranscript.set('');
    this.lastReply.set('');

    // Unlock HTMLAudioElement during the user tap gesture so async responses always play
    if (!this.activeAudio) {
      this.activeAudio = new Audio();
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      if (generation !== this.sessionGeneration) {
        stream.getTracks().forEach(t => t.stop());
        return;
      }

      this.stream = stream;
      this.audioCtx = new AudioContext();
      if (this.audioCtx.state === 'suspended') {
        await this.audioCtx.resume();
      }
      if (generation !== this.sessionGeneration) return;

      const source = this.audioCtx.createMediaStreamSource(this.stream);
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 512;

      this.processor = this.audioCtx.createScriptProcessor(2048, 1, 1);
      this.processor.onaudioprocess = (e) => {
        if (generation !== this.sessionGeneration ||
            !this.active()) return;

        if (this.state() === 'listening') {
          this.pcmChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
          if (!this.hasSpoken) {
            const keep = Math.ceil(
              e.inputBuffer.sampleRate * 0.6 / e.inputBuffer.length
            );
            while (this.pcmChunks.length > keep) {
              this.pcmChunks.shift();
            }
          }
        }
      };

      source.connect(this.analyser);
      this.analyser.connect(this.processor);
      this.processor.connect(this.audioCtx.destination);

      this.active.set(true);
      this.startListening();
    } catch {
      if (generation !== this.sessionGeneration) return;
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
    this.pcmChunks = [];
    this.liveInterimTranscript.set('');
    this.state.set('listening');
    this.noiseFloor = 0.005;
    this.stream.getAudioTracks().forEach(t => t.enabled = true);
    this.stopLiveCaptions();
    this.monitorVolume();
  }

  private startLiveCaptions(): void {
    this.stopLiveCaptions();
    if (typeof window === 'undefined') return;
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SR) return;
    try {
      const rec = new SR();
      rec.lang = 'en-IN';
      rec.continuous = true;
      rec.interimResults = true;
      const generation = this.sessionGeneration;

      rec.onresult = (event: any) => {
        if (generation !== this.sessionGeneration ||
            this.liveSpeechRec !== rec ||
            !this.active() ||
            this.state() !== 'listening') return;

        let combined = '';
        for (let i = 0; i < event.results.length; i++) {
          combined += event.results[i][0]?.transcript || '';
        }
        const clean = combined.trim();
        if (clean) {
          this.liveInterimTranscript.set(clean);
          this.lastTranscript.set(clean);
        }
      };
      rec.onerror = () => {};
      rec.start();
      this.liveSpeechRec = rec;
    } catch {}
  }

  private stopLiveCaptions(): void {
    try {
      this.liveSpeechRec?.stop();
    } catch {}
    this.liveSpeechRec = undefined;
  }

  private monitorBargeIn(): void {
    if (!this.analyser || this.state() !== 'speaking') return;
    const data = new Uint8Array(this.analyser.frequencyBinCount);
    let speechFrames = 0;
    const tick = () => {
      if (!this.analyser || this.state() !== 'speaking') return;
      this.analyser.getByteTimeDomainData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) {
        const v = (data[i] - 128) / 128;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / data.length);
      if (rms > 0.08) {
        speechFrames += 1;
        if (speechFrames >= 8) {
          this.interrupt();
          return;
        }
      } else {
        speechFrames = 0;
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private monitorVolume(): void {
    if (!this.analyser || this.state() !== 'listening') return;

    const generation = this.sessionGeneration;
    const analyser = this.analyser;
    const data = new Uint8Array(analyser.frequencyBinCount);

    const tick = () => {
      if (generation !== this.sessionGeneration ||
          this.analyser !== analyser ||
          !this.active() ||
          this.state() !== 'listening') return;
      this.analyser.getByteTimeDomainData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) {
        const v = (data[i] - 128) / 128;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / data.length);
      this.audioLevel.set(Math.min(100, Math.round(rms * 400)));

      const threshold = Math.max(
        0.009, Math.min(0.035, this.noiseFloor * 2.5)
      );
      if (!this.hasSpoken && rms < threshold) {
        this.noiseFloor = this.noiseFloor * 0.97 + rms * 0.03;
      }

      if (rms > threshold) {
        if (!this.hasSpoken) {
          this.hasSpoken = true;
          this.speechStartAt = Date.now();
        }
        if (this.silenceTimer) {
          clearTimeout(this.silenceTimer);
          this.silenceTimer = undefined;
        }
      } else if (this.hasSpoken && !this.silenceTimer) {
        const elapsed = Date.now() - this.speechStartAt; if (elapsed >= 10000 && !this.silenceTimer) { const wavBlob = this.encodeWav16k(this.pcmChunks, this.audioCtx?.sampleRate || 48000); this.pcmChunks = []; if (wavBlob.size >= 3200) { void this.transcribeAndSend(wavBlob); } return; }
        if (elapsed >= 450) {
          this.silenceTimer = setTimeout(() => {
            if (generation !== this.sessionGeneration ||
                this.analyser !== analyser ||
                !this.active()) return;

            if (this.state() === 'listening') {
              const wavBlob = this.encodeWav16k(this.pcmChunks, this.audioCtx?.sampleRate || 48000);
              this.pcmChunks = [];
              if (wavBlob.size < 3200) {
                this.startListening();
                return;
              }
              void this.transcribeAndSend(wavBlob);
            }
          }, 550);
        }
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private encodeWav16k(chunks: Float32Array[], inputSampleRate: number): Blob {
    let totalLength = 0;
    for (const c of chunks) totalLength += c.length;
    const merged = new Float32Array(totalLength);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }

    const targetRate = 16000;
    const ratio = inputSampleRate / targetRate;
    const outLength = Math.max(1, Math.floor(merged.length / ratio));
    const samples = new Int16Array(outLength);
    for (let i = 0; i < outLength; i++) {
      const idx = Math.min(merged.length - 1, Math.floor(i * ratio));
      const s = Math.max(-1, Math.min(1, merged[idx]));
      samples[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }

    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeStr = (pos: number, str: string) => {
      for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i));
    };
    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, targetRate, true);
    view.setUint32(28, targetRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      view.setInt16(44 + i * 2, samples[i], true);
    }
    return new Blob([buffer], { type: 'audio/wav' });
  }

  private getUserContext(): { userId: string; userName: string } {
    try {
      let profileName = '';
      try {
        const profRaw = localStorage.getItem('ai_health_profile_v1');
        if (profRaw) {
          const prof = JSON.parse(profRaw);
          profileName = String(prof?.name || prof?.fullName || prof?.username || '').trim();
        }
      } catch {}
      const raw =
        localStorage.getItem('carepulse_auth_username') ||
        localStorage.getItem('carepulse_auth_user') ||
        '';
      const clean = raw.trim();
      if (!clean) {
        return { userId: profileName || 'web_guest', userName: profileName };
      }
      if (clean.startsWith('{')) {
        const obj = JSON.parse(clean);
        const name = String(obj.username || obj.name || obj.email || '').split('@')[0].trim();
        const id = String(obj.id || obj.user_id || name || 'web_guest');
        return { userId: id, userName: name || profileName };
      }
      const first = clean.split('@')[0].replace(/[._]+/g, ' ').trim();
      return { userId: clean, userName: first };
    } catch {
      return { userId: 'web_guest', userName: '' };
    }
  }

  private async playBase64Audio(base64: string, mime: string, fallbackText: string, urgent = false): Promise<void> {
    this.stopPlaybackOnly();
    const reqId = this.speakRequestId;
    this.state.set('speaking');
    this.lastReply.set(fallbackText);
    const hasTelugu = /[\u0C00-\u0C7F]/.test(fallbackText);

    if (!base64) {
      this.speakWithBrowserFallback(fallbackText, hasTelugu, urgent);
      return;
    }

    try {
      const audio = this.activeAudio ?? new Audio();
      this.activeAudio = audio;
      this.stream?.getAudioTracks().forEach(t => t.enabled = false);
      audio.src = `data:${mime || 'audio/mpeg'};base64,${base64}`;

      if (!urgent) this.playbackTimer = setTimeout(() => {
        if (this.active() && reqId === this.speakRequestId &&
            this.state() === 'speaking') {
          audio.pause();
          this.startListening();
        }
      }, Math.max(20000, fallbackText.length * 120));
      audio.onended = () => {
        if (reqId !== this.speakRequestId || !this.active()) return;
        this.stopPlaybackOnly();
        if (this.state() === 'speaking') {
          this.startListening();
        }
      };
      audio.onerror = () => {
        if (reqId !== this.speakRequestId || !this.active()) return;
        this.speakWithBrowserFallback(fallbackText, hasTelugu, urgent);
      };
      await audio.play();
    } catch {
      if (reqId === this.speakRequestId && this.active()) {
        this.speakWithBrowserFallback(fallbackText, hasTelugu, urgent);
      }
    }
  }

  private async transcribeAndSend(blob: Blob): Promise<void> {
    if (!this.active() ||
        this.state() !== 'listening') return;

    const generation = this.sessionGeneration;
    const requestedSessionId = this.familySessionId;

    const browserHint = (this.liveInterimTranscript() || '').trim();
    this.stopLiveCaptions();
    this.state.set('processing');
    this.audioLevel.set(0);
    try {
      const { userId, userName } = this.getUserContext();
      const form = new FormData();
      form.append('audio', blob, 'voice.wav');
      form.append('user_id', userId);
      form.append('session_id', requestedSessionId);
      if (userName) form.append('user_name', userName);
      if (browserHint) form.append('transcript_hint', browserHint);
      form.append('language', 'simple English');

      const token = this.getAuthToken();
      const controller = new AbortController();
      this.turnController = controller;
      const startedAt = performance.now();
      const timeout = setTimeout(() => controller.abort(), 45000);

      const res = await fetch(`${API_BASE}/api/family-voice/voice-turn`, {
        signal: controller.signal,
        method: 'POST',
        headers: token ? { Authorization: `Bearer ${token}` } : undefined,
        body: form,
      }).finally(() => clearTimeout(timeout));
      if (!res.ok) {
        const errBody = await res.text().catch(() => '');
        throw new Error(`HTTP ${res.status}: ${errBody.slice(0, 120)}`);
      }
      const turn = (await res.json()) as FamilyVoiceTurnResponse;
      if (!this.active() || controller.signal.aborted ||
          generation !== this.sessionGeneration ||
          requestedSessionId !== this.familySessionId ||
          this.turnController !== controller ||
          this.state() !== 'processing') return;

      console.info('[CarePulse Voice] API response ms:',
        Math.round(performance.now() - startedAt));

      const text = (turn.transcript || '').trim();
      const meaningful = text.replace(/[.,!??\-_'"\s]/g, '');
      if (turn.ignored_silence || meaningful.length < 2 || !turn.reply_text?.trim()) {
        this.startListening();
        return;
      }

      this.errorMessage.set('');
      if (turn.session_id !== requestedSessionId) {
        throw new Error('Voice conversation ID mismatch');
      }
      if (typeof turn.usage?.total_user_tokens === 'number') {
        this.totalTokensUsed.set(turn.usage.total_user_tokens);
      } else if (typeof turn.usage?.turn?.total_tokens === 'number') {
        this.totalTokensUsed.update((n) => n + (turn.usage?.turn?.total_tokens || 0));
      }
      this.lastTranscript.set(text);
      const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      this.transcriptHistory.update((h) => [
        ...h,
        { role: 'user', text, time },
        { role: 'assistant', text: turn.reply_text, time },
      ]);
      this.onTranscriptCb?.(text);
      this.onTurnCompleteCb?.(turn);
      // Do not close on a timer after a farewell: the response may contain
      // unresolved safety guidance and playback may still be running.
      await this.playBase64Audio(turn.audio_base64, turn.audio_mime, turn.reply_text, turn.is_emergency || turn.next_action === 'emergency');
    } catch (err) {
      if (!this.active() ||
          generation !== this.sessionGeneration ||
          requestedSessionId !== this.familySessionId ||
          this.state() !== 'processing') return;
      const msg = err instanceof Error ? err.message : 'Voice request failed';
      this.errorMessage.set(`Voice error (${msg}). Retrying...`);
      setTimeout(() => {
        if (this.active() &&
            generation === this.sessionGeneration &&
            requestedSessionId === this.familySessionId &&
            this.state() === 'processing') {
          this.startListening();
        }
      }, 1000);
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
      const url = URL.createObjectURL(blob);
      const audio = this.activeAudio ?? new Audio();
      this.activeAudio = audio;
      audio.src = url;
      audio.onended = () => {
        URL.revokeObjectURL(url);
        if (reqId !== this.speakRequestId || !this.active()) return;
        this.stopPlaybackOnly();
        if (this.state() === 'speaking') {
          this.startListening();
        }
      };
      audio.onerror = () => {
        URL.revokeObjectURL(url);
        if (reqId !== this.speakRequestId || !this.active()) return;
        this.speakWithBrowserFallback(clean, hasTelugu);
      };
      await audio.play();
    } catch {
      if (reqId === this.speakRequestId && this.active()) {
        this.speakWithBrowserFallback(clean, hasTelugu);
      }
    }
  }

  private speakWithBrowserFallback(text: string, hasTelugu: boolean, urgent = false): void {
    if (!this.active()) return;

    this.stopPlaybackOnly();
    const reqId = this.speakRequestId;

    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
      if (this.active()) this.startListening();
      return;
    }
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = hasTelugu ? 'te-IN' : 'en-US';
    const maxWait = Math.min(18000, Math.max(4500, text.length * 85));
    const resume = () => {
      if (reqId !== this.speakRequestId || !this.active()) return;
      this.stopPlaybackOnly();
      if (this.state() === 'speaking') {
        this.startListening();
      }
    };

    if (!urgent) this.playbackTimer = setTimeout(resume, maxWait);
    utter.onend = resume;
    utter.onerror = resume;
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
    voiceId = 'sol';
    this.selectedVoiceId.set(voiceId);
    try {
      localStorage.setItem('carepulse_voice_id', voiceId);
    } catch {}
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
        this.selectedVoiceId.set('sol');
        try {
          localStorage.setItem('carepulse_voice_id', 'sol');
        } catch {}
      }
    } catch {}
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
    if (this.active()) return;

    this.stopPlaybackOnly();
    const reqId = this.speakRequestId;
    voiceId = 'sol';
    const sample = "Hello! I'm CarePulse AI. I'm here to listen and help you with your health concerns.";
    try {
      const res = await fetch(`${API_BASE}/api/voice/speak`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: sample,
          language: 'english',
          voice_id: voiceId,
          tone: 'friendly',
        }),
      });
      if (!res.ok) return;
      const blob = await res.blob();

      if (reqId !== this.speakRequestId || this.active()) return;

      const url = URL.createObjectURL(blob);
      const audio = this.activeAudio ?? new Audio();
      this.activeAudio = audio;
      audio.src = url;
      audio.onended = () => URL.revokeObjectURL(url);
      await audio.play();
    } catch {}
  }

  private loadSavedVoice(): string {
    try {
      return 'sol';
    } catch {
      return 'sol';
    }
  }

  private inferTone(text: string): string {
    const low = text.toLowerCase();
    if (/\b(112|108|emergency|nearest hospital|right away|immediately)\b/.test(low)) return 'serious';
    if (/\b(pain|fever|hurt|uncomfortable|rest|hydrate)\b/.test(low)) return 'empathetic';
    return 'calm';
  }

  startWakeWordStandby(
    onTranscript: (text: string) => void,
    onTurnComplete?: (turn: FamilyVoiceTurnResponse) => void,
  ): void {
    if (this.active() || typeof window === 'undefined') return;
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SR) return;
    this.stopWakeWordStandby();
    const generation = this.wakeWordGeneration;

    try {
      const rec = new SR();
      rec.lang = 'en-IN';
      rec.continuous = true;
      rec.interimResults = true;
      const wakeRegex = /\b(?:(?:hey|hi|hello|ok|okay|yo|dear)\s+)?(?:asha|aasha|ashaa|usher|asia|ash|aash|asha\s*ji)\b/i;
      rec.onresult = (event: any) => {
        if (generation !== this.wakeWordGeneration ||
            this.wakeWordRec !== rec ||
            !this.wakeWordActive() ||
            this.active()) return;

        for (let i = event.resultIndex; i < event.results.length; i++) {
          const heard = String(event.results[i][0]?.transcript || '').toLowerCase().trim();
          if (wakeRegex.test(heard)) {
            this.stopWakeWordStandby();
            void this.activateByWakeWord(onTranscript, onTurnComplete);
            return;
          }
        }
      };
      const restartStandby = () => {
        if (generation !== this.wakeWordGeneration ||
            this.wakeWordRec !== rec) return;

        if (this.wakeWordActive() && !this.active()) {
          if (this.wakeWordRestartTimer !== undefined) {
            clearTimeout(this.wakeWordRestartTimer);
          }

          this.wakeWordRestartTimer = setTimeout(() => {
            this.wakeWordRestartTimer = undefined;

            if (generation !== this.wakeWordGeneration ||
                this.wakeWordRec !== rec ||
                !this.wakeWordActive() ||
                this.active()) return;
            try {
              rec.start();
            } catch {
              this.startWakeWordStandby(onTranscript, onTurnComplete);
            }
          }, 250);
        }
      };
      rec.onend = restartStandby;
      rec.onerror = (ev: any) => {
        if (generation !== this.wakeWordGeneration ||
            this.wakeWordRec !== rec) return;

        if (ev?.error === 'not-allowed' || ev?.error === 'service-not-allowed') {
          this.wakeWordActive.set(false);
          return;
        }
        restartStandby();
      };
      rec.start();
      this.wakeWordRec = rec;
      this.wakeWordActive.set(true);
    } catch {
      this.wakeWordActive.set(false);
    }
  }

  stopWakeWordStandby(): void {
    this.wakeWordGeneration++;
    this.wakeWordActive.set(false);

    if (this.wakeWordRestartTimer !== undefined) {
      clearTimeout(this.wakeWordRestartTimer);
      this.wakeWordRestartTimer = undefined;
    }

    const rec = this.wakeWordRec;
    this.wakeWordRec = undefined;

    if (rec) {
      rec.onresult = null;
      rec.onend = null;
      rec.onerror = null;

      try {
        rec.abort();
      } catch {
        try {
          rec.stop();
        } catch {}
      }
    }
  }

  private lastWakeActivateAt = 0;
  private conversationIdProvider?: () => string;

  setConversationIdProvider(provider: () => string): void {
    this.conversationIdProvider = provider;
  }

  async activateByWakeWord(
    onTranscript: (text: string) => void,
    onTurnComplete?: (turn: FamilyVoiceTurnResponse) => void,
  ): Promise<void> {
    const now = Date.now();
    if (this.active() || now - this.lastWakeActivateAt < 4000) return;
    this.lastWakeActivateAt = now;
    this.onWakeActivated?.();
    const starting = this.start(
      onTranscript,
      onTurnComplete,
      this.conversationIdProvider?.()
    );

    const generation = this.sessionGeneration;
    await starting;

    if (generation === this.sessionGeneration &&
        this.active() &&
        this.state() === 'listening') {
      const greet = "Hi! I'm here for you. How can I help?";
      await this.speak(greet);
    }
  }

  checkAutoStartFromUrl(
    onTranscript: (text: string) => void,
    onTurnComplete?: (turn: FamilyVoiceTurnResponse) => void,
  ): boolean {
    if (typeof window === 'undefined') return false;
    const params = new URLSearchParams(window.location.search);
    if (params.get('autostart') !== 'asha') return false;
    params.delete('autostart');
    const cleanUrl = `${window.location.pathname}${params.toString() ? '?' + params.toString() : ''}${window.location.hash}`;
    window.history.replaceState({}, '', cleanUrl);
    void this.activateByWakeWord(onTranscript, onTurnComplete);
    return true;
  }

  exit(): void {
    this.sessionGeneration++;
    this.active.set(false);
    this.state.set('idle');
    this.audioLevel.set(0);
    this.errorMessage.set('');
    this.stopRecordingOnly();
    this.stopPlaybackOnly();
    this.processor?.disconnect();
    this.processor = undefined;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = undefined;
    void this.audioCtx?.close();
    this.audioCtx = undefined;
    this.analyser = undefined;
  }

  private stopRecordingOnly(): void {
    this.turnController?.abort();
    this.turnController = undefined;
    this.stream?.getAudioTracks().forEach(t => t.enabled = false);
    this.stopLiveCaptions();
    this.clearTimers();
    this.pcmChunks = [];
  }

  private stopPlaybackOnly(): void {
    this.speakRequestId++;
    if (this.playbackTimer) {
      clearTimeout(this.playbackTimer);
      this.playbackTimer = undefined;
    }
    if (this.activeAudio) {
      this.activeAudio.onended = null;
      this.activeAudio.onerror = null;
      this.activeAudio.pause();
      this.activeAudio.removeAttribute('src');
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
