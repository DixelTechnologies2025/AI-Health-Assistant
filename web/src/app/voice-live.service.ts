import { Injectable, signal } from '@angular/core';
import { VoiceState } from './voice-mode.service';

const IS_LOCAL_HOST =
  typeof window !== 'undefined' &&
  (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1');

const VOICE_LIVE_WS_URL =
  IS_LOCAL_HOST && window.location.port !== '4200'
    ? `${window.location.protocol === 'https:' ? 'wss:' : 'ws:'}//${window.location.host}/ws/voice-live`
    : IS_LOCAL_HOST
      ? 'ws://localhost:8000/ws/voice-live'
      : 'wss://ai-health-assistant-elyr.onrender.com/ws/voice-live';

@Injectable({ providedIn: 'root' })
export class VoiceLiveService {
  readonly active = signal(false);
  readonly state = signal<VoiceState>('idle');
  readonly audioLevel = signal(0);
  readonly lastReply = signal('');
  readonly errorMessage = signal('');

  private ws?: WebSocket;
  private stream?: MediaStream;
  private audioCtx?: AudioContext;
  private processor?: ScriptProcessorNode;
  private playCtx?: AudioContext;
  private nextPlayTime = 0;

  async start(
    conversationId: string,
    authToken: string | null,
    onFallback: () => void,
  ): Promise<void> {
    this.errorMessage.set('');
    this.lastReply.set('');
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch {
      this.errorMessage.set('Microphone permission is required for voice mode.');
      this.state.set('error');
      this.active.set(true);
      return;
    }

    const ws = new WebSocket(VOICE_LIVE_WS_URL);
    this.ws = ws;

    ws.onopen = () => {
      ws.send(JSON.stringify({ type: 'init', conversationId, authToken }));
    };

    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data as string) as { type: string; data?: string; text?: string };
      if (msg.type === 'fallback') {
        this.exit();
        onFallback();
        return;
      }
      if (msg.type === 'ready') {
        this.active.set(true);
        this.state.set('listening');
        this.startMicStreaming();
        return;
      }
      if (msg.type === 'audio' && msg.data) {
        this.state.set('speaking');
        this.playPcmChunk(msg.data);
      } else if (msg.type === 'transcript' && msg.text) {
        this.lastReply.update((prev) => (prev ? `${prev} ${msg.text}` : msg.text!));
      } else if (msg.type === 'interrupted') {
        this.stopPlayback();
        this.state.set('listening');
      } else if (msg.type === 'turn_complete') {
        if (this.active() && this.state() !== 'muted') {
          this.state.set('listening');
        }
      }
    };

    ws.onerror = () => {
      if (!this.active()) {
        this.exit();
        onFallback();
      }
    };
  }

  private startMicStreaming(): void {
    if (!this.stream || !this.ws) return;
    this.audioCtx = new AudioContext({ sampleRate: 16000 });
    const source = this.audioCtx.createMediaStreamSource(this.stream);
    const processor = this.audioCtx.createScriptProcessor(4096, 1, 1);
    this.processor = processor;
    processor.onaudioprocess = (e) => {
      if (!this.active() || this.state() === 'muted' || this.ws?.readyState !== WebSocket.OPEN) return;
      const input = e.inputBuffer.getChannelData(0);
      let sum = 0;
      const pcm = new Int16Array(input.length);
      for (let i = 0; i < input.length; i++) {
        const s = Math.max(-1, Math.min(1, input[i]));
        sum += s * s;
        pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      this.audioLevel.set(Math.min(100, Math.round(Math.sqrt(sum / input.length) * 400)));
      const bytes = new Uint8Array(pcm.buffer);
      let bin = '';
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      this.ws.send(JSON.stringify({ type: 'audio', data: btoa(bin) }));
    };
    source.connect(processor);
    processor.connect(this.audioCtx.destination);
  }

  private playPcmChunk(b64: string): void {
    if (!this.playCtx) {
      this.playCtx = new AudioContext({ sampleRate: 24000 });
      this.nextPlayTime = this.playCtx.currentTime;
    }
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const pcm = new Int16Array(bytes.buffer);
    const float32 = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) float32[i] = pcm[i] / 0x8000;
    const buf = this.playCtx.createBuffer(1, float32.length, 24000);
    buf.getChannelData(0).set(float32);
    const src = this.playCtx.createBufferSource();
    src.buffer = buf;
    src.connect(this.playCtx.destination);
    const startAt = Math.max(this.playCtx.currentTime, this.nextPlayTime);
    src.start(startAt);
    this.nextPlayTime = startAt + buf.duration;
  }

  private stopPlayback(): void {
    void this.playCtx?.close();
    this.playCtx = undefined;
    this.nextPlayTime = 0;
  }

  toggleMute(): void {
    if (!this.active()) return;
    this.state.set(this.state() === 'muted' ? 'listening' : 'muted');
  }

  exit(): void {
    this.active.set(false);
    this.state.set('idle');
    this.audioLevel.set(0);
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'stop' }));
      this.ws.close();
    }
    this.ws = undefined;
    this.processor?.disconnect();
    this.processor = undefined;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = undefined;
    void this.audioCtx?.close();
    this.audioCtx = undefined;
    this.stopPlayback();
  }
}
