import { Injectable } from '@angular/core';
import { Subject } from 'rxjs';

export interface VoiceEvent {
  type: 'user_text' | 'ai_text' | 'turn_complete' | 'interrupted' | 'safety' | 'fallback';
  text?: string;
  level?: string;
}

@Injectable({ providedIn: 'root' })
export class VoiceLiveService {
  events$ = new Subject<VoiceEvent>();

  private ws?: WebSocket;
  private micCtx?: AudioContext;
  private playCtx?: AudioContext;
  private stream?: MediaStream;
  private node?: AudioWorkletNode;
  private nextTime = 0;
  private playing = new Set<AudioBufferSourceNode>();
  private ignoreAudioUntil = 0;
  private stopping = false;

  async start(wsBase: string, token: string) {
    this.stopping = false;
    this.ignoreAudioUntil = 0;

    this.playCtx = new AudioContext({ sampleRate: 24000 });
    if (this.playCtx.state === 'suspended') {
      await this.playCtx.resume();
    }
    this.nextTime = 0;

    this.ws = new WebSocket(`${wsBase}/ws/voice-live?token=${encodeURIComponent(token)}`);
    this.ws.binaryType = 'arraybuffer';
    this.ws.onmessage = (e) => this.onMessage(e);
    this.ws.onclose = () => {
      if (!this.stopping) this.stop();
    };
    await new Promise<void>((res, rej) => {
      this.ws!.onopen = () => res();
      this.ws!.onerror = () => rej(new Error('voice socket failed'));
    });

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    this.micCtx = new AudioContext({ sampleRate: 16000 });
    await this.micCtx.audioWorklet.addModule('assets/pcm-capture.worklet.js');
    const src = this.micCtx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.micCtx, 'pcm-capture');
    this.node.port.onmessage = (e) => {
      if (this.ws?.readyState === WebSocket.OPEN) {
        this.ws.send(e.data as ArrayBuffer);
      }
    };
    src.connect(this.node);
  }

  private onMessage(e: MessageEvent) {
    if (typeof e.data === 'string') {
      const ev = JSON.parse(e.data) as VoiceEvent;
      if (ev.type === 'interrupted') {
        this.ignoreAudioUntil = performance.now() + 180;
        this.stopPlayback();
      }
      this.events$.next(ev);
    } else if (performance.now() >= this.ignoreAudioUntil) {
      this.enqueue(e.data as ArrayBuffer);
    }
  }

  private enqueue(buf: ArrayBuffer) {
    if (!this.playCtx) return;
    const ctx = this.playCtx;
    const pcm = new Int16Array(buf);
    const f32 = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) f32[i] = pcm[i] / 32768;

    const ab = ctx.createBuffer(1, f32.length, 24000);
    ab.copyToChannel(f32, 0);
    const s = ctx.createBufferSource();
    s.buffer = ab;
    s.connect(ctx.destination);

    const startAt = Math.max(ctx.currentTime + 0.02, this.nextTime);
    s.start(startAt);
    this.nextTime = startAt + ab.duration;
    this.playing.add(s);
    s.onended = () => this.playing.delete(s);
  }

  private stopPlayback() {
    this.playing.forEach((s) => {
      try {
        s.stop();
      } catch {}
    });
    this.playing.clear();
    this.nextTime = 0;
  }

  mute(on: boolean) {
    this.stream?.getAudioTracks().forEach((t) => (t.enabled = !on));
    if (on && this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'mic_off' }));
    }
  }

  stop() {
    if (this.stopping) return;
    this.stopping = true;
    this.stopPlayback();
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.micCtx?.close();
    this.playCtx?.close();
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.close();
    }
    this.ws = undefined;
  }
}
