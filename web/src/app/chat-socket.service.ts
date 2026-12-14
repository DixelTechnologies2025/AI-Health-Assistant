// chat-socket.service.ts - owns the ONE WebSocket connection to the Python backend (backend/main.py).
// Uses RxJS webSocket(): it opens the socket on first subscribe, parses JSON for us, and queues messages until connected.
import { Injectable, signal } from '@angular/core'; // Injectable = can be injected; signal = reactive value.
import { Observable, map, retry } from 'rxjs'; // RxJS operators.
import { webSocket, WebSocketSubject } from 'rxjs/webSocket'; // RxJS's WebSocket wrapper.
import { ClientMessage, ServerEvent } from './chat.models'; // Message types.

const IS_LOCAL_HOST =
  typeof window !== 'undefined' &&
  (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1');

const WS_URL =
  IS_LOCAL_HOST && window.location.port !== '4200'
    ? `${window.location.protocol === 'https:' ? 'wss:' : 'ws:'}//${window.location.host}/ws/chat`
    : IS_LOCAL_HOST
      ? 'ws://localhost:8000/ws/chat'
      : 'wss://ai-health-assistant-elyr.onrender.com/ws/chat';

@Injectable({ providedIn: 'root' }) // One shared instance = one shared connection for the whole app.
export class ChatSocketService {
  readonly connected = signal(false); // true while the socket is open - the UI shows a green/red dot.

  private readonly socket: WebSocketSubject<ServerEvent | ClientMessage> = webSocket({ // A Subject: we can both send (next) and receive (subscribe).
    url: WS_URL, // Where to connect.
    openObserver: { next: () => this.connected.set(true) }, // Called when the connection opens.
    closeObserver: { next: () => this.connected.set(false) }, // Called when it closes (server down, network lost...).
  });

  readonly events$: Observable<ServerEvent> = this.socket.pipe( // The stream of server events for components to subscribe to.
    map((event) => event as ServerEvent), // Everything we RECEIVE is a ServerEvent.
    retry({ delay: 3000 }), // Connection dropped? Reconnect after 3 s (the server starts a fresh, empty history).
  );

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

  send(message: ClientMessage): void { // Send one message to the server.
    if (['ask', 'reset', 'photo_context'].includes(message.type)) {
      const authToken = (message as { authToken?: string }).authToken || this.getAuthToken();
      if (authToken) {
        this.socket.next({ ...message, authToken } as ClientMessage);
        return;
      }
    }
    this.socket.next(message); // Serialised to JSON automatically. Queued if the socket is still connecting.
  }
}
