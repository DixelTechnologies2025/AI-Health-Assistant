export type ChatMode = 'pipeline' | 'agent';

export interface Source {
  number: number;
  fileName: string;
  page: number;
  score?: number | null;
}

export interface StepEvent {
  type: 'step';
  name: string;
  status: 'running' | 'done';
  detail: string;
}

export interface SourcesEvent {
  type: 'sources';
  sources: Source[];
}

export interface TokenEvent {
  type: 'token';
  text: string;
}

export interface BlockedEvent {
  type: 'blocked';
  category?: string;
  message: string;
}

export interface SuggestionsEvent {
  type: 'suggestions';
  suggestions: string[];
}

export interface ErrorEvent {
  type: 'error';
  message: string;
}

export interface DoneEvent {
  type: 'done';
}

export interface ResetDoneEvent {
  type: 'reset_done';
}

export type ServerEvent =
  | StepEvent
  | SourcesEvent
  | TokenEvent
  | BlockedEvent
  | SuggestionsEvent
  | ErrorEvent
  | DoneEvent
  | ResetDoneEvent;

export type ClientMessage =
  | {
      type: 'ask';
      question: string;
      mode: ChatMode;
      conversationId: string;
      authToken?: string;
      profile?: Record<string, unknown>;
    }
  | {
      type: 'reset';
      conversationId: string;
      authToken?: string;
      newConversationId: string;
    }
  | {
      type: 'photo_context';
      conversationId: string;
      authToken?: string;
      summary: string;
      reply: string;
    };

export type ClientEvent = ClientMessage;

export interface ChatMessage {
  role: 'user' | 'assistant';
  text: string;
  imageUrl?: string;
  sources: Source[];
  steps: StepEvent[];
  blocked: boolean;
  suggestions: string[];
}
