import {
  Component,
  ElementRef,
  inject,
  signal,
  ViewChild,
} from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';

import { ChatSocketService } from './chat-socket.service';
import { VoiceModeService } from './voice-mode.service';
import { VoiceLiveService } from './voice-live.service';
import {
  ChatMessage,
  ChatMode,
  ServerEvent,
  StepEvent,
} from './chat.models';
import { formatMarkdown } from './markdown';
import {
  MEAL_SLOTS,
  MEAL_PLANS,
  FEVER_MEAL_PLANS,
  MEAL_PLAN_NOTES,
} from './meal-plan.data';


export type ComfortLanguage =
  | 'Simple English'
  | 'English + Telugu'
  | 'English + Hindi';

interface ChatHistoryItem {
  id: number;
  title: string;
  savedAt: string;
  messages: ChatMessage[];
}

interface CategoryChip {
  key: string;
  label: string;
  samplePrompt: string;
}

interface UploadedReportItem {
  name: string;
  detail: string;
  status: string;
}

interface UploadedReport {
  id: string;
  name: string;
  sizeLabel: string;
  uploadedAt: string;
  status: string;
  recordType?: 'health_report' | 'prescription' | 'medicine';
  summary?: string;
  items?: UploadedReportItem[];
}

const STORAGE_KEYS = {
  profile: 'ai_health_profile_v1',
  history: 'ai_health_history_v1',
  legacyHistory: 'ai_health_chat_sessions_v1',
  reports: 'ai_health_reports_v1',
  authToken: 'carepulse_auth_token',
  authUsername: 'carepulse_auth_username',
};

const IS_LOCAL_HOST =
  typeof window !== 'undefined' &&
  (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1');

const API_BASE =
  IS_LOCAL_HOST && window.location.port !== '4200'
    ? ''
    : IS_LOCAL_HOST
      ? 'http://localhost:8000'
      : 'https://ai-health-assistant-elyr.onrender.com';
const MAX_SKIN_IMAGE_BYTES = 5 * 1024 * 1024;
const ALLOWED_IMAGE_MIME_TYPES = new Set([
  'image/jpeg',
  'image/jpg',
  'image/png',
  'image/webp',
]);

@Component({
  selector: 'app-root',
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  @ViewChild('messagesContainer')
  private messagesContainer?: ElementRef<HTMLElement>;

  private readonly socket = inject(ChatSocketService);
  protected readonly voiceMode = inject(VoiceModeService);
  protected readonly voiceLive = inject(VoiceLiveService);
  private liveActive = false;
  private liveUserDraft = '';
  private liveAiDraft = '';
  protected readonly voicePageOpen = signal(false);

  // Account authentication (persisted in localStorage)
  protected readonly authUsername = signal('');
  protected readonly authPassword = signal('');
  protected readonly authLoggedInUser = signal<string | null>(null);
  protected readonly authError = signal('');
  protected readonly authSuccess = signal('');
  protected readonly authLoading = signal(false);
  protected readonly authMode = signal<'login' | 'register'>('login');
  protected readonly showPassword = signal(false);

  // User registration & profile
  protected readonly started = signal(false);
  protected readonly userName = signal('');
  protected readonly age = signal('');
  protected readonly gender = signal('');
  protected readonly language = signal<ComfortLanguage>('Simple English');
  protected readonly settingsSaved = signal(false);

  // Sidebar navigation
  protected readonly activeSection = signal('Chat');

  protected selectSection(section: string): void {
    this.mealPickerOpen.set(false);
    this.activeSection.set(section);
  }

  // WebSocket connection
  protected readonly connected = this.socket.connected;

  // Chat state
  protected readonly activeChatId = signal<number>(Date.now());
  protected readonly messages = signal<ChatMessage[]>([]);
  protected readonly question = signal('');
  protected readonly mode = signal<ChatMode>('pipeline');
  protected readonly busy = signal(false);
  protected readonly mealPickerOpen = signal(false);
  protected readonly selectedMealCondition = signal('');
  protected readonly selectedMealCategory = signal('All meals');
  protected readonly selectedFeverRange = signal('unknown');
  protected readonly mealDietaryRisk = signal('unknown');
  protected readonly mealEmergencyRisk = signal('unknown');

  protected mealDietarySafetyMessage(): string {
    if (this.mealEmergencyRisk() === 'yes') {
      return 'Seek emergency medical help now. Call 112 or 108 in India.';
    }

    if (this.mealEmergencyRisk() !== 'no') {
      return 'Confirm whether emergency symptoms are present before viewing meals.';
    }

    if (this.mealDietaryRisk() === 'yes') {
      return 'A general meal plan may not suit your dietary needs. Follow your clinician or dietitian guidance.';
    }

    if (this.mealDietaryRisk() !== 'none') {
      return 'Please confirm dietary restrictions before viewing meal suggestions.';
    }

    return '';
  }


  protected readonly mealCategories = [
    'All meals', 'Breakfast', 'Lunch', 'Snacks', 'Dinner'
  ];

  protected readonly feverRanges = [
    { key: 'unknown', label: 'Temperature unknown' },
    { key: '99-100.3', label: '99-100.3 F' },
    { key: '100.4-101.9', label: '100.4-101.9 F' },
    { key: '102-102.9', label: '102-102.9 F' },
    { key: '103-103.9', label: '103-103.9 F' },
    { key: '104+', label: '104 F or above' },
  ];


  protected openMobileMealPlan(): void {
    this.selectSection('Chat');
    this.selectMealCondition('');
    this.mealPickerOpen.set(true);

    requestAnimationFrame(() => {
      this.messagesContainer?.nativeElement.scrollTo({
        top: 0,
        behavior: 'auto',
      });
    });
  }

  protected selectMealCondition(key: string): void {
    this.selectedMealCondition.set(key);
    this.selectedMealCategory.set('All meals');
    this.selectedFeverRange.set('unknown');
    this.mealDietaryRisk.set('unknown');
    this.mealEmergencyRisk.set('unknown');

  }

  protected mealSafetyMessage(): string {
    if (this.selectedMealCondition() !== 'fever') return '';

    const range = this.selectedFeverRange();

    if (range === '104+') {
      return 'Seek urgent medical assessment. If breathing difficulty, confusion or seizures occur, call emergency services.';
    }

    if (range === '103-103.9') {
      return 'Contact a doctor promptly today. Do not delay medical assessment for a meal plan.';
    }

    return '';
  }

  protected mealPlanNote(): string {
    const key = this.selectedMealCondition() as keyof typeof MEAL_PLAN_NOTES;
    return MEAL_PLAN_NOTES[key] || '';
  }


  protected currentMealSlot(): string {
    const parts = new Intl.DateTimeFormat('en-GB', {
      timeZone: 'Asia/Kolkata',
      hour: '2-digit',
      minute: '2-digit',
      hourCycle: 'h23',
    }).formatToParts(new Date());

    const hour = Number(parts.find(p => p.type === 'hour')?.value);
    const minute = Number(parts.find(p => p.type === 'minute')?.value);
    const now = hour * 60 + minute;

    if (now >= 300 && now < 480) return 'early_morning';
    if (now >= 480 && now < 600) return 'breakfast';
    if (now >= 600 && now < 720) return 'mid_morning';
    if (now >= 720 && now < 900) return 'lunch';
    if (now >= 900 && now < 1110) return 'snack';
    if (now >= 1110 && now < 1260) return 'dinner';
    if (now >= 1260 && now < 1380) return 'bedtime';

    return '';
  }

  protected visibleMealPlan() {
    const condition = this.selectedMealCondition() as keyof typeof MEAL_PLANS;
    const category = this.selectedMealCategory();

    if (!condition || this.mealSafetyMessage() ||
        this.mealDietarySafetyMessage()) return [];

    let foods = MEAL_PLANS[condition];

    if (condition === 'fever') {
      const range = this.selectedFeverRange() as keyof typeof FEVER_MEAL_PLANS;
      foods = FEVER_MEAL_PLANS[range] || MEAL_PLANS.fever;
    }

    if (!foods) return [];

    return MEAL_SLOTS.map((slot, index) => ({
      key: slot[0],
      time: slot[1],
      title: slot[2],
      category: slot[3],
      food: foods[index],
    })).filter(meal =>
      category === 'All meals' || meal.category === category
    );
  }

  protected readonly symptomPickerOpen = signal(false);
  protected readonly mobileTopicsOpen = signal(false);
  protected readonly mobileGuidanceOpen = signal(false);
  protected readonly recording = signal(false);
  protected readonly speakingIndex = signal<number | null>(null);
  private mediaRecorder?: MediaRecorder;
  private audioChunks: Blob[] = [];
  private activeAudio?: HTMLAudioElement;
  private ttsAbortController?: AbortController;
  private ttsRequestId = 0;
  private lastInputWasVoice = false;
  protected readonly responseTimes = signal<number[]>([]);

  // History & Reports
  protected readonly chatHistory = signal<ChatHistoryItem[]>([]);
  protected readonly historySearch = signal('');
  protected readonly historySummaryTitle = signal('');
  protected readonly historySummaryText = signal('');
  protected readonly historySummaryLoading = signal(false);
  protected readonly totalTokensUsed = signal<number>(0);
  protected readonly reports = signal<UploadedReport[]>([]);
  protected readonly recordFilter = signal<'all' | 'health_report' | 'prescription' | 'medicine'>('all');
  protected readonly recordSearch = signal('');
  protected readonly uploadMessage = signal('');
  protected readonly medicineQuery = signal('');
  protected readonly medicineSearching = signal(false);
  protected readonly medicineResult = signal<any>(null);
  protected readonly medicineError = signal('');
  protected readonly activeCategories = signal<CategoryChip[]>([
    { key: 'fever', label: 'Fever', samplePrompt: 'I have a fever since yesterday' },

    { key: 'gastric', label: 'Gastric Problems', samplePrompt: 'I have gastric problem' },
    { key: 'cough_cold', label: 'Cough & Cold', samplePrompt: 'I have cough and cold' },
    { key: 'headache', label: 'Headache', samplePrompt: 'I have a headache since morning' },
    { key: 'skin', label: 'Skin Allergies', samplePrompt: 'I have skin rashes' },
    { key: 'eye', label: 'Eye Problems', samplePrompt: 'I have eye irritation' },
  ]);

  private responseStartTime = 0;

  private greetingTimer?: ReturnType<typeof setInterval>;
  protected readonly currentHour = signal(new Date().getHours());

  constructor() {

    this.voiceLive.events$.pipe(takeUntilDestroyed()).subscribe((ev) => {
      if (ev.type === 'user_text' && ev.text) {
        this.liveUserDraft += ev.text;
      } else if (ev.type === 'ai_text' && ev.text) {
        if (this.liveUserDraft.trim()) {
          this.messages.update((m) => [
            ...m,
            { role: 'user', text: this.liveUserDraft.trim(), sources: [], steps: [], blocked: false, suggestions: [] },
          ]);
          this.liveUserDraft = '';
        }
        this.liveAiDraft += ev.text;
      } else if (ev.type === 'turn_complete') {
        if (this.liveAiDraft.trim()) {
          const finalAi = this.liveAiDraft.trim();
          this.liveAiDraft = '';
          this.messages.update((m) => [
            ...m,
            { role: 'assistant', text: finalAi, sources: [], steps: [], blocked: false, suggestions: [] },
          ]);
        }
      } else if (ev.type === 'interrupted') {
        this.liveAiDraft = '';
      } else if (ev.type === 'fallback') {
        if (this.liveActive) {
          this.liveActive = false;
          this.voiceLive.stop();
          this.startFallbackVoiceMode();
        }
      }
    });

    this.restoreFromStorage();
    this.restoreAuthSession();
    this.voiceMode.setConversationIdProvider(
      () => String(this.activeChatId())
    );
    if (typeof window !== 'undefined') {
      this.voiceMode.onWakeActivated = () => this.voicePageOpen.set(true);
      this.voiceMode.onAutoClosed = () => {
        this.voicePageOpen.set(false);
        this.voiceMode.startWakeWordStandby(
          () => {},
          (turn) => this.handleWakeWordTurn(turn),
        );
      };
      const autoStarted = this.voiceMode.checkAutoStartFromUrl(
        () => {},
        (turn) => this.handleWakeWordTurn(turn),
      );
      if (autoStarted) {
        this.voicePageOpen.set(true);
      } else {
        this.voiceMode.startWakeWordStandby(
          () => {},
          (turn) => this.handleWakeWordTurn(turn),
        );
      }
    }
    if (typeof window !== 'undefined') {
      this.greetingTimer = setInterval(() => {
        const h = new Date().getHours();
        if (this.currentHour() !== h) {
          this.currentHour.set(h);
        }
      }, 60_000);
    }
    void this.loadActiveCategories();

    this.socket.events$
      .pipe(takeUntilDestroyed())
      .subscribe((event) => this.handleEvent(event));
  }

  private async loadActiveCategories(): Promise<void> {
    try {
      const res = await fetch(`${API_BASE}/api/categories`);
      if (!res.ok) return;
      const data = await res.json();
      if (Array.isArray(data.categories) && data.categories.length > 0) {
        this.activeCategories.set(data.categories);
      }
    } catch {
      // Keep fallback categories if backend is still starting up
    }
  }

  private restoreFromStorage(): void {
    try {
      const rawProfile = localStorage.getItem(STORAGE_KEYS.profile);
      if (rawProfile) {
        const p = JSON.parse(rawProfile);
        if (p.userName) this.userName.set(p.userName);
        if (p.age) this.age.set(String(p.age));
        if (p.gender) this.gender.set(p.gender);
        if (
          p.language === 'Simple English' ||
          p.language === 'English + Telugu' ||
          p.language === 'English + Hindi'
        ) {
          this.language.set(p.language);
        }
        if (p.mode === 'pipeline' || p.mode === 'agent') this.mode.set(p.mode);
        if (p.userName && p.age && p.gender) this.started.set(true);
      }

      const rawHistory =
        localStorage.getItem(STORAGE_KEYS.history) ||
        localStorage.getItem(STORAGE_KEYS.legacyHistory);

      if (rawHistory) {
        const parsed = JSON.parse(rawHistory);
        if (Array.isArray(parsed)) {
          const normalized: ChatHistoryItem[] = parsed.map((item: any) => ({
            id: Number(item.id) || Date.now(),
            title: String(item.title || 'Saved conversation'),
            savedAt: String(
              item.savedAt || item.updatedAt || new Date().toISOString()
            ),
            messages: Array.isArray(item.messages)
              ? item.messages.map((m: any) => ({ ...m, imageUrl: undefined }))
              : [],
          }));
          this.chatHistory.set(normalized);
          this.persistHistory(normalized);
        }
      }

      const rawReports = localStorage.getItem(STORAGE_KEYS.reports);
      if (rawReports) {
        this.reports.set(JSON.parse(rawReports));
      }
    } catch {
      // Ignore corrupted localStorage entries
    }
  }

  private persistProfile(): void {
    try {
      localStorage.setItem(
        STORAGE_KEYS.profile,
        JSON.stringify({
          userName: this.userName().trim(),
          age: this.age(),
          gender: this.gender(),
          language: this.language(),
          mode: this.mode(),
        })
      );
    } catch {
      // Ignore storage quota errors
    }
  }

  private persistHistory(items: ChatHistoryItem[]): void {
    try {
      const serializable = items.map((item) => ({
        ...item,
        messages: item.messages.map(({ imageUrl, ...rest }) => rest),
      }));
      localStorage.setItem(STORAGE_KEYS.history, JSON.stringify(serializable));
    } catch {
      // Ignore storage quota errors
    }
  }

  private persistReports(items: UploadedReport[]): void {
    try {
      localStorage.setItem(STORAGE_KEYS.reports, JSON.stringify(items));
    } catch {
      // Ignore storage quota errors
    }
  }

  private autoSaveCurrentChat(): void {
    const currentMessages = this.messages();
    if (currentMessages.length === 0) {
      return;
    }

    const firstQuestion = currentMessages.find((m) => m.role === 'user');
    const id = this.activeChatId();
    const item: ChatHistoryItem = {
      id,
      title: firstQuestion?.text.slice(0, 60) || 'Health consultation',
      savedAt: new Date().toISOString(),
      messages: [...currentMessages],
    };

    const existing = this.chatHistory().filter((h) => h.id !== id);
    const updated = [item, ...existing];
    this.chatHistory.set(updated);
    this.persistHistory(updated);
  }

  private scrollToBottom(): void {
    requestAnimationFrame(() => {
      const el = this.messagesContainer?.nativeElement;
      if (el) {
        el.scrollTop = el.scrollHeight;
      }
    });
  }

  private restoreAuthSession(): void {
    try {
      const token = localStorage.getItem(STORAGE_KEYS.authToken);
      const user = localStorage.getItem(STORAGE_KEYS.authUsername);
      if (token && user) {
        this.authLoggedInUser.set(user);
        this.started.set(true);
        void this.verifySavedToken(token);
      }
    } catch {
      // Ignore storage errors
    }
  }

  private async verifySavedToken(token: string): Promise<void> {
    try {
      const res = await fetch(`${API_BASE}/api/account/memory`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (
        res.status === 401 &&
        localStorage.getItem(STORAGE_KEYS.authToken) === token
      ) {
        this.logoutAccount();
      }
    } catch {
      // Keep session on transient network errors
    }
  }

  protected async loginAccount(): Promise<void> {
    await this.submitAuth('/api/auth/login');
  }

  protected async registerAccount(): Promise<void> {
    await this.submitAuth('/api/auth/register');
  }

  private async submitAuth(endpoint: '/api/auth/login' | '/api/auth/register'): Promise<void> {
    const username = this.authUsername().trim();
    const password = this.authPassword();
    if (!username || password.length < 6) {
      this.authError.set('Enter a username and password (min 6 characters).');
      return;
    }
    this.authLoading.set(true);
    this.authError.set('');
    try {
      const res = await fetch(`${API_BASE}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password }),
      });
      const data = await res.json();
      if (!res.ok || !data?.auth_token) {
        this.authError.set(data?.detail || 'Authentication failed.');
        return;
      }
      localStorage.setItem(STORAGE_KEYS.authToken, data.auth_token);
      localStorage.setItem(STORAGE_KEYS.authUsername, username);
      this.authLoggedInUser.set(username);
      this.authPassword.set('');
      this.authSuccess.set(endpoint === '/api/auth/register' ? 'Account created and signed in.' : 'Signed in successfully.');
      if (this.userName().trim() && this.age().trim() && this.gender()) {
        this.startChat();
      } else {
        this.started.set(true);
      }
    } catch {
      this.authError.set('Network error. Please try again.');
    } finally {
      this.authLoading.set(false);
    }
  }

  protected logoutAccount(): void {
    const token = localStorage.getItem(STORAGE_KEYS.authToken)
      || sessionStorage.getItem(STORAGE_KEYS.authToken);

    if (token) {
      void fetch(`${API_BASE}/api/auth/logout`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}` },
        keepalive: true,
      }).then(res => {
        if (!res.ok) {
          console.warn('Server logout could not be confirmed.');
        }
      }).catch(() => {
        console.warn('Server logout could not be confirmed.');
      });
    }

    try {
      localStorage.removeItem(STORAGE_KEYS.authToken);
      localStorage.removeItem(STORAGE_KEYS.authUsername);
      sessionStorage.removeItem(STORAGE_KEYS.authToken);
    } catch {
      // Ignore storage errors
    }
    this.authLoggedInUser.set(null);
    this.authPassword.set('');
    this.authError.set('');
    this.authSuccess.set('');
    this.started.set(false);
  }

  protected getTimeGreeting(): string {
    const hour = this.currentHour();
    const label = hour >= 5 && hour < 12
      ? 'Good morning'
      : hour >= 12 && hour < 17
      ? 'Good afternoon'
      : hour >= 17 && hour < 21
      ? 'Good evening'
      : 'Good night';

    const rawName = (this.userName().trim() || this.authLoggedInUser() || '').trim();
    const firstName = rawName.split(/\s+/)[0] || '';
    const name = firstName.charAt(0).toUpperCase() + firstName.slice(1);
    return name ? `${label}, ${name}!` : `${label}!`;
  }

  protected startChat(): void {
    const ageValue = Number(this.age());
    if (
      !this.userName().trim() ||
      !Number.isInteger(ageValue) ||
      ageValue < 1 ||
      ageValue > 120 ||
      !this.gender()
    ) {
      return;
    }

    this.persistProfile();
    this.started.set(true);
  }

  protected saveSettings(): void {
    const ageValue = Number(this.age());
    if (
      !this.userName().trim() ||
      !Number.isInteger(ageValue) ||
      ageValue < 1 ||
      ageValue > 120 ||
      !this.gender()
    ) {
      return;
    }

    this.persistProfile();
    this.settingsSaved.set(true);
    setTimeout(() => this.settingsSaved.set(false), 2500);
  }

  protected resetProfile(): void {
    localStorage.removeItem(STORAGE_KEYS.profile);
    this.started.set(false);
    this.activeSection.set('Chat');
  }

  protected formatMessage(text: string): string {
    return formatMarkdown(text)
      .replace(/<li>\s*(?:<br\s*\/?>)?\s*<\/li>/gi, '')
      .replace(/<ol>\s*<\/ol>/gi, '')
      .replace(/<ul>\s*<\/ul>/gi, '');
  }

  protected getResponseTime(index: number): number | undefined {
    if (index % 2 !== 1) {
      return undefined;
    }
    return this.responseTimes()[(index - 1) / 2];
  }

  // Send question with isolated conversationId
  protected send(): void {
    const question = this.question().trim();

    if (!question || this.busy() || !this.connected()) {
      return;
    }

    const profile = {
      name: this.userName().trim(),
      age: Number(this.age()),
      gender: this.gender(),
      language: this.language(),
    };

    this.messages.update((list) => [
      ...list,
      {
        role: 'user',
        text: question,
        sources: [],
        steps: [],
        blocked: false,
        suggestions: [],
      },
      {
        role: 'assistant',
        text: '',
        sources: [],
        steps: [],
        blocked: false,
        suggestions: [],
      },
    ]);

    this.stopSpeaking();
    this.question.set('');
    this.busy.set(true);
    this.activeSection.set('Chat');
    this.responseStartTime = performance.now();

    this.scrollToBottom();

    this.socket.send({
      type: 'ask',
      question,
      mode: this.mode(),
      conversationId: String(this.activeChatId()),
      profile,
    });
  }

  // Upload skin photo with format/size validation, live preview, and conversationId isolation
  protected async onSkinPhotoSelected(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file || this.busy()) {
      return;
    }

    if (!ALLOWED_IMAGE_MIME_TYPES.has(file.type.toLowerCase())) {
      this.messages.update((list) => [
        ...list,
        {
          role: 'assistant',
          text: 'âš ï¸ Please upload a valid image format (JPG, PNG, or WEBP).',
          sources: [],
          steps: [],
          blocked: false,
          suggestions: [],
        },
      ]);
      input.value = '';
      this.scrollToBottom();
      return;
    }

    if (file.size > MAX_SKIN_IMAGE_BYTES) {
      this.messages.update((list) => [
        ...list,
        {
          role: 'assistant',
          text: 'âš ï¸ Image size exceeds 5 MB. Please choose a smaller photo.',
          sources: [],
          steps: [],
          blocked: false,
          suggestions: [],
        },
      ]);
      input.value = '';
      this.scrollToBottom();
      return;
    }

    const userNote = this.question().trim();
    const imageUrl = URL.createObjectURL(file);
    const userText = userNote || 'Shared a photo of the rash';
    const conversationId = String(this.activeChatId());

    this.messages.update((list) => [
      ...list,
      {
        role: 'user',
        text: userText,
        imageUrl,
        sources: [],
        steps: [],
        blocked: false,
        suggestions: [],
      },
      {
        role: 'assistant',
        text: '',
        sources: [],
        steps: [
          {
            type: 'step',
            name: 'Reviewing skin photo',
            status: 'running',
            detail: 'Looking closely at the affected area...',
          },
        ],
        blocked: false,
        suggestions: [],
      },
    ]);

    this.question.set('');
    this.busy.set(true);
    this.activeSection.set('Chat');
    this.responseStartTime = performance.now();
    this.scrollToBottom();

    const formData = new FormData();
    formData.append('file', file);
    formData.append('note', userNote);
    formData.append('language', this.language());
    formData.append('conversation_id', conversationId);

    try {
      const res = await fetch(`${API_BASE}/api/skin/analyze`, {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `Analysis failed (${res.status})`);
      }

      const elapsed = (performance.now() - this.responseStartTime) / 1000;
      this.responseTimes.update((times) => [
        ...times,
        Number(elapsed.toFixed(2)),
      ]);

      this.updateLast((message) => ({
        ...message,
        text: data.reply,
        steps: [
          {
            type: 'step',
            name: 'Skin photo received',
            status: 'done',
            detail: 'Visual features noted safely',
          },
        ],
      }));

      if (this.connected()) {
        this.socket.send({
          type: 'photo_context',
          conversationId,
          summary: String(data.photoContext || file.name),
          reply: data.reply,
        });
      }
    } catch (err: any) {
      this.updateLast((message) => ({
        ...message,
        text: `âš ï¸ ${err?.message || 'Could not process the skin photo.'}`,
        steps: [],
      }));
    } finally {
      this.busy.set(false);
      this.autoSaveCurrentChat();
      this.scrollToBottom();
      input.value = '';
    }
  }


  private startFallbackVoiceMode(): void {
    void this.voiceMode.start(
      () => {},
      (turn) => {
        const userText = (turn.transcript || '').trim();
        const aiText = (turn.reply_text || '').trim();
        if (!userText && !aiText) return;
        this.started.set(true);
        this.activeSection.set('Chat');
        this.messages.update((list) => [
          ...list,
          ...(userText
            ? [{ role: 'user' as const, text: userText, sources: [], steps: [], blocked: false, suggestions: [] }]
            : []),
          ...(aiText
            ? [{ role: 'assistant' as const, text: aiText, sources: [], steps: [], blocked: turn.is_emergency, suggestions: [] }]
            : []),
        ]);
        this.autoSaveCurrentChat();
        this.scrollToBottom();

      },
      String(this.activeChatId())
    );
  }

  protected startVoiceConversation(): void {
    this.stopSpeaking();
    this.voicePageOpen.set(true);
    this.liveUserDraft = '';
    this.liveAiDraft = '';

    const token =
      localStorage.getItem(STORAGE_KEYS.authToken) ||
      sessionStorage.getItem(STORAGE_KEYS.authToken) ||
      '';
    const isLocalHost =
      location.hostname === 'localhost' ||
      location.hostname === '127.0.0.1' ||
      location.hostname === '[::1]';
    const wsBase = isLocalHost
      ? 'ws://localhost:8000'
      : 'wss://ai-health-assistant-elyr.onrender.com';

    this.liveActive = false;
    this.voiceLive.stop();
    this.startFallbackVoiceMode();
  }

  private handleWakeWordTurn(turn: any): void {
    const userText = (turn?.transcript || '').trim();
    const aiText = (turn?.reply_text || '').trim();
    if (!userText && !aiText) return;
    const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    this.started.set(true);
    this.activeSection.set('Chat');
    this.messages.update((list) => [
      ...list,
      ...(userText ? [{ role: 'user' as const, text: userText, time: now, sources: [], steps: [], blocked: false, suggestions: [] }] : []),
      ...(aiText ? [{ role: 'assistant' as const, text: aiText, time: now, sources: [], steps: [], blocked: false, suggestions: [] }] : []),
    ]);
  }

  protected exitVoiceSection(): void {
    this.liveActive = false;
    this.voiceLive.stop();
    this.voiceMode.exit();
    this.voicePageOpen.set(false);
    this.voiceMode.startWakeWordStandby(
      () => {},
      (turn) => this.handleWakeWordTurn(turn),
    );
    if (this.messages().length > 0) {
      this.started.set(true);
      this.activeSection.set('Chat');
      this.autoSaveCurrentChat();
      this.scrollToBottom();
    }
  }

  protected async toggleVoiceRecording(): Promise<void> {
    if (this.busy()) return;

    if (this.recording()) {
      this.mediaRecorder?.stop();
      this.recording.set(false);
      return;
    }

    try {
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
            sampleRate: 16000,
          },
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      }
      this.audioChunks = [];
      const preferredMime = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus']
        .find((m) => typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(m)) || '';
      const recorder = preferredMime
        ? new MediaRecorder(stream, { mimeType: preferredMime, audioBitsPerSecond: 32000 })
        : new MediaRecorder(stream);
      this.mediaRecorder = recorder;

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) this.audioChunks.push(e.data);
      };

      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const recMime = recorder.mimeType || preferredMime || 'audio/webm';
        const blob = new Blob(this.audioChunks, { type: recMime });
        if (blob.size === 0) return;

        const formData = new FormData();
        const ext = recMime.includes('mp4') ? 'm4a' : recMime.includes('ogg') ? 'ogg' : 'webm';
        formData.append('file', blob, `speech.${ext}`);

        try {
          const res = await fetch(`${API_BASE}/api/voice/transcribe`, {
            method: 'POST',
            body: formData,
          });
          const data = await res.json();
          const spoken = String(data?.text || '').trim();
          if (res.ok && spoken) {
            this.lastInputWasVoice = true;
            this.question.set(spoken);
            this.send();
          } else {
            this.messages.update((list) => [
              ...list,
              {
                role: 'assistant',
                text: "I couldn't catch that clearly. Could you please repeat?",
                sources: [],
                steps: [],
                blocked: false,
                suggestions: [],
              },
            ]);
            this.scrollToBottom();
          }
        } catch {
          // Ignore network errors silently
        }
      };

      recorder.start();
      this.recording.set(true);
    } catch {
      alert('Microphone permission is required for voice input.');
    }
  }

  protected stopSpeaking(): void {
    this.ttsRequestId++;
    this.ttsAbortController?.abort();
    this.ttsAbortController = undefined;
    if (this.activeAudio) {
      this.activeAudio.pause();
      this.activeAudio.src = '';
      this.activeAudio = undefined;
    }
    this.speakingIndex.set(null);
  }

  protected async speakMessage(text: string, index: number): Promise<void> {
    const wasSameMessage = this.speakingIndex() === index;
    this.stopSpeaking();
    if (wasSameMessage) {
      return;
    }

    const reqId = ++this.ttsRequestId;
    const controller = new AbortController();
    this.ttsAbortController = controller;
    this.speakingIndex.set(index);

    try {
      const res = await fetch(`${API_BASE}/api/voice/speak`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, language: this.language() }),
        signal: controller.signal,
      });
      if (!res.ok || reqId !== this.ttsRequestId) return;

      const blob = await res.blob();
      if (reqId !== this.ttsRequestId) return;

      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      this.activeAudio = audio;

      audio.onended = () => {
        if (this.activeAudio === audio) {
          this.activeAudio = undefined;
          this.speakingIndex.set(null);
        }
        URL.revokeObjectURL(url);
      };

      await audio.play();
    } catch {
      if (reqId === this.ttsRequestId) {
        this.speakingIndex.set(null);
      }
    }
  }

  protected useSuggestion(text: string): void {
    if (this.busy()) {
      return;
    }

    this.mealPickerOpen.set(false);
    this.symptomPickerOpen.set(false);
    this.activeSection.set('Chat');
    this.question.set(text);

    if (this.connected()) {
      this.send();
    } else {
      const waitTimer = setInterval(() => {
        if (this.connected() && !this.busy()) {
          clearInterval(waitTimer);
          this.send();
        }
      }, 250);
      setTimeout(() => clearInterval(waitTimer), 6000);
    }
  }

  protected startMealPlanForCondition(conditionLabel: string): void {
    this.useSuggestion(`What Indian food and fluids should I eat right now for ${conditionLabel}?`);
  }

  private restoreVoiceStandbyAfterConversationSwitch(): void {
    if (this.voiceMode.active() || this.voicePageOpen()) return;

    this.voiceMode.startWakeWordStandby(
      () => {},
      (turn) => this.handleWakeWordTurn(turn),
    );
  }

  private stopVoiceBeforeConversationSwitch(): void {
    this.liveActive = false;
    this.voiceLive.stop();
    this.voiceMode.stopWakeWordStandby();
    this.voiceMode.exit();
    this.stopSpeaking();

    this.voicePageOpen.set(false);
    this.liveUserDraft = '';
    this.liveAiDraft = '';
    this.lastInputWasVoice = false;
  }

  // Start new chat and clear backend assessment state
  protected newChat(): void {
    if (this.busy()) {
      return;
    }

    this.stopVoiceBeforeConversationSwitch();
    this.autoSaveCurrentChat();

    const oldId = String(this.activeChatId());
    const nextId = Date.now();

    if (this.connected()) {
      this.socket.send({
        type: 'reset',
        conversationId: oldId,
        newConversationId: String(nextId),
      });
    }

    this.stopSpeaking();
    this.activeChatId.set(nextId);
    this.restoreVoiceStandbyAfterConversationSwitch();
    this.messages.set([]);
    this.responseTimes.set([]);
    this.busy.set(false);
    this.activeSection.set('Chat');
    this.scrollToBottom();
  }

  // History actions
  protected filteredHistory(): ChatHistoryItem[] {
    const query = this.historySearch().toLowerCase().trim();
    if (!query) {
      return this.chatHistory();
    }
    return this.chatHistory().filter(
      (item) =>
        item.title.toLowerCase().includes(query) ||
        item.messages.some((m) => m.text.toLowerCase().includes(query))
    );
  }

  protected openHistoryItem(item: ChatHistoryItem): void {
    if (this.busy()) {
      return;
    }
    this.stopVoiceBeforeConversationSwitch();
    this.activeChatId.set(item.id);
    this.restoreVoiceStandbyAfterConversationSwitch();
    this.messages.set([...item.messages]);
    this.responseTimes.set([]);
    this.activeSection.set('Chat');
    this.scrollToBottom();
  }

  protected async refreshTokenUsage(): Promise<void> {
    try {
      const uid = (this.authLoggedInUser() || this.userName() || 'web_guest').trim();
      const token =
        localStorage.getItem('carepulse_auth_token') ||
        sessionStorage.getItem('carepulse_auth_token') ||
        '';
      const apiBase =
        typeof window !== 'undefined' &&
        (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')
          ? window.location.port === '4200'
            ? 'http://localhost:8000'
            : ''
          : 'https://ai-health-assistant-elyr.onrender.com';
      const res = await fetch(`${apiBase}/api/family-voice/usage?user_id=${encodeURIComponent(uid)}`, {
        headers: token ? { Authorization: `Bearer ${token}` } : undefined,
      });
      if (!res.ok) return;
      const data = await res.json();
      if (typeof data?.usage?.total_tokens === 'number') {
        this.totalTokensUsed.set(data.usage.total_tokens);
        this.voiceMode.totalTokensUsed.set(data.usage.total_tokens);
      }
      if (data?.user_name && !this.userName().trim()) {
        this.userName.set(data.user_name);
      }
    } catch {
      // Keep current counter on offline/cold-boot
    }
  }

  protected displayTokensUsed(): number {
    return Math.max(this.totalTokensUsed(), this.voiceMode.totalTokensUsed());
  }

  protected async summarizeHistoryItem(item: ChatHistoryItem, event?: Event): Promise<void> {
    event?.stopPropagation();
    if (this.historySummaryLoading()) return;
    this.historySummaryLoading.set(true);
    this.historySummaryTitle.set(item.title || 'Consultation Summary');
    this.historySummaryText.set('');
    try {
      const uid = (this.authLoggedInUser() || this.userName() || 'web_guest').trim();
      const token =
        localStorage.getItem('carepulse_auth_token') ||
        sessionStorage.getItem('carepulse_auth_token') ||
        '';
      const apiBase =
        typeof window !== 'undefined' &&
        (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')
          ? window.location.port === '4200'
            ? 'http://localhost:8000'
            : ''
          : 'https://ai-health-assistant-elyr.onrender.com';
      const res = await fetch(`${apiBase}/api/family-voice/sessions/summary`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({
          user_id: uid,
          session_id: String(item.id),
          user_name: this.userName(),
          language: this.language(),
          title: item.title,
          turns: item.messages.map((m) => ({ role: m.role, text: m.text })),
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      this.historySummaryText.set(data.summary || 'No summary available for this session.');
      void this.refreshTokenUsage();
    } catch {
      const firstUser = item.messages.find((m) => m.role === 'user')?.text || item.title;
      const lastAi = [...item.messages].reverse().find((m) => m.role !== 'user')?.text || '';
      this.historySummaryText.set(
        `You discussed "${firstUser}" (${item.messages.length} messages). ${lastAi}`.trim()
      );
    } finally {
      this.historySummaryLoading.set(false);
    }
  }

  protected async summarizeLastSavedChat(): Promise<void> {
    const items = this.chatHistory();
    if (items.length > 0) {
      await this.summarizeHistoryItem(items[0]);
      return;
    }
    await this.summarizeHistoryItem({
      id: 0,
      title: 'Last Saved Consultation',
      savedAt: new Date().toISOString(),
      messages: [],
    });
  }

  protected deleteHistoryItem(id: number, event: Event): void {
    event.stopPropagation();
    const updated = this.chatHistory().filter((item) => item.id !== id);
    this.chatHistory.set(updated);
    this.persistHistory(updated);
  }

  protected clearAllHistory(): void {
    this.chatHistory.set([]);
    this.persistHistory([]);
  }

  // Health Reports upload & actions
  protected async onReportSelected(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement;
    const files = input.files;
    if (!files || files.length === 0) {
      return;
    }

    for (const file of Array.from(files)) {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      const sizeKb = Math.max(1, Math.round(file.size / 1024));
      const newReport: UploadedReport = {
        id,
        name: file.name,
        sizeLabel:
          sizeKb >= 1024 ? `${(sizeKb / 1024).toFixed(1)} MB` : `${sizeKb} KB`,
        uploadedAt: new Date().toISOString(),
        status: 'Uploading...',
      };

      const nextReports = [newReport, ...this.reports()];
      this.reports.set(nextReports);
      this.persistReports(nextReports);

      const formData = new FormData();
      formData.append('file', file);

      try {
        const res = await fetch(`${API_BASE}/api/reports/upload`, {
          method: 'POST',
          body: formData,
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || `Upload failed (${res.status})`);
        }
        this.updateReportStatus(id, 'Ready');
        void this.loadActiveCategories();
        if (data.status === 'duplicate') {
          this.uploadMessage.set(
            `"${file.name}" is already indexed and ready for questions.`
          );
        } else {
          this.uploadMessage.set(
            `"${file.name}" indexed (${data.chunksIndexed ?? 0} chunks) and ready for questions.`
          );
        }
      } catch (err: any) {
        this.updateReportStatus(id, 'Local Only');
        this.uploadMessage.set(
          `${err?.message || 'Could not index report'} â€” saved locally.`
        );
      }
    }

    input.value = '';
  }

  private updateReportStatus(
    id: string,
    status: UploadedReport['status']
  ): void {
    const updated = this.reports().map((r) =>
      r.id === id ? { ...r, status } : r
    );
    this.reports.set(updated);
    this.persistReports(updated);
  }

  // Upload Health Report, Doctor Prescription, or Medicine Image -> /api/medical-records/analyze
  protected async onMedicalRecordSelected(
    event: Event,
    recordType: 'health_report' | 'prescription' | 'medicine'
  ): Promise<void> {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file || this.busy()) {
      return;
    }

    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const sizeKb = Math.max(1, Math.round(file.size / 1024));
    const sizeLabel = sizeKb >= 1024 ? `${(sizeKb / 1024).toFixed(1)} MB` : `${sizeKb} KB`;
    const typeLabel =
      recordType === 'prescription'
        ? 'Doctor Prescription'
        : recordType === 'medicine'
          ? 'Medicine Photo'
          : 'Health Report';

    const pendingItem: UploadedReport = {
      id,
      name: file.name,
      sizeLabel,
      uploadedAt: new Date().toISOString(),
      status: 'Analyzing...',
      recordType,
    };

    const nextReports = [pendingItem, ...this.reports()];
    this.reports.set(nextReports);
    this.persistReports(nextReports);
    this.uploadMessage.set(`Reading ${typeLabel}: "${file.name}"...`);

    const formData = new FormData();
    formData.append('file', file);
    formData.append('record_type', recordType);
    formData.append('note', this.question().trim());
    formData.append('language', this.language());
    formData.append('conversation_id', String(this.activeChatId()));

    try {
      const res = await fetch(`${API_BASE}/api/medical-records/analyze`, {
        method: 'POST',
        body: formData,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Upload failed (${res.status})`);
      }

      const items: UploadedReportItem[] = Array.isArray(data.items) ? data.items : [];
      const hasAttention = items.some((i) =>
        /attention|verify|high|low|expiry/i.test(String(i.status || ''))
      );
      const badge = hasAttention ? 'Attention Needed' : 'Normal / Ready';

      const updated = this.reports().map((r) =>
        r.id === id
          ? {
              ...r,
              status: badge,
              summary: data.reply || '',
              items,
            }
          : r
      );
      this.reports.set(updated);
      this.persistReports(updated);
      this.uploadMessage.set(`${typeLabel} "${file.name}" analyzed (${badge}).`);

      const imageUrl = file.type.startsWith('image/') ? URL.createObjectURL(file) : undefined;
      this.messages.update((list) => [
        ...list,
        {
          role: 'user',
          text: `Uploaded ${typeLabel}: ${file.name}`,
          imageUrl,
          sources: [],
          steps: [],
          blocked: false,
          suggestions: [],
        },
        {
          role: 'assistant',
          text: data.reply || `I have reviewed your ${typeLabel.toLowerCase()}.`,
          sources: [{ number: 1, fileName: file.name, page: 1 }],
          steps: [],
          blocked: false,
          suggestions: [],
        },
      ]);
      this.activeSection.set('Chat');
      this.scrollToBottom();
    } catch (err: any) {
      this.removeReport(id);
      this.uploadMessage.set(err?.message || 'Could not analyze uploaded record.');
    } finally {
      input.value = '';
    }
  }

  protected askAboutReport(report: UploadedReport): void {
    this.messages.update((list) => [
      ...list,
      {
        role: 'assistant',
        text:
          report.summary ||
          `Please re-upload "${report.name}" using one of the Health Report, Prescription, or Medicine cards so I can read its contents directly.`,
        sources: [{ number: 1, fileName: report.name, page: 1 }],
        steps: [],
        blocked: false,
        suggestions: [],
      },
    ]);
    this.activeSection.set('Chat');
    this.scrollToBottom();
  }

  protected removeReport(id: string): void {
    const updated = this.reports().filter((r) => r.id !== id);
    this.reports.set(updated);
    this.persistReports(updated);
  }

  protected filteredReports(): UploadedReport[] {
    const filter = this.recordFilter();
    const query = this.recordSearch().toLowerCase().trim();
    return this.reports().filter((r) => {
      const rType = r.recordType || 'health_report';
      if (filter !== 'all' && rType !== filter) {
        return false;
      }
      if (!query) {
        return true;
      }
      return (
        r.name.toLowerCase().includes(query) ||
        (r.summary || '').toLowerCase().includes(query) ||
        (r.items || []).some((i) => i.name.toLowerCase().includes(query) || i.detail.toLowerCase().includes(query))
      );
    });
  }

  protected async searchMedicine(): Promise<void> {
    const q = this.medicineQuery().trim();
    if (!q || this.medicineSearching()) {
      return;
    }
    this.medicineSearching.set(true);
    this.medicineError.set('');
    this.medicineResult.set(null);
    try {
      const url = `${API_BASE}/api/medicines/search?q=${encodeURIComponent(q)}&language=${encodeURIComponent(this.language())}`;
      const res = await fetch(url);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Search failed (${res.status})`);
      }
      this.medicineResult.set(data);
    } catch (err: any) {
      this.medicineError.set(err?.message || 'Could not search medicine information.');
    } finally {
      this.medicineSearching.set(false);
    }
  }

  // Handle backend WebSocket events
  private handleEvent(event: ServerEvent): void {
    switch (event.type) {
      case 'step':
        this.updateLast((message) => ({
          ...message,
          steps: this.upsertStep(message.steps, event),
        }));
        break;

      case 'sources':
        this.updateLast((message) => ({
          ...message,
          sources: event.sources,
        }));
        break;

      case 'token':
        this.updateLast((message) => ({
          ...message,
          text: message.text + event.text,
        }));
        break;

      case 'blocked':
        this.updateLast((message) => ({
          ...message,
          text: event.message,
          blocked: true,
        }));
        break;

      case 'suggestions':
        this.updateLast((message) => ({
          ...message,
          suggestions: event.suggestions,
        }));
        break;

      case 'error':
        this.updateLast((message) => ({
          ...message,
          text: `âš ï¸ ${event.message}`,
        }));
        this.busy.set(false);
        this.autoSaveCurrentChat();
        break;

      case 'done': {
        const elapsed =
          (performance.now() - this.responseStartTime) / 1000;

        this.responseTimes.update((times) => [
          ...times,
          Number(elapsed.toFixed(2)),
        ]);

        this.busy.set(false);
        this.autoSaveCurrentChat();
        this.scrollToBottom();
        if (this.voiceMode.active()) {
          this.stopSpeaking();
          const lastMsg = this.messages().at(-1);
          void this.voiceMode.speak(lastMsg?.role === 'assistant' ? lastMsg.text : '');
        } else if (this.lastInputWasVoice) {
          this.lastInputWasVoice = false;
          const idx = this.messages().length - 1;
          const lastMsg = this.messages().at(idx);
          if (lastMsg?.role === 'assistant' && lastMsg.text) {
            void this.speakMessage(lastMsg.text, idx);
          }
        }
        break;
      }

      case 'reset_done':
        break;
    }
  }

  private upsertStep(
    steps: StepEvent[],
    step: StepEvent
  ): StepEvent[] {
    const exists = steps.some((item) => item.name === step.name);

    return exists
      ? steps.map((item) => (item.name === step.name ? step : item))
      : [...steps, step];
  }

  private updateLast(
    change: (message: ChatMessage) => ChatMessage
  ): void {
    this.messages.update((list) => {
      const last = list.at(-1);
      if (!last || last.role !== 'assistant') {
        return list;
      }
      return [...list.slice(0, -1), change(last)];
    });

    this.scrollToBottom();
  }
}


