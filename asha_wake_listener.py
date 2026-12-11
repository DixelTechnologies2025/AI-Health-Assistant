import re
import time
import webbrowser
import speech_recognition as sr

CAREPULSE_URL = "https://carepulse-ai.aihealthchatbot.workers.dev?autostart=asha"
COOLDOWN_SECONDS = 8.0

WAKE_PATTERN = re.compile(
    r"\b(?:(?:hey|hi|hello|ok|okay|yo|dear)\s+)?"
    r"(?:asha|aasha|ashaa|usher|asia|ash|aash|asha\s*ji)\b",
    re.IGNORECASE,
)

rec = sr.Recognizer()
rec.pause_threshold = 0.5
rec.non_speaking_duration = 0.35
rec.dynamic_energy_threshold = True
rec.energy_threshold = 250

last_trigger = 0.0

while True:
    try:
        with sr.Microphone() as mic:
            rec.adjust_for_ambient_noise(mic, duration=0.8)
            print("Asha background listener ready (say 'Asha', 'Hey Asha', 'Hi Asha', etc.)...")
            while True:
                try:
                    audio = rec.listen(mic, timeout=3, phrase_time_limit=4)
                    heard = rec.recognize_google(audio, language="en-IN").strip()
                    if heard and WAKE_PATTERN.search(heard):
                        now = time.time()
                        if now - last_trigger >= COOLDOWN_SECONDS:
                            last_trigger = now
                            print(f"Wake word detected ('{heard}') -> Launching CarePulse AI")
                            webbrowser.open(CAREPULSE_URL)
                except (sr.WaitTimeoutError, sr.UnknownValueError):
                    continue
                except KeyboardInterrupt:
                    raise
                except Exception as inner_exc:
                    print("Mic read retry:", inner_exc)
                    time.sleep(0.4)
    except KeyboardInterrupt:
        print("Stopped Asha wake listener.")
        break
    except Exception as outer_exc:
        print("Re-initializing microphone:", outer_exc)
        time.sleep(1.5)
