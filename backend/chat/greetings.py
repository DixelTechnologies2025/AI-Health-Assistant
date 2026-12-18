
import re


GREETING_GROUPS = [
    ("good morning",
     "Good morning{name}! Hope you slept well. How are you feeling today?"),

    ("good afternoon",
     "Good afternoon{name}! Have you had lunch yet? How are you feeling?"),

    ("good evening",
     "Good evening{name}! How was your day? How are you feeling?"),

    ("good night",
     "Good night{name}. Rest well and take care."),

    ("hi|hello|hey|hai|hii|hlo|hiii|helo",
     "Hi{name}! How are you feeling today?"),

    ("hey there|yo|sup",
     "Hey{name}! Good to see you. How are you doing?"),

    ("hi carepulse|hello carepulse|hey carepulse",
     "Hi{name}! I'm here. What's on your mind?"),

    ("long time no see",
     "Good to have you back{name}! How have you been?"),

    ("nice to meet you",
     "Nice to meet you too! I'm CarePulse AI, here to help with your health. How are you feeling?"),

    ("namaste|namaskaram|namaskar",
     "Namaste{name}! How are you feeling today?"),

    ("ela unnaru|ela unnav|bagunnara|bagunnava",
     "Nenu bagunnanu{name}! Meeru ela unnaru? Ee roju ela anipistondi?"),

    ("kaise ho|kaise hain|kya haal hai",
     "Main theek hoon{name}! Aap kaise ho? Aaj tabiyat kaisi hai?"),

    ("salaam|salam|assalamu alaikum|assalamualaikum",
     "Wa alaikum assalam{name}! How are you feeling today?"),

    ("how are you|how r u|how are u|how r you|how are you doing|how is it going",
     "I'm doing great, thank you for asking! How are you feeling today?"),

    ("what are you doing|what r u doing|what's up|whats up|whatcha doing",
     "I'm right here, ready to help with health questions, food ideas or home remedies. How are you feeling today?"),

    ("who are you|who r u|what is your name|what's your name|whats your name",
     "I'm CarePulse AI, your personal health assistant. How can I help you today?"),

    ("are you there|you there|hello are you there",
     "Yes, I'm right here with you. Tell me, how can I help today?"),

    ("i am fine|i'm fine|im fine|i am doing well|i'm good|i am good",
     "Glad to hear that! Anything I can help with today?"),

    ("i am not feeling well|i'm not feeling well|i feel sick|i am unwell",
     "I'm sorry you're not feeling well{name}. Tell me what's bothering you, and we'll go step by step."),

    ("not so good|not good",
     "I'm sorry to hear that. What's bothering you? Take your time."),

    ("i am tired|i'm tired|im tired",
     "That sounds draining. Have you been sleeping well? Tell me more."),

    ("i feel better now|i am feeling better|feeling better now",
     "I'm glad you're feeling better{name}. Are any symptoms still troubling you?"),

    ("thank you|thanks|thank you so much|thanks a lot",
     "Anytime{name}! Take care of yourself."),

    ("okay|ok|fine",
     "Alright! Let me know if you need anything else."),

    ("take care",
     "You too{name}! Stay healthy."),

    ("bye|goodbye|good bye|see you|see you later",
     "Take care{name}! Come back anytime, I'm here if you need me."),
]


def greeting_response(text, name=None, active=False):
    clean = re.sub(r"\s+", " ", (text or "").strip().lower())
    clean = clean.strip(" .!?,")
    clean = clean.replace(chr(8217), "'")

    # Preserve active consultations and permission answers.
    if active:
        return None

    safe_name = str(name or "").strip()
    suffix = ", " + safe_name if safe_name else ""

    for variants, reply in GREETING_GROUPS:
        if clean in variants.split("|"):
            return reply.format(name=suffix)

    return None
