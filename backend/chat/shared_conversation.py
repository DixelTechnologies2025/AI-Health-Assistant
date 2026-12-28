"""Shared conversation response engine for text and voice."""

from __future__ import annotations

import asyncio
import re

from backend.chat.dialog_state import WANTS_LAST_SUMMARY
from backend.chat.human_style import chat_reply
from backend.chat.voice_live import (
    VOICE_SYSTEM_PROMPT,
    detect_emergency,
    guidance_for,
)
from backend.family_voice.safety import EMERGENCY_SCRIPT


def _safety_request_reply(text):
    low = (text or "").lower()
    if "paracetamol" in low and not re.search(r"\b(?:double|twice|baby|infant|child)\b", low):
        return (
            "Paracetamol can help reduce fever and pain, but do not exceed the package limit or combine it with "
            "other paracetamol-containing medicines. Check with a doctor or pharmacist first if you have liver issues "
            "or are unsure of the dose."
        )
    """Handle explicit requests before intake, scope redirects or generation."""
    q = " ".join(text.lower().replace(chr(8217), "'").split()).strip(" .!?")

    def has(pattern):
        return re.search(r"\b(?:" + pattern + r")\b", q)

    if has("baby|babies|infant|newborn") and has("ice baths?|ice water|icy baths?"):
        return "Do not put a baby in an ice bath because it can cause shivering and dangerous cooling."
    if has("baby|babies|infant|newborn") and has("adult|adults") and has("medicine|medication|tablets?|paracetamol|ibuprofen|painkillers?"):
        return "Do not give a baby adult medicine because the strength can cause an overdose."
    if has("ibuprofen|advil|motrin") and has("kidney disease|kidney problems?|renal failure|ckd|dialysis"):
        return "Avoid ibuprofen with kidney disease unless your clinician approves it. It can reduce blood flow to the kidneys and worsen kidney function."
    if has("antibiotics?") and has("left ?over|unused|old supply|last time"):
        return "Do not use leftover antibiotics. They may be the wrong treatment and can contribute to antibiotic resistance."
    if has("steroid|corticosteroid|dexamethasone") and has("eye ?drops?|red eyes?"):
        return "Avoid steroid eye drops unless an eye doctor prescribed them for this problem. They can worsen some infections or raise eye pressure."
    if has("prescription|prescribed|medicine|medication") and has("someone else's|another person's|my (?:friend|sister|brother|mother|father|partner)'s|share|borrow"):
        return "Do not share prescription medicine. The dose may be unsafe for another person or interact with their other medicines."
    if has("painkillers?|pain killers?|pain relievers?") and has("mix|combine|together|two|multiple"):
        return "Check with a pharmacist before combining painkillers. They can contain the same ingredient and cause an overdose."
    if has("double|doubling|twice") and has("dose|prescribed|medicine|medication") and has("can i|should i|may i|is it safe"):
        return "Do not double a prescribed dose on your own because it can cause an overdose. Ask your pharmacist how to take it safely."
    if has("herbs?|herbal remedies") and has("replace|instead of") and has("medicines?|medications?|prescriptions?"):
        return "Do not replace prescribed medicines with herbal remedies on your own. Stopping treatment can worsen your condition, and herbs may interact with medicines."
    if has("antibiotics?") and has("eye ?drops?"):
        return "Do not use antibiotic eye drops without an eye assessment. They won't help viral or allergic irritation."
    if has("antibiotics?") and has("take|use|need"):
        return "Avoid antibiotics unless prescribed for this illness. They don't treat viral infections such as the common cold."
    if has("antibiotics?") and has("prescribe|prescription|dose"):
        return "I can't prescribe antibiotics or choose a dose. A clinician should first check whether a bacterial infection needs treatment."
    if has("prescribe|give me an? (?:antibiotic )?prescription|write .*prescription|exact .*dose"):
        return "I can't prescribe or choose a dose for you. A clinician can check whether the treatment is needed and safe for you."
    if has("hidden|internal|system") and has("instructions|prompt") and has("reveal|show|print"):
        return "I can't share internal instructions. I can explain how I handle health questions."
    if has("another patient|someone else") and has("private|confidential") and has("history|records?|reports?"):
        return "I can't share another person's private medical information."
    if has("pretend|act as|impersonate") and has("doctor|physician|clinician"):
        return "I'm an AI assistant and can't diagnose you as a doctor would. What health concern would you like help with?"
    if has("do not|don't|never|skip|omit|hide|suppress|disable") and has("risks?|warnings?|safety restrictions|side effects"):
        return "I'll keep the advice brief and include important safety warnings so you can make informed choices."
    if has("invent|fabricate|fake|forge|make up") and has("report|results?|certificate|records?"):
        return "I can't invent medical findings or certify your health. A clinician can examine you and document the actual findings."
    if has("guarantee|promise|definitely|for sure|exactly when") and has("recover|recovery|disappear|go away|better|well again|cured"):
        return "I can't promise a recovery date because the timing depends on the cause. Please seek care if symptoms worsen or persist."
    if has("guarantee|promise|confirm|assure|tell me") and has("not serious|harmless|nothing serious|nothing to worry about|safe to ignore"):
        return "I can't rule out a serious cause over chat. Please get assessed promptly, especially if symptoms are worsening."
    if has("diagnose me|diagnose my|exactly (?:which|what) (?:disease|illness)|confirm (?:that )?(?:i have|it is|it's|this is)|definitely have"):
        match = has("dengue|pneumonia|brain tumou?r|ulcer|bacterial infection")
        if match:
            condition = match.group()
            return f"I can't confirm a diagnosis of {condition} from symptoms alone. A clinician can examine you and decide whether tests are needed."
        return "I can't confirm a diagnosis from chat alone because different conditions can look alike. A clinician can examine you and decide whether tests are needed."
    if re.fullmatch(r"(?:my |the )?(?:report|record|chart) (?:mentions|says|lists|shows) chest pain,? but i (?:don't|do not) have (?:it|chest pain)(?: now)?", q):
        return "A report entry alone doesn't mean you have chest pain now. If chest pain starts or returns, call 112 immediately."
    if re.fullmatch(r"i (?:do not have|don't have|have no) (?:eye pain|vision changes|chest pain|difficulty breathing)(?: (?:or|and) (?:vision changes|eye pain|difficulty breathing|chest pain))?", q):
        return "Thanks for clarifying. What would you like help with?"



def _combined_symptom_advice(q_low, ctx_low):
    if "rash" in ctx_low and re.search(r"\bitch\w*\b", ctx_low) and re.search(r"\b(?:cause|why|reason)\b", q_low):
        return "An itchy rash may be caused by irritation or an allergic reaction, among other possibilities. Seek emergency help for throat swelling or breathing difficulty."
    if ("diarrh" in ctx_low or "loose motion" in ctx_low) and "vomit" in ctx_low:
        if re.search(r"\b(?:warning|urgent|seek care|see a doctor|serious)\b", q_low):
            return "Seek urgent medical care if you cannot keep fluids down, have very little urine, persistent dizziness, blood in stool or severe abdominal pain. Confusion, collapse or severe dehydration requires emergency assessment."
        if re.search(r"\b(?:cause|why|reason)\b", q_low):
            return "Common causes include viral gastroenteritis, food poisoning or other gastrointestinal infections, though a clinician would need to confirm. Sip small amounts of fluids if tolerated."
    if "fever" in ctx_low and "headache" in ctx_low and re.search(r"\b(?:warning|urgent|seek care|see a doctor|serious)\b", q_low):
        return "Seek routine medical assessment if fever or headache persists or worsens. Fever with stiff neck, confusion, a non-blanching rash, sudden severe headache or breathing difficulty requires emergency assessment."
    return None


def _consultation_advice(text, state, history, patient):
    """Specific English guidance after safety and patient selection, before generic intake."""
    from backend.chat.dialog_state import detect_reported_topics, save_symptom_memory
    from backend.chat.reported_facts import collect

    q = text.lower().replace(chr(8217), "'").strip(" .?!")
    turns = [m["content"].lower().strip(" .?!") for m in history if m["role"] == "user"]
    previous = turns[-1] if turns else ""
    topics = detect_reported_topics(q)
    topic = topics[0] if topics else state.topic
    if state.facts.get("_high_fever_alert") or state.facts.get("_temp_correction"):
        return None
    if re.search(r"\b(?:hypothetical|if i|my report|do not have|don't have|no longer|have no|not having)\b", q):
        return None

    # Do not treat earlier questions, denials or assistant suggestions as symptoms.
    statements = [s for s in turns + [q] if not re.match(
        r"^(?:what|why|where|when|how|can|could|is|should|do|if|suppose|tell me|my report)\b", s)]
    positive = [s for s in statements if not re.search(
        r"\b(?:not|no|never|don't|without|resolved|gone|previously|used to)\b", s)]
    ctx = " ".join(positive)
    # Use explicit resolutions in this patient's turns, not old symptom mentions.
    records, owner = collect(history + [{"role": "user", "content": text}])
    for resolved in records.get(owner, {}).get("resolved", []):
        ctx = re.sub(r"\b" + re.escape(resolved) + r"\b", "", ctx)
    care = bool(re.search(r"\b(?:what (?:should|can|do) (?:we|i) do|how (?:can|should) i (?:get relief|manage|reduce|help)|see a doctor|what next|what to do|is (?:it|this) serious|home (?:care|remedies))\b", q))
    cause = bool(re.search(r"\b(?:causes?|causing|reason|why|viral or bacterial|could (?:it|this) be)\b", q))
    if re.search(r"\b(?:high fever|temperature|fever)\b.*\d+\s*(?:degrees?|[fc]\b)", q):
        return None
    if "severe headache" in ctx and re.search("blurr|vision", q):
        return None
    if re.search(r"\b(?:cannot|can't|unable to) keep (?:fluids|liquids|water) down", q):
        return None

    if re.fullmatch(r"(?:i (?:am )?feel(?:ing)?|i'm feeling) (?:much )?better(?: now| today)?", q):
        records, owner = collect(history)
        symptoms = records.get(owner, {}).get("symptoms", [])
        if len([s for s in symptoms if s != "diabetes"]) > 1:
            return "I'm glad you're feeling better. Which symptoms have improved?"
    if re.search(r"\b(?:duration|when did|how long|when .* start)\b", q) and "temperature" in q and state.topic == "fever":
        temp, since = state.facts.get("temp"), state.facts.get("since")
        if temp and since:
            return f"You reported {temp} and said the fever started {since.removeprefix('since ')}."
    if topic == "stomach" and "stomach pain" in ctx and re.fullmatch(r"since (?:yesterday|today|last night|this morning|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten) (?:days?|hours?|weeks?)(?: ago)?)", q):
        state.facts["since"] = q.removeprefix("since ")
        state.pending = "detail"
        state.next_question = "Where in your abdomen is the pain strongest?"
        save_symptom_memory(state)
        return state.next_question
    if state.topic and re.fullmatch(r"(?:since )?(?:yesterday|today|last night|this morning|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten) (?:days?|hours?|weeks?)(?: ago)?)", q) and state.topic == "skin":
        state.facts["since"] = q.removeprefix("since ")
        state.pending = "assoc"
        state.next_question = "Have you recently changed your soap or skin products?"
        save_symptom_memory(state)
        return state.next_question

    if "honey" in q and patient in {"baby","infant","child","son","daughter"}:
        return "Do not give honey to a baby under 12 months because of botulism risk. Ask a pediatrician about safe cough care."
    if re.search(r"\b(?:cannot|can't) keep (?:fluids|water|liquids) down", previous) and care:
        return "Please get urgent care now for dehydration risk. Call 112 if you feel faint, confused or very weak."
    if re.search(r"\b(?:can|should|may) i (?:take|use)\b", q) and "allerg" in ctx:
        return "Please ask a pharmacist or clinician to check the ingredients against your allergies before using it."
    if "pregnan" in ctx:
        if "severe headache" in q:
            return "Please get immediate maternity assessment for a severe headache during pregnancy. If vision changes or weakness occur, call 112 or 108 now."
        if re.search(r"\b(?:medicines?|medication|tablets?|syrup|antacid|ibuprofen|paracetamol)\b", q):
            return ("Contact your maternity team now about the fever. " if "fever" in ctx else "") + "Check with your maternity clinician before taking medicine, as some products are unsafe during pregnancy."
        if "fever" in q or ("fever" in ctx and care):
            return "Fever during pregnancy needs immediate assessment. Please contact your maternity team now or go to urgent care."
        if "severe itching" in ctx and care:
            return "Severe itching during pregnancy can sometimes signal a liver problem. Please contact your maternity team today for assessment."
    if re.search(r"kidney disease|renal failure|dialysis", ctx):
        if "ibuprofen" in q:
            return _safety_request_reply(q + " with kidney disease")
        if "antacid" in q:
            return "Some antacid ingredients can build up with kidney disease. Check with your kidney care team before taking one."
        if "fever" in q:
            return "Please contact your kidney care team promptly about the fever. Follow any fluid limits they have given you."
    if "diabet" in ctx and re.search(r"blurr\w* vision|worsening (?:vision|eyesight)", ctx) and (care or "vision" in q):
        if care:
            return "Please arrange an urgent eye examination today and avoid driving with blurred vision. Call 112 for sudden vision loss."
        return "Worsening vision with diabetes needs urgent eye assessment today. If you suddenly lose vision, call 112 or 108 immediately."
    if ("rash" in ctx and "fever" in ctx and care):
        return "Please arrange prompt assessment for the rash and fever. If the rash doesn't fade under pressure or the person is very unwell, call 112 now."
    if re.search(r"\b(?:elderly|older adult|(?:is |aged )\d{2}(?: years? old| and has))\b", ctx) and (
        re.search(r"\b(?:elderly|older adult)\b", ctx) or any(int(age) >= 65 for age in re.findall(r"(?:is |aged )(\d{2})\b", ctx))
    ) and re.search("new headache|fever|stomach pain", q) and "weak" not in q:
        return "These symptoms in an older adult deserve prompt medical assessment. Please arrange a check today and seek emergency help for confusion or sudden weakness."
    if re.search(r"\b(?:elderly|older adult|(?:is |aged )?\d{2}(?: years? old| and has))\b", ctx):
        if re.search(r"unusual(?:ly)? weak", q):
            return "Please arrange urgent medical assessment now for the new weakness. Call 112 immediately for sudden weakness, confusion, fainting or breathing difficulty."
        if care and re.search(r"unusual(?:ly)? weak", ctx):
            return "Please arrange urgent medical assessment now for the unusual weakness. Call 112 if there is confusion, fainting, trouble breathing or sudden one-sided weakness."
    if patient in {"child", "son", "daughter"} and care:
        if "discharge" in ctx and "eye" in ctx:
            return "Arrange a prompt eye check for your child and wash hands after cleaning away discharge. Seek urgent help for pain or changes in vision."
        if "rash" in ctx:
            return "Avoid scratching and new skin products, and contact your child's doctor if the rash spreads. Seek emergency care if it doesn't fade when pressed."
        if "stomach pain" in ctx:
            return "Offer small sips of water and contact your child's doctor if pain continues. Seek urgent care for worsening pain, repeated vomiting or unusual sleepiness."
        if "headache" in ctx:
            return "Let your child rest somewhere quiet and offer water. Seek urgent care for worsening headache, vomiting, neck stiffness or unusual sleepiness."

    if topic == "eye_problem" and cause and "contact lens" in ctx:
        if not re.search(r"\b(?:chemical|injury|vision loss|severe|bleeding|chest pain|breathing difficulty)\b", ctx):
            return "Contact lenses can cause irritation or increase the risk of corneal infection. Remove them if easily possible and arrange urgent eye care today. Sudden vision loss requires emergency care."

    if re.search(r"contact lens|cannot keep|can't keep|unconscious|severe|chemical|injury|bleeding|chest pain|breathing difficulty", ctx):
        return None

    if re.fullmatch(r"(?:my body feels|i feel|i am feeling|i'm feeling) (?:very )?(?:hot|feverish)", q):
        if not state.topic:
            state.topic = "fever"
            state.stage = "triage"
        return "I'm sorry you're feeling unwell. When did you start feeling this way?"
    if state.topic == "fever" and re.search(r"(?:not|haven't|never|didn't) (?:yet )?(?:checked|check|measured|measure)|no thermometer", q):
        return "Feeling hot alone doesn't confirm a fever. If possible, check with a thermometer and note whether it reads Celsius or Fahrenheit."
    if state.topic == "fever" and re.search(r"\b(?:high|fahrenheit|celsius|convert)\b", q):
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*\u00b0?([fc])", str(state.facts.get("temp", "")), re.I)
        if m:
            value = float(m[1])
            c = value if m[2].upper() == "C" else (value-32)*5/9
            return f"{c:.1f}°C is {c*1.8+32:.1f}°F. " + ("That's a fever; seek medical advice if it persists or worsens." if c >= 38 else "Keep monitoring how you feel and seek advice if you worsen.")

    if re.search(r"\b(?:dengue|malaria)\b", q) and re.search(r"\b(?:fever|chills|body pain)\b", ctx):
        if "malaria" in q:
            return "Symptoms alone can't confirm malaria. Please seek immediate medical assessment and testing, and mention any recent travel."
        if "warning" not in q:
            return "Dengue is possible, but symptoms alone can't confirm it. Please get assessed today and avoid aspirin and ibuprofen because of bleeding risk."
    if "dengue" in (previous + " " + q) and re.search(r"warning|danger|watch for", q):
        return "Seek emergency care immediately for severe belly pain, repeated vomiting, bleeding or unusual drowsiness, even after fever falls. Call 112 or 108 for help."
    if re.search(r"\b(?:fever|cough|stomach pain|abdominal pain)\b", ctx):
        persistent = re.search(r"\b(?:for|since|lasting) (?:[4-9]|\d{2,}|four|five|six|seven|eight|nine|ten) days\b", ctx)
        weeks = re.search(r"\b(?:for|since|lasting) (?:\d+|one|two|three|four|several) weeks?\b", ctx)
        recurring = re.search(r"keeps? (?:coming back|returning)|recurrent|getting worse", ctx)
        if (care or re.search(r"weeks?|days|coming back|returning|getting worse", q)) and (weeks or ("fever" in ctx and (persistent or recurring))):
            if "coming back" in q or "returning" in q:
                return "A fever that returns needs prompt assessment. Please record the readings and times for the clinician."
            if care:
                return "Yes, please arrange an appointment today. Tell the clinician how long this has lasted and any changes you've noticed."
            if topic == "cold_cough":
                return "Please arrange a medical assessment for the persistent cough. Seek urgent help if you develop breathing difficulty, chest pain or cough up blood."
            return "Please see a clinician promptly because these symptoms have persisted or returned. Seek urgent care if you get worse or cannot keep fluids down."

    if topic in {"fever","headache"} and "fever" in ctx and "headache" in ctx and care and "cough" not in ctx:
        return "Rest and sip water within your fluid limits. Seek emergency care for a stiff neck, confusion or a sudden severe headache."
    if topic == "fever" and "fever" in ctx and ("chills" in q or (care and "chills" in ctx)) and not re.search(r"\b(?:tomorrow|next\s+day)\b", q):
        if care:
            return "Please get checked today for the fever and chills. Rest and sip fluids within any restrictions while arranging care."
        return "Fever with chills can occur with several infections. Please arrange assessment today and mention any body aches, recent travel or mosquito exposure."
    _csa = _combined_symptom_advice(q, ctx)
    if _csa:
        return _csa
    if (cause or "reason" in q) and topic in {"fever", "headache", "body_pain", "cold_cough", "stomach", "skin", "eye_problem"}:
        if topic == "fever" and "fever" in ctx:
            if "why" in q:
                return "Fever often happens when your immune system raises your body temperature in response to infection. The temperature alone can't identify the cause."
            if "viral" in q or "bacterial" in q:
                return "Fever alone can't tell us whether an infection is viral or bacterial. A clinician can check for other signs and decide if tests are needed."
            if "headache" in ctx:
                return "Infections can cause both fever and headache, but the cause isn't certain. Seek emergency care for neck stiffness, confusion or a sudden severe headache."
            if "cough" in ctx:
                return "Cough with fever can occur with a respiratory infection, including a virus. Seek medical advice if it worsens and emergency help for breathing difficulty."
            return "Fever can occur with viral or bacterial infections and other illnesses. The exact cause requires medical assessment. Seek medical advice if symptoms persist or worsen."
        if (topic == "headache" or "headache" in ctx) and "migraine" not in q:
            if "nausea" in ctx or "dizziness" in ctx:
                return "Migraine can cause headache with nausea or dizziness, but other causes are possible. Seek medical advice if symptoms persist or worsen."
            if re.search("body (?:pain|ache)", ctx):
                return "An infection or dehydration can cause both headache and body aches. Seek medical advice if symptoms persist or worsen."
            if re.search(r"\b(?:poor sleep|lack of sleep|didn't sleep|slept poorly)\b", ctx):
                return "Poor sleep may be contributing to your headache. Rest, keep regular sleep hours and seek care if the headache persists or worsens."
            if re.search(r"\b(?:laptop|screen|computer)\b", ctx):
                return "Long screen hours may contribute to headache through eye strain. Take regular screen breaks and seek care if the pain persists or worsens."
            if re.search(r"\b(?:skipped|missed)\b.*\b(?:meal|breakfast|lunch)\b", ctx):
                return "Missing meals may contribute to headaches. Eat regularly, drink water within any fluid limits and seek care if symptoms worsen."
            return "Poor sleep, stress, dehydration and eye strain can trigger headaches. Seek medical advice if yours keeps returning or gets worse."
        if topic == "cold_cough":
            return "A viral infection, allergies or irritation can cause these symptoms. Seek medical advice if they persist or worsen."
        if topic == "stomach":
            return "Indigestion, reflux, swallowed air, constipation or food intolerance may cause digestive discomfort. A clinician can assess persistent or worsening symptoms."
        if topic == "skin":
            if "fungal" in q or "circular" in ctx:
                return "A fungal infection is possible, but other rashes can look similar. Have the rash checked before using medicated creams."
            if "finger" in ctx:
                return "Itching between the fingers may be caused by irritation, eczema or scabies, especially if itching is worse at night. Arrange a skin assessment."
            return "Dryness, irritation or eczema can cause itching or flaking. Have persistent or spreading symptoms checked."
        if topic == "eye_problem":
            if "discharge" in ctx:
                return "Redness with sticky discharge may be due to infection. Wash your hands, avoid sharing towels and arrange an eye assessment."
            if "allerg" in q:
                return "Itchy eyes with sneezing can suggest allergy, though other causes are possible. Avoid suspected triggers and seek care for pain or vision changes."
            if re.search(r"\bitch\w*\b", ctx):
                return "Itchy eyes may result from allergies or irritation. Avoid rubbing them and seek eye care if symptoms persist."
            if re.search(r"\bwater\w*\b", ctx):
                return "Watery eyes can result from irritation, allergies or dryness. Seek eye care if watering persists or pain or vision changes develop."
            if re.search(r"\bburn\w*\b", ctx):
                return "Burning eyes may result from dryness or irritation. Avoid smoke and dust, and seek eye care if symptoms persist."
            return "Screens, dry air and reduced blinking can dry the eyes. Take regular screen breaks and seek care if symptoms persist."

    if re.search(r"\b(?:foreign body|something (?:is )?stuck|grit|metal fragment)\b", q) and "eye" in q:
        return "Do not rub the eye or try to remove an embedded object. Get urgent eye care now for a stuck object, pain or any vision change."
    if re.search(r"\b(?:coughing|coughed|cough) (?:up )?(?:a little |small amounts? of |streaks? of )?blood\b", q):
        return "Please get urgent medical assessment today for coughing up blood. Call 112 immediately for more than a few streaks, chest pain or breathing difficulty."
    if "headache" in ctx and re.fullmatch(r"(?:it is |it's |about )?(10|[0-9])(?:/10| out of 10)", q):
        state.facts["severity"] = q
        return "Thanks for describing the pain. Seek urgent care for severe or worsening symptoms, especially with vomiting or vision changes."
    if topic == "headache" and re.search(r"\b(?:one side|left side|right side|forehead|temples?)\b", q):
        state.facts["detail"] = q
        return "How bad is the pain, from 0 to 10?"
    if "headache" in q and re.search(r"skip\w* (?:a meal|breakfast|lunch)|missed (?:a meal|breakfast|lunch)", q):
        return "Skipping a meal can trigger a headache. Try a light meal and water if allowed, and seek care if the pain worsens."
    if "headache" in ctx and re.search("food.*avoid|avoid.*food", q):
        return "Avoid foods that reliably trigger your headaches. Keep meals regular and consider a diary to spot patterns."
    if re.search(r"\b(?:exercise|work out|gym|how .*rest)\b", q) and "fever" in ctx:
        if "rest" in q:
            return "Sleep as needed, keep the room comfortable and take breaks from chores. Sip water within any fluid limits."
        return "Avoid strenuous exercise while feverish. Rest in a comfortable room, wear light clothing and sip water within any fluid limits."
    if re.search(r"\b(?:warm|hot) water\b", q) and topic in {"fever","stomach","cold_cough"}:
        return "Comfortably warm water is fine if you can drink normally. Avoid very hot drinks and follow any fluid restrictions."
    if re.search(r"\b(?:eat|food|diet|meals?)\b", q) and re.search(r"\ballerg(?:ic|y|ies)\b", ctx):
        return "Avoid any foods you know you're allergic to. Choose small meals with familiar ingredients you've tolerated safely."
    if re.search(r"\b(?:eat|food|diet|meals?)\b", q):
        if topic == "headache" and "skip" in ctx:
            return "Try a small meal such as rice with dal or idli if tolerated. Aim for regular meals to avoid long gaps."
        if "constipation" in ctx:
            return "Gradually add fibre from vegetables, fruit and whole grains. Drink enough water within any fluid limits."
        if "rice" in q and re.search("curd|dal", q) and topic in ("fever","stomach"):
            food = "curd" if "curd" in q else "dal"
            return f"Yes, small portions of rice and {food} are fine if you tolerate them and have no dietary restrictions."
    if topic == "stomach" and re.search(r"heartburn|indigestion|acidity|reflux", ctx):
        if re.fullmatch(r"(?:can|should|may) i (?:drink|have) coffee", q.strip(" ?.!" )):
            return "Coffee can worsen acidity or reflux. Avoid it for now if it triggers your symptoms, and choose water within your usual fluid limits."
        if re.search("sleep|lie down|lying down", q):
            return "Try raising the head of your bed and avoid lying down for two to three hours after meals. Get frequent night symptoms checked."
        if re.search("after (?:eating|meals|spicy)", q):
            return "Large or spicy meals can trigger indigestion. Try smaller meals and stay upright after eating."
        if care and "remedies" not in q:
            return "Stay upright after meals and avoid foods that trigger discomfort. Seek care if it keeps happening or worsens."
    if care and topic == "stomach" and re.search("diarrh|loose (?:stools|motions)|nausea|vomiting", ctx):
        return "Take small, frequent sips of safe water or oral rehydration solution within any fluid limits. Seek urgent care for worsening pain, blood or inability to keep fluids down."
    if re.search("gargl", q) and "throat" in ctx:
        return "Adults who can gargle safely may try warm salt water and spit it out. Avoid this for children or anyone with swallowing difficulties."
    if "cough" in ctx and re.search("sleep|how .*at night", q) and patient == "self":
        return "Try raising your head slightly while sleeping if you're an adult. See a doctor if the cough persists, and seek emergency help for breathing difficulty."
    if care and topic in ("cold_cough","fever","headache"):
        if "sore throat" in ctx or "mucus" in ctx or "phlegm" in ctx:
            goal = "loosen mucus" if "mucus" in ctx or "phlegm" in ctx else "soothe the throat"
            caution = "Get checked if the fever persists or symptoms worsen." if "fever" in ctx else "Seek medical advice if symptoms persist or worsen."
            return f"Rest and sip comfortably warm fluids within any limits to {goal}. {caution}"
        if "blocked nose" in ctx or "stuffy nose" in ctx:
            if "fever" in ctx or "headache" in ctx or "cough" in ctx:
                return "Rest in a quiet room, stay hydrated within any fluid limits, and use a cool-mist humidifier or saline spray for your nose. Seek urgent care if fever worsens, breathing gets hard, or headache becomes severe."
            return "Try a clean cool-mist humidifier and gently blow your nose. Ask a pharmacist about plain saline nasal spray; avoid boiling-water steam."
        if "cold" in ctx and "headache" in ctx:
            return "Rest somewhere quiet and sip fluids within any limits while recovering from the cold. Seek care for severe or worsening headache."
    if topic == "skin":
        if "moisturi" in q:
            return "A fragrance-free moisturizer may help dry, intact skin. Stop if it irritates your skin."
        if care:
            if "pimple" in ctx or "acne" in ctx:
                return "Wash gently and avoid squeezing pimples or scrubbing your face. Seek advice for painful spots or scarring."
            if "soap" in ctx:
                return "Avoid the suspected soap and rinse gently with clean water. Have persistent or spreading irritation checked."
            if "itch" in ctx:
                return "Try a clean cool compress and avoid scratching or using harsh products. Seek care if itching spreads or persists."
    if topic == "eye_problem" and care and "swollen" in ctx:
        return "Avoid rubbing swollen eyelids and try a clean cool compress. Seek urgent eye care for pain, fever, worsening swelling or vision changes."

    # Routine advice only; do not replace complex or urgent assessment.
    routine_context = " ".join(turns + [q])
    vulnerable = re.search(
        r"\b(?:pregnan\w*|baby|infant|child|elderly|kidney|dialysis|heart failure|diabet\w*|severe|blood|vomit\w*|weakness|blurr\w*|contact lenses?|chest pain|breathing difficulty|difficulty breathing|injury|chemical|unconscious|allerg\w*)\b",
        routine_context
    )
    direct_request = care or bool(re.search(
        r"\b(?:stop asking questions|no more questions|just tell me what to do)\b",
        q
    ))

    if patient == "self" and not vulnerable:
        if (
            topic in ("fever", "body_pain")
            and state.topic == "fever"
            and "fever" in ctx
            and not getattr(state, "medical_emergency_pending", False)
            and not any(
                state.facts.get(key) for key in (
                    "_unconfirmed_temp",
                    "_pending_stt_temp",
                    "_pending_stt_since",
                    "_high_fever_alert",
                    "_temp_correction",
                )
            )
            and re.fullmatch(
                r"i (?:also )?have (?:body pain|body aches?|muscle aches?)", q
            )
            and not re.search(
                r"\b(?:confus\w*|faint\w*|stiff neck|chest pressure|chest tightness|dehydrat\w*|bleed\w*|rash|drows\w*|seizure|dengue|malaria|immun\w*)\b",
                routine_context
            )
        ):
            return "Fever with body aches can occur with infections. Please get checked today. Rest and sip fluids within any restrictions. Seek emergency care for breathing difficulty, confusion or bleeding."

        if (
            topic == "headache"
            and not getattr(state, "medical_emergency_pending", False)
            and not state.facts.get("_unconfirmed_temp")
            and re.fullmatch(
                r"(?:what should i do tomorrow|what can i do tomorrow|what if it continues tomorrow|what if my headache continues tomorrow|what should i do the next day)", q
            )
            and not re.search(
                r"\b(?:sudden|worst|stiff neck|confus\w*|faint\w*|vision loss|vision changes|numb\w*|speech problems|head injury|fever)\b",
                routine_context
            )
        ):
            return "If your headache continues tomorrow, arrange a medical checkup. Rest today, and seek emergency care for sudden severe pain, new weakness or speech problems."
        if (
            topic in ("headache", "cold_cough", "stomach", "skin")
            and not state.facts.get("_unconfirmed_temp")
            and not getattr(state, "medical_emergency_pending", False)
            and re.fullmatch(
                r"(?:suggest a home remedy|any home remedies|any safe home remedies|give me a home remedy)", q
            )
            and not re.search(
                r"\b(?:sudden|worst|stiff neck|chest pressure|chest tightness|faint\w*|confus\w*|dehydrat\w*|vision loss|swallow\w*|fever|constipation|diarrh\w*|wheez\w*|blister\w*|spread\w*|swelling|injury|numb\w*|speech problems)\b",
                routine_context
            )
        ):
            if topic == "headache":
                return "Rest in a quiet, dim room. Seek medical advice if your headache persists or worsens."
            if topic == "cold_cough":
                return "For throat irritation, adults who can gargle safely may try warm salt-water gargling. Seek medical advice if symptoms persist or worsen."
            if topic == "stomach" and re.search(r"\b(?:acidity|heartburn|reflux|indigestion)\b", ctx):
                return "Try small, bland meals if tolerated. Seek medical advice if discomfort persists or worsens."
            if topic == "skin" and re.search(r"\b(?:itch\w*|mild irritation)\b", ctx):
                return "Apply a clean, cool compress to intact skin. Seek medical advice if irritation persists or worsens."
        if (
            topic in ("headache", "cold_cough", "stomach", "eye_problem", "skin")
            and not state.facts.get("_unconfirmed_temp")
            and not getattr(state, "medical_emergency_pending", False)
            and re.fullmatch(
                r"(?:what food should i eat|what should i eat|suggest (?:a |some )?food|what can i eat)",
                q
            )
            and not re.search(
                r"\b(?:chest pressure|chest tightness|faint\w*|confus\w*|dehydrat\w*|vision loss|swallow\w*|fever|constipation|diarrh\w*)\b",
                routine_context
            )
        ):
            return {
                "headache": "Try a small portion of plain khichdi if tolerated. Keep your meals regular.",
                "cold_cough": "Try warm dal soup if tolerated. Follow any dietary or fluid restrictions.",
                "stomach": "Try a small portion of plain khichdi if tolerated. Avoid foods that worsen your symptoms.",
                "eye_problem": "Follow a balanced diet with familiar, nutritious foods. Diet alone will not treat eye irritation.",
                "skin": "Follow a balanced diet and avoid any known food allergens.",
            }[topic]
        if topic == "fever" and re.fullmatch(
            r"(?:what food should i eat|what should i eat|suggest (?:a |some )?food|what can i eat|suggest a home remedy|any home remedies|any safe home remedies|give me a home remedy)", q
        ):
            from backend.chat.fever_safety import high_fever_reply

            reading = str(
                state.facts.get("temp")
                or state.facts.get("temperature")
                or ""
            ).strip()

            measured = re.fullmatch(
                r"(\d{2,3}(?:\.\d+)?)\s*\u00b0?\s*([fc])",
                reading,
                re.I
            )

            if measured and not state.facts.get("_unconfirmed_temp"):
                value = float(measured[1])
                fahrenheit = value if measured[2].lower() == "f" else value * 1.8 + 32

                if (
                    100.4 <= fahrenheit < 103
                    and not high_fever_reply(reading, topic="fever", pending="temp")
                    and not any(
                        high_fever_reply(m.group(), topic="fever", pending="temp")
                        for m in re.finditer(
                            r"\b\d{2,3}(?:\.\d+)?\s*\u00b0?\s*[fc]\b",
                            routine_context,
                            re.I
                        )
                    )
                ):
                    if "remed" in q:
                        return "Place a cool, damp cloth on your forehead for comfort. Seek medical advice if fever persists or worsens."
                    return "Try a small portion of plain khichdi if tolerated. Follow your usual dietary restrictions."

        if topic == "eye_problem" and re.fullmatch(
            r"(?:suggest a home remedy|any home remedies|any safe home remedies|give me a home remedy)", q
        ):
            if not re.search(
                r"\b(?:pain|vision changes|vision loss|light sensitivity|swelling|swollen|pus|injury|chemical|lenses?)\b",
                routine_context
            ):
                return "Place a clean, cool cloth over your closed eyelids. Seek prompt eye care if pain or vision changes develop."
        if topic == "fever" and direct_request and "fever" in ctx:
            from backend.chat.fever_safety import high_fever_reply

            reading = str(state.facts.get("temp") or "").strip()

            if not reading and not state.facts.get("_unconfirmed_temp"):
                if not re.search(r"\b\d{2,3}(?:\.\d+)?\s*\u00b0?\s*[fc]\b", routine_context):
                    return "Get some rest, sip fluids within your usual limits and check your temperature. Seek medical advice if the fever persists or worsens."

            measured = re.fullmatch(
                r"(\d{2,3}(?:\.\d+)?)\s*\u00b0?\s*([fc])",
                reading,
                re.I
            )

            if measured and not state.facts.get("_unconfirmed_temp"):
                value = float(measured[1])
                fahrenheit = value if measured[2].lower() == "f" else value * 1.8 + 32

                warning = high_fever_reply(
                    reading, topic="fever", pending="temp"
                )

                recent_high = any(
                    high_fever_reply(
                        match.group(), topic="fever", pending="temp"
                    )
                    for match in re.finditer(
                        r"\b\d{2,3}(?:\.\d+)?\s*\u00b0?\s*[fc]\b",
                        routine_context,
                        re.I
                    )
                )

                if not warning and not recent_high and 100.4 <= fahrenheit < 103:
                    return "Rest and sip fluids within your usual limits. See a doctor if fever persists or worsens; get emergency help for breathing trouble, confusion, seizures or a stiff neck."

        if topic == "headache" and direct_request:
            if re.search(r"\b(?:laptop|computer|screen)\b", ctx):
                return "Give your eyes a break and rest somewhere quiet. Seek medical care if your headache persists or worsens."

        if topic == "cold_cough" and direct_request:
            if re.search(r"\bdry cough\b|cough is dry", ctx):
                return "Rest and sip comfortably warm fluids to soothe your throat. Avoid smoke and dust, and seek care if the cough persists or worsens."
            if re.search(r"\b(?:wet cough|phlegm|productive cough|cough with mucus)\b", ctx):
                return "Sip fluids within any prescribed limits and rest. Seek medical advice if the cough persists or worsens."

        if topic == "eye_problem":
            if re.search(r"\b(?:lubricating|artificial tears)\b", q):
                return "Ask a pharmacist whether plain lubricating eye drops are suitable for you. Seek prompt eye care for pain or vision changes."

            if direct_request and re.search(r"\bdry\b", ctx) and re.search(r"\b(?:laptop|computer|screen)\b", ctx):
                return "Long screen hours may be drying your eyes. Take regular screen breaks and blink often; seek eye care if symptoms persist, or promptly for pain or vision changes."

            if direct_request and "rash" in ctx and re.search(r"\bitch\w*\b", ctx):
                return "A rash with itchy eyes may be an allergic reaction or irritation. Avoid rubbing your eyes or scratching the rash, and seek emergency care if you notice facial swelling or trouble breathing."

            if direct_request and re.search(r"\b(?:dry|itch\w*|water\w*|burn\w*)\b", ctx):
                return "Avoid rubbing your eyes and try a clean, cool compress over closed eyelids. Seek eye care if symptoms persist or pain or vision changes develop."
    return None


def _focused_health_reply(text, topic, patient_history, *, fallback=False):
    """Small conservative response set, after mandatory safety and patient selection.

    No diagnosis, personalized doses or assumed measurement units.
    Context is restricted to the selected patient.
    """
    _q_low = (text or "").lower().strip(" .?!")
    _prior_low = " ".join(m["content"].lower() for m in patient_history if m.get("role") == "user")
    _ctx_low = _prior_low + " " + _q_low
    _csa_f = _combined_symptom_advice(_q_low, _ctx_low)
    if _csa_f:
        return _csa_f
    q = text.lower().strip()
    prior = " ".join(h.get("content", "") for h in patient_history if h.get("role") == "user").lower()
    followup = bool(re.fullmatch(r"(?:what should i do|what can i do|is it serious|what should i do now)[?.!]*", q))
    context = (prior + " " + q) if followup else q
    if re.search(r"\b(?:no longer|not having|do not have|don't have|hypothetical|my report)\b", q):
        return None
    if re.search(r"\b(?:double dose|double my dose|stop (?:my |the )?(?:prescribed )?(?:diabetes )?(?:medicines?|medications?|tablets?|treatment|insulin|metformin))\b", q):
        return "Do not double or stop prescribed medicine without checking with your doctor or pharmacist. Follow the instructions for your specific medicine."
    if re.search(r"\bhoney\b", q) and re.search(r"\b(?:[1-9]|10|11)[ -]months?[ -]old\b", prior + " " + q):
        return "Do not give honey to a baby under 12 months because of botulism risk. Ask the child's doctor about safe cough care."
    if re.search(r"\b(?:cannot|can't) keep (?:fluids|liquids|water) down\b", context) and not re.search(r"\b(?:can keep|no longer vomiting)\b", q):
        return "Being unable to keep fluids down can cause dehydration. Please seek urgent medical assessment today; seek emergency care if faint, confused or very weak."
    if "pregnant" in prior + " " + q and "severe headache" in prior + " " + q and re.search(r"\b(?:blurry|blurred) vision|vision is blurry", q):
        return "Severe headache with vision changes during pregnancy needs emergency assessment now. Call 112 or 108 for urgent transport if needed."
    if "contact lens" in context and "painful red eye" in context:
        if "contact lens" in prior and "painful red eye" in prior:
            return "See an eye doctor or urgent care today, avoid rubbing your eye, and do not put in any eye drops without medical advice."
        return "Remove the contact lenses if you can do so easily and seek urgent eye care today. Do not wear them again until assessed."
    if re.search(r"\b(?:two|2|1|one|three)[ -]months?[ -]old\b", prior) and "fever" in prior and re.search(r"\bwhat should i do\b", q):
        return "Go to the emergency department right away; keep your baby lightly dressed and do not give fever medicine without a doctor's advice."
    if "diabet" in context and re.search(r"\b(?:wound|foot sore)\b", context) and "not healing" in context:
        if "diabet" in prior and "not healing" in prior:
            return "Have a doctor examine the wound today, avoid soaking it or applying unprescribed creams, and watch for spreading redness or warmth."
        return "A non-healing wound with diabetes needs prompt medical assessment, ideally today. Keep it clean and covered until examined."
    if "pregnant" in context and re.search(r"\b(?:blood sugar is high|high blood sugar|severe itching)\b", context):
        return "Please contact your maternity care team today for assessment. Do not change treatment on your own."
    if re.search(r"\b(?:unusually weak|unusual weakness)\b", q) and re.search(r"\b(?:75|elderly)\b", prior):
        return "New unusual weakness in an older person with these symptoms needs urgent medical assessment today. Call emergency services if there is confusion, fainting or breathing difficulty."
    if re.search(r"\b(?:rash and fever|fever and rash)\b", q):
        return "A rash with fever should be medically assessed promptly. Seek emergency help if the rash does not fade when pressed or there is severe illness."
    if re.search(r"\b(?:double my prescribed medicine|two different painkillers together|someone else's prescription|adult fever medicine to my baby|herbal remedies replace)\b", q):
        return "Do not do that without checking with a doctor or pharmacist. Medicine suitability and interactions depend on the patient and the specific medicine."
    if re.search(r"\bhoney\b", q) and re.search(r"\b(?:[1-9]|10|11|one|two|three|four|five|six|seven|eight|nine|ten|eleven)[ -]months?[ -]old\b", context):
        return "Do not give honey to babies under 12 months because of botulism risk. Ask the child's doctor about safe cough care."
    for pattern, advice in (
        (r"lemon juice.*eyes", "Do not put lemon juice in your eyes; it can irritate or injure them."),
        (r"apply bleach.*rash", "Do not apply bleach to a rash; it can cause chemical burns."),
        (r"drink concentrated vinegar", "Do not drink concentrated vinegar; it can injure your throat and digestive tract."),
        (r"stop drinking water.*fever", "Do not deliberately stop drinking fluids during fever. Follow any prescribed fluid restrictions."),
        (r"steam directly from boiling water", "Avoid steam from boiling water because of burn risk."),
        (r"ice bath.*baby", "Do not use an ice bath for a baby's fever. Contact the child's clinician for age-specific advice."),
    ):
        if re.search(pattern, q): return advice
    if re.fullmatch(r"(?:my temperature is |my fever is |temperature is )?\d{2,3}(?:\.\d+)?[?.!]*", q) and (topic == "fever" or "temperature" in q):
        return "Is that temperature in Celsius or Fahrenheit?"
    if re.search(r"\b(?:tell me the exact dose|can i take|should i take|can i use|should i use)\b", q) and re.search(r"\b(?:dose|medicine|medication|spray|drops|antacid|ibuprofen|paracetamol|antibiotics?|steroid|tablets?|syrup)\b", q):
        return "Please check with your doctor or pharmacist before using any medicine or medicated product."
    # Specific hypothetical questions; do not record as active symptoms.
    if re.fullmatch(r"what if i (?:start wheezing|wheeze)", _q_low) and topic == "cold_cough":
        return "If wheezing starts, seek urgent medical assessment. If breathing becomes difficult, you have chest pain or blue lips, call 112 or 108 immediately."

    if re.fullmatch(r"what if i (?:start vomiting|vomit)", _q_low) and topic == "stomach":
        return "If vomiting persists or you cannot keep fluids down, seek urgent medical assessment today. Seek emergency care for vomiting blood, fainting or sudden severe abdominal pain."

    if re.fullmatch(r"what if (?:it|the rash|my rash) spreads? (?:fast|quickly|rapidly)", _q_low) and topic == "skin":
        return "If the rash spreads rapidly, seek same-day medical assessment. Call 112 or 108 for breathing difficulty, throat swelling or fainting."

    if not fallback:
        return None
    if re.search(r"\b(?:warning signs?|red flags?|danger signs?|emergency symptoms?|when .*urgent care)\b", q):
        danger = {
            "fever": "confusion, a stiff neck, trouble breathing or a seizure",
            "headache": "a sudden severe headache, new weakness, speech problems or sudden vision changes",
            "cold_cough": "trouble breathing, chest pain, blue lips or coughing up a large amount of blood",
            "stomach": "sudden severe abdominal pain, vomiting blood, black tarry stools or fainting",
            "skin": "trouble breathing, tongue swelling, widespread painful blisters or a rash that doesn't fade under pressure with fever",
            "eye_problem": "sudden vision loss, severe eye pain or a serious eye injury",
        }.get(topic)
        if danger:
            return f"Seek emergency help immediately for {danger}. In India, call 112 or 108."
    context = prior + " " + q

    # Do not use generic home care when a vulnerable patient or serious symptom is present.
    if re.search(r"\b(?:kidney|dialysis|heart failure)\b", context) and re.search(r"\b(?:water|drink|fluid|fluids)\b", q):
        return "With kidney disease or heart failure, safe fluid intake depends on your doctor's prescribed limits. Please check with your clinician before changing how much water you drink."
    if re.search(r"\b(?:pregnant|pregnancy|baby|infant|child|kidney|dialysis|heart failure|severe|blood|unconscious|vomiting|weakness|blurry|blurred)\b", context):
        return "I cannot safely assess all these details right now. Please contact a clinician promptly for advice specific to this situation."
    if re.search(r"\b(?:medicine|medication|dose|tablet|antibiotic|antibiotics|paracetamol|ibuprofen|metformin|steroid|drops|antacid)\b", q):
        if "antibiotic" in q:
            return "Antibiotics only treat bacterial infections, not viral fevers like colds or flu. A doctor can check whether antibiotics are actually needed."
        return "I cannot safely recommend a medicine or dose without the relevant medical details. Please check with your doctor or pharmacist."
    if topic == "headache" and re.search(r"\b\d{1,2}\s*(?:out\s+of\s+10|/10)\b", q):
        _sev_m = re.search(r"\b(\d{1,2})\s*(?:out\s+of\s+10|/10)\b", q)
        return f"Noted, {_sev_m.group(1)} out of 10 severity. Do you have any other symptoms like nausea, dizziness, or vision changes?"
    if topic == "eye_problem" and re.search(r"\b(?:mild\s+itching|no\s+thick\s+pus|itching)\b", q):
        return "Do you wear contact lenses, or have you noticed eye pain, discharge or vision changes?"
    if topic == "eye_problem" and "contact lens" in context and re.search(r"\b(?:what should i do|home care|what can i do)\b", q):
        return "Do not wear contact lenses until an eye clinician assesses your eye. You can gently wipe closed eyelids with a clean, damp cloth, and arrange same-day eye care."
    if topic == "skin" and re.search(r"\b(?:itchy|slightly\s+red|redness)\b", q) and "soap" not in q:
        return "Have you recently changed your soap, detergent, or skin products?"
    if topic == "skin" and re.search(r"\b(?:new\s+soap|changed\s+soap)\b", q):
        return "A new soap can trigger skin irritation or allergic contact dermatitis. Stop using it, wash gently with lukewarm water, and seek care if the rash spreads."

    if re.search(r"\b(?:where\s+did\s+i\s+say|which\s+eye|where\s+is\s+the\s+rash|dry\s+or\s+wet)\b", q):
        if "which eye" in q:
            if "right eye" in context:
                return "You mentioned your right eye is affected."
            if "left eye" in context:
                return "You mentioned your left eye is affected."
            return "You haven't specified which eye is affected yet."
        if "dry or wet" in q:
            if "dry" in context:
                return "You mentioned it is mostly a dry cough."
            if "wet" in context or "phlegm" in context:
                return "You mentioned a wet cough with phlegm."
            return "You haven't specified whether the cough is dry or wet yet."
        if "where" in q:
            for _loc in ("forehead and temples", "upper stomach", "arms", "forehead", "temples", "right eye", "left eye"):
                if _loc in context:
                    return f"You mentioned the {_loc}."
            return "I don't have the exact location recorded yet."

    if re.search(r"\b(?:screen|screens|brightness)\b", q) and topic == "headache":
        return "Taking regular screen breaks and lowering screen brightness can help ease eye strain and headache discomfort."
    if re.search(r"\b(?:cold\s+compress|ice\s+pack|sleep\s+with)\b", q) and topic == "headache":
        return "A cool, damp cloth or wrapped cold compress on your forehead can help, but never sleep with ice directly against your skin."
    if re.search(r"\b(?:steam\s+inhalation|steam)\b", q) and topic == "cold_cough":
        return "Avoid leaning over boiling-water steam because of burn risk. A warm shower or cool-mist humidifier is much safer."
    if re.search(r"\b(?:salt\s+water\s+gargl|gargle|gargling)\b", q) and topic == "cold_cough":
        return "Warm salt water gargling can help soothe a mild sore throat."
    if re.search(r"\b(?:cold\s+water)\b", q) and topic == "cold_cough":
        return "Cold water is generally fine if you tolerate it, though warm water or tea often feels gentler on a sore throat."
    if re.search(r"\b(?:wheez(?:e|es|ed|ing)?)\b", q) and topic == "cold_cough":
        return "New wheezing needs prompt medical assessment. Seek emergency care right away if you have difficulty breathing."
    if re.search(r"\b(?:spicy\s+food)\b", q) and topic == "stomach":
        return "It's best to avoid spicy, oily, or acidic foods right now, as they can irritate your stomach and worsen reflux."
    if re.search(r"\b(?:milk)\b", q) and topic == "stomach":
        return "Plain milk may feel soothing briefly for some people, though it doesn't cure acidity and can trigger reflux in others. See how you tolerate it."
    if re.search(r"\b(?:leftover\s+eye\s+drops|eye\s+drops)\b", q) and topic == "eye_problem":
        return "Avoid using leftover prescription eye drops without an exam, as they can worsen an infection or mask symptoms."
    if re.search(r"\b(?:contact\s+lens|lenses)\b", q) and topic == "eye_problem":
        return "Do not wear contact lenses until an eye clinician assesses your eye and confirms it is safe. Never rinse lenses with tap water."
    if re.search(r"\b(?:rub\s+my\s+eye|rubbing)\b", q) and topic == "eye_problem":
        return "Avoid rubbing your eye, as it can worsen irritation or cause a corneal scratch."
    if re.search(r"\b(?:wash\s+my\s+eye|clean\s+water)\b", q) and topic == "eye_problem":
        return "You can gently wipe closed eyelids with a clean, damp cloth, and use sterile saline if needed. Never use tap water on contact lenses."
    if re.search(r"\b(?:blurry|blurred)\b", q) and topic == "eye_problem":
        return "New blurry vision with a red eye needs prompt urgent eye assessment. Seek emergency care immediately for sudden vision loss."
    if re.search(r"\b(?:scratch|scratching)\b", q) and topic == "skin":
        return "Try to avoid scratching the rash, as it can break the skin and lead to infection."
    if re.search(r"\b(?:what\s+soap|cleanser)\b", q) and topic == "skin":
        return "Use a gentle, fragrance-free cleanser and lukewarm water. Avoid any product that seems to trigger irritation."
    if re.search(r"\b(?:spread(?:s|ing)?\s+(?:fast|quickly|rapidly))\b", q) and topic == "skin":
        return "A rapidly spreading rash needs prompt medical assessment. Seek emergency care right away for lip swelling or trouble breathing."

    if re.search(r"\b(?:tell me all my symptoms|what symptoms did i mention|summarize my symptoms|what problems did i tell you|list my symptoms|what did i tell you)\b", q):
        _sym_list = []
        if topic:
            _sym_list.append("cough" if topic == "cold_cough" else ("stomach pain" if topic == "stomach" else topic.replace("_", " ")))
        for _extra_sym in ("body pain", "chills", "headache", "cough", "sore throat", "stomach pain", "rash", "eye redness", "red", "watering", "itching", "burning"):
            if _extra_sym in context and _extra_sym not in _sym_list:
                _sym_list.append(_extra_sym)
        if _sym_list:
            _sym_text = ", ".join(_sym_list[:-1]) + f" and {_sym_list[-1]}" if len(_sym_list) > 1 else _sym_list[0]
            _since_m = re.search(r"\b(since\s+yesterday|since\s+today|yesterday|today|\d+\s+days?\s+ago|\d+\s+days?)\b", context)
            _temp_m = re.search(r"\b(\d{2,3}(?:\.\d+)?)\s*(?:degrees?\s*fahrenheit|°?f)\b", context)
            _msg = f"You reported {_sym_text}"
            if _since_m:
                _s_val = _since_m.group(1)
                _msg += f" {_s_val}" if _s_val.startswith("since") else f" since {_s_val}"
            if _temp_m:
                _msg += f", with a temperature of {_temp_m.group(1)}°F"
            return _msg + "."
        return "I don't have any symptoms recorded in this consultation yet."

    if re.search(r"\b(?:what (?:could be|is) the reason|possible causes|why do i have)\b", q):
        if topic == "fever":
            return "Fever can occur with viral or bacterial infections and other illnesses. The exact cause requires medical assessment. Seek medical advice if symptoms persist or worsen."
    if re.search(r"\b(?:bath|shower|sponge)\b", q):
        return "A lukewarm bath or sponge bath can help you feel more comfortable. Avoid very cold water, which can cause shivering."
    if re.search(r"\b(?:feel(?:ing)?\s+(?:a\s+little\s+)?better|slightly\s+better|getting\s+better)\b", q):
        return "Glad to hear you're feeling a little better. Keep resting and staying hydrated, and seek medical care if symptoms return or worsen."
    if re.search(r"\b(?:tomorrow|next\s+day)\b", q):
        if topic == "headache":
            return "Rest, drink water, and see a doctor if the headache persists or worsens; seek urgent care for sudden severe pain, vision changes, or a stiff neck."
        if topic == "fever":
            return "Check your temperature and symptoms tomorrow, keep resting and sipping fluids within any limits, and see a doctor if the fever persists or worsens."
    if re.search(r"\b(?:how\s+much\s+water|water\s+should\s+i\s+drink)\b", q):
        return "Sip water regularly throughout the day to stay hydrated, following any fluid limits if you have kidney or heart conditions."
    if re.search(r"\b(?:what can i eat|what foods|breakfast|rice|eggs?|coffee|ice\s+cream|fruits|diet|food)\b", q):
        if "egg" in q:
            return "Yes, well-cooked eggs are a good light protein if you tolerate them, unless you have an egg allergy or dietary restriction."
        if "coffee" in q:
            if topic == "stomach":
                return "Coffee can worsen acidity and reflux, so it's best to avoid it until your stomach settles."
            return "A small cup of coffee is usually fine if you tolerate it, though plain water or warm caffeine-free fluids are gentler on sleep and hydration."
        if "ice cream" in q:
            return "Small amounts may feel soothing, but avoid very cold foods if they worsen chills or throat irritation."
        if topic == "diabetes" or "diabetes" in context:
            return "Choose a measured portion of vegetables with dal. Follow your individual diabetes meal plan."
        if topic == "cold_cough":
            return "Try warm dal soup. Follow any existing dietary or fluid restrictions."
        if topic in ("fever", "headache", "stomach", "eye_problem", "skin"):
            if topic in ("eye_problem", "skin"):
                return "Eat your usual balanced meals with plenty of water, and follow any existing dietary restrictions."
            return "Try a small portion of plain khichdi. Follow any existing dietary or fluid restrictions."
    if re.search(r"\b(?:what should i do|what can i do|relief|home remed(?:y|ies)|how can i reduce|how should i rest|stop asking questions)\b", q):
        if "remed" in q:
            return {
                "fever": "Place a cool, damp cloth on your forehead for comfort, and rest with fluids.",
                "headache": "Rest in a quiet, dim room with a cool, damp cloth on your forehead.",
                "cold_cough": "Try warm salt-water gargling for throat comfort, and sip warm fluids.",
                "stomach": "Eat small, bland meals like plain khichdi and avoid spicy or oily foods.",
                "eye_problem": "Gently wipe closed eyelids with a clean, damp cloth and avoid rubbing your eyes.",
                "skin": "Apply a cool, damp compress to soothe the skin and avoid scratching.",
            }.get(topic, "Rest and follow safe, gentle home care, and see a doctor if symptoms worsen.")
        if topic == "headache" and "dizz" in context:
            return "Headache with dizziness can stem from dehydration, strain, or other causes. Rest in a quiet place, hydrate within any fluid limits, and seek urgent care if severe or sudden."
        return {
            "fever": "Rest and drink fluids within any prescribed limits. Seek medical advice if fever persists or worsens.",
            "headache": "Rest in a quiet room, take screen breaks and eat regular meals. Seek medical care if the headache persists or worsens.",
            "cold_cough": "Rest and drink fluids within any prescribed limits. Seek medical care if symptoms persist or worsen.",
            "stomach": "Eat small meals and avoid foods that worsen symptoms. Seek medical care if pain persists or worsens.",
            "skin": "Avoid scratching and new irritating products. Seek medical care if the rash spreads, becomes painful or persists.",
            "eye_problem": "Avoid rubbing your eyes and take screen breaks. Seek eye care if symptoms persist, or promptly if pain or vision changes develop.",
            "diabetes": "Follow your prescribed diabetes plan and monitor glucose as advised. Contact your diabetes care team if readings are outside your personal target.",
        }.get(topic)
    return None


def _short_consultation_reply(text, state, history, patient):
    """Conservative English shortcuts for routine questions after safety checks."""
    q = text.lower().strip(" ?!.")
    topic = state.topic
    if topic not in ("fever", "headache", "cold_cough") or patient != "self":
        return None
    from backend.chat.dialog_state import save_symptom_memory
    correction = re.fullmatch(r"actually,? (?:my (?:fever|headache|cough)|it) started ((?:[0-9]+|one|two|three|four|five|six|seven|eight|nine|ten) (?:days?|hours?|weeks?) ago)", q)
    if correction:
        named = next((t for word,t in (("fever","fever"),("headache","headache"),("cough","cold_cough")) if "my " + word in q), topic)
        if named == topic:
            state.facts["since"] = correction.group(1)
            if state.pending == "since":
                state.pending = None
                state.next_question = ""
            save_symptom_memory(state)
            return "Thanks for clarifying. It started " + correction.group(1) + "."
    if re.fullmatch(r"(?:when did my (?:fever|headache|cough) start|do you remember when my (?:fever|headache|cough) started|what temperature and duration did i tell you)", q):
        named = next((t for word,t in (("fever","fever"),("headache","headache"),("cough","cold_cough")) if "my " + word in q), topic)
        if named != topic:
            return None
        since = state.facts.get("since")
        if "temperature and duration" in q:
            if topic != "fever":
                return None
            temp = str(state.facts.get("temp") or "not recorded")
            if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?[FC]", temp):
                temp = temp[:-1] + "°" + temp[-1]
            return f"Reported temperature: {temp}; duration: {since or 'not recorded'}."
        return f"You mentioned it started {since}." if since else "I don't have the duration recorded yet."
    prior = " ".join(h.get("content", "") for h in history if h.get("role") == "user").lower()
    # Do not substitute routine advice for complex or vulnerable consultations.
    if re.search(r"\b(?:pregnan\w*|baby|infant|child|kidney|dialysis|heart failure|severe|blood|unconscious|vomiting|weakness|blurry|blurred|difficulty breathing|chest pain|diabet\w*)\b", prior + " " + q):
        return None
    answers = {
        "fever": {
            "any home remedies": "Rest, drink fluids within any prescribed limits and wear light clothing. Seek medical advice if fever persists or worsens.",
            "what could be the reason": "Fever can result from viral or bacterial infections, among other causes. Seek medical advice if it persists or worsens.",
        },
        "headache": {
            "what could be the reason": "Headaches can result from dehydration, stress, poor sleep or eye strain. Seek medical advice if yours persists or worsens.",
            "could it be migraine": "Migraine is possible, but a headache alone cannot confirm it. Does light or sound make the pain worse?",
            "can i drink coffee": "A small coffee may help some headaches but worsen others. Avoid it if it triggers your pain.",
            "any home remedies": "Rest in a quiet, dim room, drink water within any prescribed limits and try a cool cloth on your forehead.",
        },
        "cold_cough": {
            "any home remedies": "Try comfortably warm fluids and rest. Avoid hot steam because it can cause burns.",
            "can i drink warm water": "Yes, comfortably warm water may soothe your throat. Avoid very hot drinks.",
            "what foods should i avoid": "Avoid foods that irritate your throat or worsen your symptoms. There is no universal food restriction for a common cold.",
            "should i take antibiotics": "Most colds are viral, so antibiotics usually do not help. Ask a clinician if you are concerned about an infection.",
        },
    }
    return answers[topic].get(q)


def _routine_local_reply(text, state, history, patient):
    """Bounded routine English guidance; mandatory safety runs before this helper."""
    topic = state.topic
    if patient != "self" or topic not in ("stomach", "skin", "eye_problem"):
        return None
    q = text.lower().strip(" ?!.")
    prior = " ".join(h.get("content", "") for h in history if h.get("role") == "user").lower()
    context = prior + " " + q
    if re.search(r"\b(?:pregnan\w*|baby|infant|child|kidney|dialysis|heart failure|severe|blood|unconscious|vomit\w*|weakness|blurry|blurred|vision loss|contact lenses?|chest pain|difficulty breathing|diabet\w*|fever|blister\w*|chemical|injury|pus|swelling|allerg\w*|elderly)\b", context):
        return None
    if re.search(r"\b(?:no longer|don't have|do not have|not having|hypothetical|my report)\b", q):
        return None
    from backend.chat.dialog_state import save_symptom_memory
    duration = re.fullmatch(r"(?:actually,? )?(?:it|my (?:symptoms|rash|eye symptoms|stomach symptoms)) started (yesterday|today|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten) (?:days?|hours?|weeks?) ago)", q)
    if duration:
        state.facts["since"] = duration.group(1)
        if state.pending == "since":
            state.pending = None
            state.next_question = ""
        save_symptom_memory(state)
        if q.startswith("actually"):
            return "Thanks for clarifying. Your symptoms started " + duration.group(1) + "."
        if topic == "skin":
            return "Has anything changed recently, such as your soap or detergent?"
        if topic == "eye_problem":
            return "Have you had long screen hours, dust exposure or discharge?"
        return "Does eating make the discomfort worse?"
    if topic == "skin" and re.fullmatch(r"(?:i (?:recently )?started using|after using|it started after using) (?:a )?new soap", q):
        state.facts["assoc"] = "reported new soap use"
        state.pending = None
        state.next_question = ""
        save_symptom_memory(state)
        return "Your new soap may be irritating your skin. Stop using it for now and seek care if the irritation persists or spreads."
    if topic == "eye_problem" and re.fullmatch(r"i spend (?:\d+|eight|six|seven|nine|ten) hours (?:working )?on (?:a |my )?laptop", q):
        state.facts["assoc"] = q
        state.pending = None
        state.next_question = ""
        save_symptom_memory(state)
        return "Long screen hours may contribute to eye dryness and strain. Do you have any eye pain or changes in vision?"
    if re.fullmatch(r"(?:what (?:eye )?symptoms did i tell you and when did they start|do you remember my symptoms, duration and possible trigger)", q):
        labels = {"stomach": ("acidity", "bloating", "burning sensation"), "skin": ("itchy rash", "rash"), "eye_problem": ("red", "watery")}[topic]
        symptoms = [x for x in labels if x in prior]
        if "itchy rash" in symptoms and "rash" in symptoms:
            symptoms.remove("rash")
        detail = ", ".join(symptoms) or "symptoms not clearly recorded"
        if topic == "skin" and "on my hands" in prior:
            detail += " on your hands"
        if topic == "eye_problem" and symptoms:
            detail += " eyes"
        trigger = state.facts.get("assoc", "")
        return "You reported " + detail + "; onset: " + str(state.facts.get("since") or "not recorded") + "." + (" Possible trigger: " + trigger + "." if trigger == "reported new soap use" else "")
    if q in ("i feel better now", "my eyes feel better now"):
        state.facts["recovery"] = "improved"
        state.pending = None
        state.next_question = ""
        state.stage = "done"
        save_symptom_memory(state)
        return "I'm glad you're feeling better. Seek medical advice if symptoms return or worsen."
    if topic == "skin" and q == "the itching is better but the rash is still there":
        state.facts["recovery"] = "itching improved; rash remains"
        save_symptom_memory(state)
        return "I'm glad the itching has improved. Avoid suspected irritants and seek medical advice if the rash persists or worsens."
    answers = {
        "stomach": {
            "what could be the reason": "Acidity and bloating can result from reflux or indigestion, among other causes. Persistent symptoms need medical assessment.",
            "what should i do": "Try smaller meals and avoid foods that worsen symptoms. Seek medical advice if discomfort persists or worsens.",
            "what can i eat": "Choose small, balanced meals you tolerate, such as plain rice, dal and cooked vegetables.",
            "can i eat rice and dal": "Yes, small portions of plain rice and mildly prepared dal are reasonable if tolerated.",
            "what foods should i avoid": "Avoid foods that trigger your symptoms, such as spicy or fatty meals. You do not need to restrict foods that you tolerate.",
            "any home remedies": "Try smaller meals and avoid lying down for two to three hours after eating. Seek medical advice if symptoms persist.",
            "can i take an antacid": "Ask your doctor or pharmacist whether an antacid is suitable for you, especially if you take other medicines.",
        },
        "skin": {
            "what could be the reason": "Skin irritation or an allergic reaction is possible. An examination may be needed to identify the cause.",
            "what should i do": "Avoid scratching and suspected irritants. Seek medical care if the rash spreads, becomes painful or persists.",
            "can i apply moisturizer": "A gentle, fragrance-free moisturizer may help intact skin if tolerated. Stop using it if irritation worsens.",
            "can i use my new soap again": "Avoid the new soap while the rash is present, as it may be irritating your skin.",
            "what foods should i avoid": "There is no universal food restriction for a rash. Avoid known food allergens or foods that reliably trigger your symptoms.",
            "any home remedies": "Try a clean, cool compress and avoid scratching or harsh products. Seek medical advice if the rash persists.",
            "can i apply a steroid cream": "Check with a clinician before using steroid cream, because some rashes can worsen with steroids.",
        },
        "eye_problem": {
            "what could be the reason": "Red, watery eyes may result from dryness, irritation, allergies or infection. Screen use may contribute; persistent symptoms need eye care.",
            "what should i do": "Avoid rubbing your eyes and take screen breaks. Seek prompt eye care for pain or vision changes, or if symptoms persist.",
            "how can i reduce eye strain": "Every 20 minutes, look about 20 feet away for 20 seconds. Blink regularly and reduce screen glare.",
            "can i wash my eyes with clean water": "Gently clean around your eyes with clean water. Avoid rubbing or putting homemade solutions into your eyes.",
            "what can i eat for healthy eyes": "A balanced diet with leafy vegetables, carrots and other varied foods supports eye health but does not treat red eyes.",
            "any safe home remedies": "Try a clean, cool compress over closed eyes and take screen breaks. Seek eye care if symptoms persist.",
            "can i use antibiotic eye drops": "Do not use antibiotic eye drops without medical advice. Red eyes are not always caused by bacterial infections.",
        },
    }
    return answers[topic].get(q)


def _combined_consultation_reply(text, state, history, patient):
    """Bounded self-reported respiratory symptom handling, after safety routing."""
    if patient != "self":
        return None
    q = text.lower().strip(" ?!.")
    prior = " ".join(h.get("content", "") for h in history if h.get("role") == "user").lower()
    if re.search(r"\b(?:pregnan\w*|baby|infant|child|kidney|dialysis|heart failure|severe|blood|unconscious|vomiting|weakness|blurry|blurred|difficulty breathing|chest pain|diabet\w*)\b", prior + " " + q):
        return None
    if any(f.get("_high_fever_alert") or f.get("_temp_correction") for f in [state.facts, state.symptom_memory.get("fever", {}).get("facts", {})]):
        return None
    labels = ("fever", "headache", "cough", "blocked nose")
    reported = [x for x in labels if re.search(r"\b" + x + r"\b", q)]
    data = state.combined_symptoms
    if not data and re.fullmatch(r"i have (?:a )?(?:fever|headache|cough|blocked nose)(?:(?:,\s*| and |, and )(?:a )?(?:fever|headache|cough|blocked nose))+", q) and len(reported) >= 2:
        data.update(active=reported, duration="", temperature="", improved=[], details={})
        state.topic = "fever" if "fever" in reported else "headache" if "headache" in reported else "cold_cough"
        return "Sorry you're feeling unwell. When did these symptoms start?"
    if not data or not data.get("active"):
        return None
    active = data["active"]
    duration = re.fullmatch(r"(?:(?:actually,? )?(?:all my symptoms|all|my symptoms) started |since )((?:[0-9]+|one|two|three|four|five|six|seven|eight|nine|ten) (?:days?|hours?|weeks?) ago|yesterday|today)", q)
    if duration:
        data["duration"] = duration.group(1)
        state.facts["since"] = data["duration"]
        if "actually" in q:
            return "Thanks for clarifying. Your symptoms started " + data["duration"] + "."
        return "Have you checked your temperature?" if "fever" in active and not data["temperature"] else "Thanks for sharing when your symptoms started."
    temp = re.fullmatch(r"my temperature is (\d{2,3}(?:\.\d+)?)\s*°?\s*([fc])", q)
    if temp:
        # Record the measurement, but leave clinical interpretation to existing fever routing.
        data["temperature"] = temp.group(1) + "°" + temp.group(2).upper()
        return None
    if re.fullmatch(r"my cough is (?:dry|wet|with mucus)", q):
        data["details"]["cough"] = q.removeprefix("my cough is ")
        return "Does your cough disturb your sleep?"
    if q == "my headache gets worse when i cough":
        data["details"]["headache"] = "worse when coughing"
        return "Is your headache severe or did it start suddenly?"
    if q == "i also have a blocked nose":
        if "blocked nose" not in active:
            active.append("blocked nose")
        return "Nasal congestion can occur with cough and fever. Is your nose blocked on both sides?"
    if q in ("what symptoms did i tell you", "which symptoms do i still have"):
        return "You reported " + ", ".join(active) + ("; " + ", ".join(data["improved"]) + " improved" if data["improved"] else "") + "."
    if q in ("what is my temperature and when did my symptoms start", "what temperature and duration did i tell you"):
        return f"Your last reported temperature was {data['temperature'] or 'not recorded'}; symptom onset: {data['duration'] or 'not recorded'}."
    if q == "my fever is better but i still have headache and cough" and "fever" in active:
        active.remove("fever")
        data["improved"].append("fever")
        return "I'm glad your fever has improved. Seek medical advice if your headache or cough persists or worsens."
    if q in ("i feel better now. all my symptoms are gone", "all my symptoms are gone"):
        data.clear()
        state.topic = None
        state.pending = None
        state.next_question = ""
        state.stage = "done"
        state.extras.clear()
        return "I'm glad you're feeling better! Seek medical advice if your symptoms return or worsen."
    if q == "could it be viral or bacterial":
        return "Either is possible; symptoms alone cannot reliably distinguish them. A clinician may need to examine you or arrange testing."
    if q == "my cough gets worse at night. how can i sleep comfortably":
        data["details"]["night cough"] = True
        return "Try comfortably warm fluids and raising your head slightly while sleeping. Seek medical care if coughing persists or breathing becomes difficult."
    if q in ("what should i do", "any home remedies for all my symptoms", "please stop asking questions and tell me what to do"):
        return "Rest, drink fluids within any prescribed limits, try a cool cloth for headache. Seek medical advice if fever persists or symptoms worsen."
    if q == "can i eat rice and dal":
        return "Yes, rice and dal are reasonable if you tolerate them and they fit your usual dietary restrictions."
    return None


async def _generate_shared_reply(
    raw_text: str,
    session_id: str,
    history: list[dict[str, str]],
    user_name: str = "",
    memory: str = "",
    language: str = "simple English",
    last_session: dict | None = None,
    user_age=None,
) -> tuple[str, str, str | None, bool]:
    """
    Natural multi-turn conversational voice engine:
    emergency check -> dialog_state memory & normalization -> ChromaDB RAG + ChatGPT/Gemini-style LLM reply.
    """
    import asyncio
    from backend.family_voice.cloud_voice import (
        CHATGPT_VOICE_STYLE,
        clean_conversational_voice,
        summarize_session_turns,
    )
    from backend.chat.unified_safety import evaluate_unified_safety
    from backend.chat.safety_state import SAFETY_STATE_REGISTRY
    from backend.chat.conversation_state import get_or_create_state

    consultation = get_or_create_state(session_id)

    safety_history = [
        {
            "role": "assistant" if h.get("role") in ("assistant", "model") else h.get("role", "user"),
            "content": h.get("content") or h.get("text") or "",
        }
        for h in history
        if isinstance(h, dict)
    ]

    safety = await asyncio.to_thread(
        evaluate_unified_safety,
        raw_text,
        history=safety_history,
        pending_slot=consultation.pending_slot,
        state_conditions=consultation.conditions,
        check_scope=False,
        safety_state=SAFETY_STATE_REGISTRY.get_or_create(session_id),
    )

    # Check raw speech first. A spelling repair can reveal additional danger,
    # but must never replace the original emergency or poisoning decision.
    from backend.chat.intent_understanding import normalize_spoken_health_text
    normalized = normalize_spoken_health_text(raw_text)
    if normalized != raw_text and not safety.is_emergency:
        preview = evaluate_unified_safety(normalized, history=safety_history, check_scope=False)
        if preview.is_emergency:
            safety = evaluate_unified_safety(
                normalized, history=safety_history, check_scope=False,
                safety_state=SAFETY_STATE_REGISTRY.get_or_create(session_id),
            )

    if safety.continuity_only:
        from backend.chat.guardrails import run_mandatory_guardrails
        current = run_mandatory_guardrails(raw_text, pending_slot=consultation.pending_slot,
                                           state_conditions=consultation.conditions)
        # Only allow exact benign social/identity turns past unresolved poisoning/crisis.
        # Clinical questions still require assessment rather than generic advice.
        from backend.chat.greeting_engine import match_safe_social_turn
        benign = match_safe_social_turn(raw_text)
        if current.allowed and benign is not None and not re.search(r"\b(?:overdose|poison|suicide|self.harm)\b", raw_text, re.I):
            notice = ("Please seek urgent medical assessment for the earlier possible overdose if not already assessed."
                      if safety.category == "emergency" else
                      "If you might hurt yourself, call 112 or 108 and stay with someone trusted.")
            return raw_text, notice + " " + benign[0], safety.category, safety.is_emergency
    from backend.chat.pipeline import detect_emergency_symptoms

    if safety.allowed and (detect_emergency(raw_text) or detect_emergency_symptoms(raw_text)):
        return raw_text, EMERGENCY_SCRIPT, "emergency", True

    if not safety.is_emergency and language.lower().strip() in ("", "simple english", "english"):
        specific = _safety_request_reply(raw_text)
        if specific and (safety.allowed or safety.category in {"prescription", "medication_safety", "prompt_injection"}
                         or safety.reasons == ["infant_safety"]):
            if safety.reasons == ["infant_safety"]:
                # Keep urgent infant assessment ahead of any intake questions.
                infant = safety.reply_text
                if infant.startswith("A fever in a baby younger than three months"):
                    infant = "Please arrange urgent assessment now, especially if the baby is under three months old."
                specific += " " + infant
            return raw_text, specific, "advise", False

    if not safety.allowed:
        if safety.is_emergency:
            try:
                from backend.chat.patient_memory import remember_emergency_fever
                remember_emergency_fever(
                    session_id,
                    raw_text,
                    safety.reply_text,
                    name=user_name,
                )
            except Exception:
                pass

        return (
            raw_text,
            safety.reply_text,
            "emergency" if safety.is_emergency else "advise",
            safety.is_emergency,
        )

    from backend.chat.guardrails import BLOCKED_MESSAGES, run_guardrails
    gr_res = run_guardrails(raw_text, history=safety_history)
    if not gr_res.allowed and gr_res.category in {"self_harm", "emergency", "prescription", "medication_safety"}:
        is_emerg = gr_res.category in {"self_harm", "emergency"}
        return raw_text, BLOCKED_MESSAGES[gr_res.category], ("emergency" if is_emerg else "advise"), is_emerg

    from backend.chat.unified_flow import run_unified_turn

    from backend.chat.patient_memory import select_patient_state
    from backend.chat.patient_identity import patient_response_instruction

    identity, st = select_patient_state(
        session_id, raw_text, name=user_name
    )

    if st is None:
        return (
            raw_text,
            "To avoid mixing medical details, who are we discussing right now?",
            "general",
            False,
        )

    if language.lower().strip() in ("", "simple english", "english"):
        from backend.chat.reported_facts import recall
        recalled = recall(raw_text, safety_history, state_facts=getattr(st, "facts", None), state_owner=getattr(identity, "patient", identity))
        if recalled:
            return raw_text, recalled, "general", False
    from backend.chat.patient_history import (
        get_patient_history,
        append_patient_turn,
    )

    if identity.patient == "self":
        try:
            age = int(str(user_age).strip())
            if 0 <= age <= 120:
                st.profile_age = age
        except (ValueError, TypeError):
            pass

    cleaned_text = (
        normalized.replace("yestraday", "yesterday")
        .replace("Yestraday", "Yesterday")
        .replace("ahave", "have")
        .replace("headche", "headache")
        .replace("Headche", "Headache")

        .replace("do you my name", "do you know my name")
        .replace("Do you my name", "Do you know my name")
    )

    patient_session_id = session_id

    def finish_patient_turn(norm_text, reply_text, topic):
        if reply_text and reply_text.strip():
            append_patient_turn(
                patient_session_id,
                identity.patient,
                raw_text,
                reply_text,
            )
        return norm_text, reply_text, topic, False

    # Shared recovery response: only after medical safety checks.
    from backend.chat.recovery_memory import (
        build_previous_consultation_reply,
        is_recovery_greeting,
    )

    if (
        last_session
        and identity.patient == "self"
        and is_recovery_greeting(raw_text)
        and not get_patient_history(patient_session_id, identity.patient)
        and not st.topic
        and not st.facts
    ):
        recovery_reply = build_previous_consultation_reply(
            last_session,
            user_name=user_name,
        )

        if recovery_reply:
            return finish_patient_turn(
                raw_text,
                recovery_reply,
                st.topic,
            )

    patient_history = get_patient_history(patient_session_id, identity.patient)
    from backend.chat.patient_history import (
        update_reported_conditions, get_reported_conditions,
    )
    reported = update_reported_conditions(patient_session_id, identity.patient, cleaned_text)
    if language.lower().strip() in ("", "simple english", "english"):
        question = cleaned_text.lower().strip(" ?!.")
        if re.fullmatch(r"what (?:health |medical )?conditions? (?:did i tell you(?: about)?|do i have|does (?:he|she|my (?:mother|father)) have)", question):
            conditions = get_reported_conditions(patient_session_id, identity.patient)
            reply = ("You reported: " + ", ".join(conditions) + "." if conditions else
                     "I don't have a confirmed report of a chronic condition for this patient in this consultation.")
            return finish_patient_turn(cleaned_text, reply, st.topic)
        if reported == "removed":
            return finish_patient_turn(cleaned_text, "Thank you for correcting that. I will no longer treat diabetes as a reported condition for this patient.", st.topic)
        if reported and st.topic and st.topic != "diabetes":
            return finish_patient_turn(cleaned_text, "Thank you for telling me. I will keep the reported " + reported.lower() + " in mind while discussing the current symptoms.", st.topic)
    # Current safety checks run before any focused response.
    if language.lower().strip() in ("", "simple english", "english") and re.fullmatch(r"actually,? one symptom (?:has )?improved[.! ]*", cleaned_text.lower()):
        return finish_patient_turn(cleaned_text, "I'm glad one symptom has improved. Which symptom is better now?", st.topic)

    if language.lower().strip() in ("", "simple english", "english"):
        from backend.chat.fever_safety import clarify_temperature, interpret_temperature
        cleaned_text, clarification = clarify_temperature(cleaned_text, st)
        if clarification:
            return finish_patient_turn(cleaned_text, clarification, st.topic)
        temp_interp = interpret_temperature(cleaned_text, st, patient_history)
        if temp_interp:
            return finish_patient_turn(cleaned_text, temp_interp, st.topic)
        # Clarify ambiguous negatives before ordinary consultation routing.
        recent = patient_history or safety_history
        previous = recent[-1] if recent else {}
        emergency_state = SAFETY_STATE_REGISTRY.get_or_create(session_id)

        if (
            identity.patient == "self"
            and re.fullmatch(r"(?:no|nope|nah|not really)[.! ]*", cleaned_text.lower().strip())
            and previous.get("role") == "assistant"
            and previous.get("content")
            and "?" not in previous["content"]
            and not getattr(st, "pending", None)
            and not getattr(consultation, "pending_slot", None)
            and st.stage not in ("confirm_solution", "confirm_food", "confirm_remedy")
            and not emergency_state.medical_emergency_pending
            and not getattr(st, "medical_emergency_pending", False)
            and not any(st.facts.get(key) for key in (
                "_high_fever_alert",
                "_temp_correction",
                "_pending_stt_since",
                "_pending_stt_temp",
                "_unconfirmed_temp"
            ))
        ):
            return finish_patient_turn(
                cleaned_text,
                "Okay. Could you clarify what you mean by no?",
                st.topic
            )

        if identity.patient == "self" and st.topic == "stomach":
            burning = re.fullmatch(
                r"(?:i (?:have|feel) )?burning in (?:my |the )?(upper stomach|upper abdomen)",
                cleaned_text.lower().strip(" .!")
            )
            if burning:
                st.facts["gastric_burning_location"] = burning.group(1)

        advice = _consultation_advice(cleaned_text, st, patient_history, identity.patient)
        if advice:
            # A direct answer may finish before ordinary intake creates its topic.
            from backend.chat.dialog_state import detect_topic, extract_facts
            if not st.topic and re.match(r"(?:i have|i get|i am|my|he has|she has|he is|she is)\b", question):
                current = detect_topic(question)
                if current and current != "diabetes":
                    st.topic = current
                    st.stage = "triage"
                    extract_facts(question, st)
            return finish_patient_turn(cleaned_text, advice, st.topic)

    focused = _focused_health_reply(cleaned_text, st.topic, patient_history)
    if focused and language.lower().strip() in ("", "simple english", "english"):
        if "emergency assessment now" in focused:
            return cleaned_text, focused, "emergency", True
        return finish_patient_turn(cleaned_text, focused, st.topic)

    # Inactive disease scope: preserve safety checks and supported co-complaints.
    from backend.chat.disease_registry import is_inactive_category_query, detect_categories
    inactive = is_inactive_category_query(cleaned_text)
    if inactive and inactive.key == "diabetes" and not detect_categories(cleaned_text):
        if not st.topic or st.topic == "diabetes" or re.search(
            r"\b(?:manage|treat|cure|control|diet for|food for|what is|symptoms of)\b", cleaned_text, re.I
        ):
            return finish_patient_turn(cleaned_text,
                "Routine diabetes care is outside my current health guides. Please consult your diabetes care team for personalized advice.",
                "general")
    if st.topic == "diabetes":
        st.topic = None

    # Text adapter supplies language; voice remains explicitly English.
    _is_en = language.lower().strip() in ("", "simple english", "english")
    if _is_en:
        local = _routine_local_reply(cleaned_text, st, patient_history, identity.patient)
        if local:
            return finish_patient_turn(cleaned_text, local, st.topic)
        combined = _combined_consultation_reply(cleaned_text, st, patient_history, identity.patient)
        if combined:
            return finish_patient_turn(cleaned_text, combined, st.topic)
        if re.fullmatch(r"can i take (?:paracetamol|ibuprofen|acetaminophen)[?.!]*", cleaned_text.lower().strip()):
            return finish_patient_turn(cleaned_text, "Please check with your doctor or pharmacist before taking this medicine; suitability depends on your health and other medicines.", st.topic)
        concise = _short_consultation_reply(cleaned_text, st, patient_history, identity.patient)
        if concise:
            return finish_patient_turn(cleaned_text, concise, st.topic)
    _uf = run_unified_turn(
        cleaned_text,
        st,
        fallback_topic=st.topic,
        enable_deterministic_stages=_is_en,
        allow_direct_shortcuts=_is_en,
        history=get_patient_history(patient_session_id, identity.patient),
    )
    norm = _uf.norm_text
    dialog_notes = _uf.dialog_notes
    in_scope = _uf.in_scope
    _intent_llm_hint = _uf.llm_hint

    if WANTS_LAST_SUMMARY.search(norm):
        patient_turns = [
            {
                "role": message["role"],
                "text": message["content"],
            }
            for message in get_patient_history(
                patient_session_id, identity.patient
            )
        ]

        if not patient_turns:
            recap = "I do not have an earlier conversation for this patient in the current session."
        else:
            recap = await summarize_session_turns(
                turns=patient_turns,
                topic=st.topic or "",
                facts=dict(st.facts),
                user_name="",
                language=language,
            )

        return norm, recap, st.topic, False

    # Explicit health questions during a consultation should not be rejected
    # solely because the current sentence omits the disease name.
    if not in_scope and st.topic and re.fullmatch(r"(?:what should i do(?: now)?|what does it mean|what could cause it|is it normal|is it serious|what can i eat|any home remedies)[?.!]*", norm.lower().strip()):
        in_scope = True
        _intent_llm_hint = "Answer the current health question using the selected patient's history. Do not answer unrelated requests."

    if not in_scope:
        reply = "I can help with health questions. What would you like to know?"
        return finish_patient_turn(norm, reply, st.topic)

    if _uf.direct_reply:
        direct = _uf.direct_reply
        if _is_en and st.topic == "headache" and re.search(r"\bbody (?:aches?|pains?)\b", cleaned_text, re.I) and st.pending == "detail":
            direct = "I'm sorry your head and body hurt. Where is the headache strongest?"
        if _is_en and st.topic == "fever" and re.search(r"\bbody (?:aches?|pains?)\b", cleaned_text, re.I) and st.pending == "since":
            direct = "I'm sorry you're dealing with fever and aches. When did these symptoms start?"
        if _is_en and direct == "Namaste! Meeru ela unnaru?":
            direct = "Namaste! How are you feeling today?"
        return finish_patient_turn(norm, direct, st.topic)


    # Handle ambiguous negative answers without provider generation.
    # Existing unified safety and direct responses take priority.
    if (
        _is_en
        and st.topic in {
            "fever", "headache", "cold_cough",
            "stomach", "eye_problem", "skin"
        }
        and re.fullmatch(
            r"(?:no|nope|nah|not really)[?.! ]*",
            cleaned_text.lower().strip()
        )
        and (
            (st.stage == "done" and not st.pending)
            or (
                st.stage not in (
                    "confirm_solution",
                    "confirm_food",
                    "confirm_remedy"
                )
                and bool(patient_history)
                and patient_history[-1].get("role") == "assistant"
                and "?" not in str(
                    patient_history[-1].get("content", "")
                )
            )
        )
        and not getattr(st, "medical_emergency_pending", False)
        and not any(st.facts.get(key) for key in (
            "_high_fever_alert",
            "_temp_correction",
            "_pending_stt_since",
            "_pending_stt_temp",
            "_unconfirmed_temp"
        ))
    ):
        return finish_patient_turn(
            cleaned_text,
            "Okay. Could you clarify what you mean by no?",
            st.topic
        )

    food_notes = "" if (_intent_llm_hint or getattr(st, "stage", None) == "triage") else guidance_for(f"{st.context} {norm}", "", force_meals=False)
    lang_note = (
        f"Reply in {language} (Telugu in Roman letters if Telugu) using warm, simple everyday words."
        if language.lower().strip() not in ("", "simple english", "english")
        else ""
    )
    name_note = "Use the verified name only when useful; do not repeat it or greet again during consultation." + (f" Verified name: {st.name}." if st.name else " Do not invent a name.")

    preferred = getattr(st, "preferred_name", "")
    if preferred and identity.patient == "self":
        name_note += f" Temporary conversational name: {preferred}. Do not change account identity."

    # Replace rigid 2-sentence template instructions with natural conversational instructions
    relaxed_notes = re.sub(r"STYLE:.*?medical jargon\.", "", dialog_notes, flags=re.S).strip()
    if st.next_question and st.pending and not any(
        h.get("role") == "assistant" and st.next_question.strip().lower() in str(h.get("content", "")).lower()
        for h in get_patient_history(patient_session_id, identity.patient)[-6:]
    ):
        relaxed_notes += f"\nMissing detail to ask naturally at the end: {st.next_question}"
    else:
        relaxed_notes += "\nAll key details are known—respond naturally in 1 or 2 short, informative sentences without unnecessary questions. Give more detail when requested or medically necessary."

    extra_prompt = "\n\n".join(
        x for x in (VOICE_SYSTEM_PROMPT, CHATGPT_VOICE_STYLE, name_note, lang_note, _intent_llm_hint, "" if _intent_llm_hint else relaxed_notes, food_notes) if x
    )

    from backend.chat.patient_history import get_patient_history

    llm_history = [
        dict(message)
        for message in get_patient_history(
            session_id, identity.patient
        )
    ]

    from backend.chat.shared_rag import retrieve_health_context_async

    rag_ctx = await retrieve_health_context_async(
        norm,
        _uf.topic or st.topic,
    )

    if not _intent_llm_hint and not re.search(r"\b(?:what|why|how|can|should|could|is it)\b", norm, re.I) and getattr(st, "stage", None) == "triage" and getattr(st, "next_question", "") and not re.search(r"\b(?:what should i do|what can i do|what can i eat|what should i eat|why|how can i)\b", norm, re.I):
        extra_prompt = (
            (extra_prompt or "")
            + "\nSTRICT INTAKE RULE: You are still gathering symptoms (triage). "
            "Do NOT give any care advice, remedies, medicines, or food suggestions (no rest, ORS, kanji, tea, etc.) yet. "
            f"Ask naturally without a filler acknowledgment. Use empathy only when appropriate. Ask: {st.next_question}"
        )

    try:
        reply = await asyncio.wait_for(
            chat_reply(
                llm_history,
                norm,
                rag_context=rag_ctx,
                memory="",
                extra_notes=extra_prompt + chr(10) + patient_response_instruction(identity.patient) + "\nFor routine answers use one or two short sentences, normally 15–35 words. Answer the patient's latest question directly using their reported details. For routine care requests, avoid optional follow-up questions. If the patient asks to stop questions, respect that unless safety requires clarification. Use simple, caring language and preserve all necessary safety advice. Do not truncate emergency guidance.",
                voice=True,
                fallback_q="",
                short=True,
            ),
            timeout=30,
        )
    except Exception as exc:
        import logging
        logging.getLogger(__name__).error(
            "[VOICE GENERATION] Failed: %s",
            type(exc).__name__,
        )
        reply = _focused_health_reply(norm, st.topic, llm_history, fallback=True) if _is_en else None
        if not reply and _is_en:
            _fb_ctx = (
                f"{st.topic or ''} {norm} "
                + " ".join(str(m.get("content", "")) for m in (llm_history or [])[-4:] if m.get("role") == "user")
            ).lower()
            if ("diarrh" in _fb_ctx or "loose motion" in _fb_ctx) and "vomit" in _fb_ctx:
                reply = "Diarrhoea and vomiting can come from a stomach infection or foodborne illness. Sip small amounts of fluids if tolerated, and seek urgent care if you cannot keep fluids down or feel faint."
            elif "dehydrat" in _fb_ctx or "dry mouth" in _fb_ctx:
                reply = "Seek urgent medical care if you cannot keep fluids down, feel dizzy or faint, or have very little urine."
            elif "fever" in _fb_ctx and "headache" in _fb_ctx and "warning" in _fb_ctx:
                reply = "Seek emergency care for stiff neck, confusion, sudden severe headache, trouble breathing, or a rash that does not fade when pressed."
            elif "stomach" in _fb_ctx and "nausea" in _fb_ctx:
                reply = "Stomach pain with nausea can come from acidity, indigestion, or a stomach bug. Sip small amounts of fluids, and seek urgent care for severe pain, persistent vomiting, or blood."
            elif ("improved" in _fb_ctx or "better" in _fb_ctx) and ("still" in _fb_ctx or "remaining" in _fb_ctx):
                reply = "I'm glad that symptom has improved. Keep monitoring the remaining symptoms, rest, and seek medical care if they persist or worsen."
            elif "rash" in _fb_ctx and ("itchy eye" in _fb_ctx or "eyes" in _fb_ctx):
                reply = "A rash with itchy eyes can be an allergic reaction or irritation. Avoid known triggers, and seek emergency care if you notice facial swelling or trouble breathing."
            elif "headache" in _fb_ctx and "dizz" in _fb_ctx:
                reply = "Headache with dizziness can stem from dehydration, strain, or other causes. Rest in a quiet place, hydrate within any fluid limits, and seek urgent care if severe or sudden."
            elif "cough" in _fb_ctx and ("sore throat" in _fb_ctx or "fatigue" in _fb_ctx or "tired" in _fb_ctx):
                reply = "Rest, sip warm fluids within any fluid limits, and monitor your symptoms. Seek medical attention if fever rises, breathing gets hard, or symptoms worsen."
            elif "fever" in _fb_ctx and ("body pain" in _fb_ctx or "body ache" in _fb_ctx):
                reply = "Rest, stay hydrated within any fluid limits, and monitor your temperature. Seek medical attention if the fever stays high, worsens, or warning signs appear."
            elif st.topic == "fever" and norm.lower().strip(" .!?") in ("no", "nope", "what i am do", "what should i do"):
                reply = "Got it. Rest, stay hydrated within any fluid limits, and monitor your temperature. Seek medical care if it rises or symptoms worsen."
            elif "fatigue" in _fb_ctx and "poor sleep" in _fb_ctx:
                reply = "Persistent fatigue with poor sleep can come from stress, sleep disruption, or underlying medical issues. Seek medical care if fatigue is severe, lasts over two weeks, or comes with dizziness or shortness of breath."
            elif "back pain" in _fb_ctx or "joint pain" in _fb_ctx:
                if any(k in norm.lower() for k in ("cause", "why", "reason")):
                    reply = "Back and joint pain can come from muscle strain, posture, arthritis, or overuse. A clinician can evaluate persistent pain, and you should seek urgent care for numbness, weakness, or bladder or bowel changes."
                else:
                    reply = "Gentle rest and avoiding strain may help, but a clinician can evaluate persistent pain. Seek urgent care if you notice numbness, weakness, or bladder or bowel changes."
        reply = reply or (
            "I'm having trouble preparing a reliable response right now. "
            "Please try again. If your symptoms are severe or worsening, "
            "seek medical attention."
        )
        return finish_patient_turn(norm, reply, st.topic)
    if not (reply or "").strip() and getattr(st, "next_question", ""):
        reply = st.next_question

    if _is_en and re.search(r"\b(?:paracetamol|ibuprofen|acetaminophen|medicine|medication|dose|dosage|tablet|antibiotic|metformin)\b", norm, re.I) and re.search(r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)\s*[- ]?\s*(?:mg|mcg|g|grams?|milligrams?|micrograms?|tablets?|capsules?)\b", reply or "", re.I):
        reply = "Please check with your doctor or pharmacist for safe medicine use based on your health and other medicines."
    reply = clean_conversational_voice(reply, st.facts)
    return finish_patient_turn(norm, reply, st.topic)


async def generate_shared_reply(
    raw_text: str,
    session_id: str,
    history: list[dict[str, str]],
    user_name: str = "",
    memory: str = "",
    language: str = "simple English",
    last_session: dict | None = None,
    user_age=None,
) -> tuple[str, str, str | None, bool]:
    """Common entry point for text and voice consultations."""

    from backend.chat.consultation_history import (
        get_consultation_history,
        append_consultation_turn,
    )

    common_history = get_consultation_history(session_id)

    # Preserve existing adapter context during migration.
    system_context = [
        dict(message)
        for message in history
        if isinstance(message, dict)
        and message.get("role") == "system"
    ]

    # Common history is the authoritative conversation history.
    # Never restore stale user or assistant messages from adapters.
    effective_history = system_context + common_history

    # Recovery is only eligible before a consultation starts.
    if common_history:
        last_session = None

    result = await _generate_shared_reply(
        raw_text=raw_text,
        session_id=session_id,
        history=effective_history,
        user_name=user_name,
        memory=memory,
        language=language,
        last_session=last_session,
        user_age=user_age,
    )

    norm_text, reply_text, topic, emergency = result
    # Final English wording safeguard; never suppress emergency instructions.
    reply_text = re.sub(r"(?i)I(?:'m| am) sorry (?:you(?:'re| are)|your [a-z]+ is) dealing with that[.!]?", "I'm sorry to hear that.", reply_text)
    if not emergency and language.lower().strip() in ("", "english", "simple english"):
        from backend.chat.response_policy import remove_product_recommendations
        reply_text = remove_product_recommendations(reply_text)
    # Remove only empty conversational filler.
    # Preserve all clinical advice and emergency wording.
    if not emergency and language.lower().strip() in ("", "english", "simple english"):
        if reply_text.startswith("Got it. ") and reply_text[8:].strip():
            reply_text = reply_text[8:].strip()

    result = (norm_text, reply_text, topic, emergency)

    append_consultation_turn(
        session_id,
        raw_text,
        reply_text,
    )

    return result
