"""Conservative recall of explicit user reports; never infer diagnoses."""
import re

REL = r'mother|father|sister|brother|grandmother|grandfather|wife|husband|son|daughter|child'
SYM = r'fever|headache|back pain|body pain|joint pain|cough|sore throat|blocked nose|stomach pain|nausea|vomiting|diarrhoea|diarrhea|rash|itchy eyes|red eyes|dizziness|fatigue|poor sleep|bloating|diabetes'

def collect(history):
    from backend.chat.intent_understanding import normalize_spoken_health_text
    records = {}; active = 'self'
    for item in history:
        if item.get('role') != 'user': continue
        q = normalize_spoken_health_text(item.get('content','')).lower().replace(chr(8217), "'").strip(' .!')
        if '?' in q or re.match(r'^(what|who|when|how|can|should|could|do|is|are|if|suppose|imagine)\b', q): continue
        # Split only at explicit new patient subjects; never assign a second
        # person's symptoms to the first person.
        clauses = re.split(r'(?:[,;.]\s*|\s+(?:and|but)\s+)(?=(?:my (?:'+REL+r')\b|i\s+(?:have|had|feel|am|do not|don\'t)\b))', q)
        for q in clauses:
            q = re.sub(r'^actually,?\s+', '', q)
            m = re.match(r'my ('+REL+r')\b',q)
            if m: active=m.group(1)
            elif re.match(r'i (?:have|feel|am|had|do not|don\'t)\b|my (?:temperature|symptoms|fever|headache|cough)\b',q): active='self'
            # Unresolved mixed ownership is not evidence.
            if re.search(r'\bmy (?:'+REL+r')\b', q[m.end():] if m else q): continue
            r=records.setdefault(active, {'symptoms':[], 'improved':[], 'resolved':[]})
            for match in re.finditer(r'\b('+SYM+r')\b',q):
                symptom=match.group(); before=q[:match.start()]; after=q[match.end():]
                negated = re.search(r'\b(?:no|not|no longer|does not have|do not have|doesn\'t have|don\'t have)\s*$',before)
                resolved = re.match(r'\s+(?:is |has |feels )?(?:completely gone|gone|resolved|disappeared)\b',after)
                improved = re.match(r'\s+(?:is |has |feels )?(?:better|improved)\b',after)
                if negated or resolved:
                    for key in ('symptoms','improved'):
                        if symptom in r[key]: r[key].remove(symptom)
                    if symptom not in r['resolved']: r['resolved'].append(symptom)
                elif improved:
                    if symptom in r['symptoms'] and symptom not in r['improved']: r['improved'].append(symptom)
                elif re.search(r'\b(?:have|has|only|also|had)\b',before) and (re.search(r'\bonly\s*$',before) or not re.search(r'\b(?:no|not|never|don\'t|doesn\'t)\b',before)):
                    if symptom not in r['symptoms']: r['symptoms'].append(symptom)
                    for key in ('improved','resolved'):
                        if symptom in r[key]: r[key].remove(symptom)
            for key, pattern in [('age',r'\b(\d{1,3}) years old\b'),('temperature',r'\b(\d{2,3}(?:\.\d+)?\s*°?\s*(?:fahrenheit|celsius|[fc]))\b'),('duration',r'\b(?:started|since|for|began)\s+(yesterday|today|this morning|(?:\d+|one|two|three|four|five|six|seven) (?:days?|hours?|weeks?)(?: ago)?)'),('trigger',r'\b(new soap|contact lenses)\b')]:
                m=re.search(pattern,q)
                if m: r[key]=m.group(1)
            if re.search(r'\b(?:completely better|all (?:symptoms )?(?:are )?gone)\b',q):
                r['resolved'].extend(x for x in r['symptoms'] if x != 'diabetes' and x not in r['resolved'])
                r['symptoms']=[x for x in r['symptoms'] if x == 'diabetes']; r['improved']=[]
    return records,active

def recall(text,history):
    q=text.lower().strip(' ?!.'); records,active=collect(history)
    if not re.match(r'^(what|who|when|how|which|do you remember|tell me)\b',q): return None
    m=re.search(r'\bmy ('+REL+r')\b',q); target=m.group(1) if m else active
    if not m and ('my own' in q or re.search(r'\b(?:my symptoms|my temperature|my fever|do i still have|what did i report)\b', q)): target='self'
    r=records.get(target,{}); symptoms=r.get('symptoms',[]); label='you' if target=='self' else 'your '+target
    if re.fullmatch(r'who has ('+SYM+r')',q):
        matches=[('you' if k=='self' else 'your '+k) for k,v in records.items() if q[8:] in v['symptoms']]
        _disp = ['yourself' if x == 'you' else x for x in matches]
        return 'This was mentioned for '+', '.join(_disp)+'.' if matches else 'I do not have that recorded.'
    if q=='what symptoms does each have': return '; '.join(('You' if k=='self' else 'Your '+k)+': '+', '.join(v['symptoms']) for k,v in records.items() if v['symptoms']) or 'No symptoms recorded.'
    if re.search(r'\b(?:age|how old|temperature|when did|how long|trigger|medicine is)\b',q) and (m or re.search(r'\b(?:he|she|his|her)\b',q) or 'trigger' in q):
        key=next((k for k,pat in [('age','age|how old'),('temperature','temperature'),('duration','when did|how long'),('trigger','trigger'),('medicine','medicine')] if re.search(pat,q)),None)
        return f'Reported {key} for {label}: '+str(r[key])+'.' if key in r else f'I do not have a reported {key} for {label}.'
    if "symptom" in q and "temperature" in q and "fever" in symptoms and re.search(r"tell|report|mention|remember", q):
        details = [", ".join(symptoms)]
        if r.get("duration"):
            details.append("onset " + r["duration"])
        if r.get("temperature"):
            details.append("temperature " + r["temperature"].upper())
        return "You reported " + ", ".join(details) + "."
    if re.search(r'what (?:did i (?:say|report|tell you)|do you remember)|what is my own symptom|which symptoms|what symptoms|tell me (?:my |his |her )?symptoms|which symptom did i mention|what symptom did i mention|what medical condition|which symptom remains|what symptom remains|what symptoms do i still have|how is she doing|how is he doing',q):
        if 'remains' in q or 'still have' in q: symptoms=list(symptoms)
        if 'how is she doing' in q or 'how is he doing' in q:
            if not symptoms and r.get('resolved'): return f'You reported that {label} felt better.'
        if 'medical condition' in q: symptoms=[x for x in symptoms if x=='diabetes']
        if 'eyes' in q and r.get('trigger'): symptoms = symptoms + [r['trigger']]
        _items = ', '.join(x + (' (improved, not confirmed resolved)' if x in r.get('improved',[]) else '') for x in symptoms)
        if not symptoms:
            return f'I do not have matching active symptoms recorded for {label}.'
        if label == 'you':
            return f'You mentioned {_items}.'
        return f'For {label}, you mentioned {_items}.'
    return None


def contextual_reply(text, history):
    q = text.lower().strip(" ?!.")
    records, active = collect(history)
    r = records.get(active, {})
    symptoms = r.get('symptoms', [])
    if not symptoms: return None
    if re.fullmatch(r"actually,? one symptom (?:has )?improved", q):
        return "I'm glad one symptom has improved. Which symptom is better now?"
    if active != 'self':
        if re.fullmatch(r"(?:he|she) (?:is|feels) completely better(?: now)?", q):
            return "I'm glad your " + active + " is feeling better. Seek medical advice if symptoms return or worsen."
        if re.fullmatch(r"(?:his|her) (?:"+SYM+r") is better", q):
            return "I'm glad that symptom has improved. Are the other symptoms still present?"
        if re.fullmatch(r"(?:he|she) is \d{1,3} years old", q):
            return "Thank you for sharing your " + active + "'s age. When did the symptoms start?"
    return None
