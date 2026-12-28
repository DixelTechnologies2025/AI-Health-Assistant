// CarePulse meal plan drafts for internal testing.
// Clinical review and dietary safety checks required before patient use.

export const MEAL_SLOTS = [
  [
    "early_morning",
    "7:00 AM",
    "Early morning",
    "Hydration"
  ],
  [
    "breakfast",
    "8:30 AM",
    "Breakfast",
    "Breakfast"
  ],
  [
    "mid_morning",
    "11:00 AM",
    "Mid-morning",
    "Snacks"
  ],
  [
    "lunch",
    "1:00 PM",
    "Lunch",
    "Lunch"
  ],
  [
    "snack",
    "4:00 PM",
    "Evening snack",
    "Snacks"
  ],
  [
    "dinner",
    "7:30 PM",
    "Dinner",
    "Dinner"
  ],
  [
    "bedtime",
    "9:30 PM",
    "Before sleep",
    "Hydration"
  ]
];

export const MEAL_PLANS = {
  "fever": [
    "Warm water or tulsi tea",
    "Soft idli or oats",
    "Banana or seasonal fruit",
    "Soft rice, dal and bottle gourd curry",
    "Vegetable soup",
    "Soft khichdi or pulagam",
    "Water or milk if tolerated"
  ],
  "headache": [
    "Water or mild ginger tea",
    "Idli, soft pongal or vegetable oats",
    "Banana, apple or coconut water",
    "Rice, palakura pappu and bottle gourd curry",
    "Ragi java, roasted chana or moong dal soup",
    "Pulagam, curd rice or chapati with dal",
    "Water or warm milk if tolerated"
  ],
  "eye": [
    "Water and a few soaked almonds",
    "Pesarattu or idli with curry leaf chutney",
    "Papaya, orange or guava",
    "Rice, leafy greens dal and carrot poriyal",
    "Roasted peanuts or boiled sweet corn",
    "Roti or rice with munagaku curry and curd",
    "Water or unsweetened milk if tolerated"
  ],
  "cough_cold": [
    "Warm water or tulsi ginger tea",
    "Warm idli or soft pongal with mild pepper and jeera",
    "Water, orange or guava",
    "Soft rice, mild miriyala rasam, pappu and cooked vegetables",
    "Warm vegetable, drumstick or chicken soup",
    "Pulagam or soft roti with dal",
    "Warm water or turmeric milk if tolerated"
  ],
  "gastric": [
    "Plain water or mild jeera water",
    "Soft idli or plain pongal with little chutney",
    "Banana or thin buttermilk if tolerated",
    "Soft rice, moong dal, bottle gourd or ridge gourd curry and curd if tolerated",
    "Coconut water or lightly cooked poha",
    "Curd rice if tolerated or soft khichdi",
    "Plain water as needed"
  ],
  "skin": [
    "Plain water or warm water",
    "Idli or ragi java with mild coriander chutney",
    "Guava, apple or pear",
    "Rice, moong dal, bottle gourd or ridge gourd curry and leafy greens",
    "Tender coconut water or boiled sweet corn",
    "Jowar roti or soft rice with mild vegetable curry and curd if tolerated",
    "Plain water or milk if tolerated"
  ]
};

export const FEVER_MEAL_PLANS = {
  "99-100.3": [
    "Water or tulsi ginger tea",
    "Idli with mild sambar",
    "Seasonal fruit or coconut water",
    "Rice, pappu charu and bottle gourd curry",
    "Vegetable soup",
    "Pulagam or chapati with dal",
    "Water or milk if tolerated"
  ],
  "100.4-101.9": [
    "Warm water or tulsi tea",
    "Soft idli or oats",
    "Mosambi fruit or banana",
    "Soft rice with dal or mild rasam",
    "Moong dal soup",
    "Soft khichdi or idli",
    "Water or milk if tolerated"
  ],
  "102-102.9": [
    "Water in small sips",
    "Ragi java or soft idli",
    "Water or ORS if needed",
    "Rice kanji or soft khichdi",
    "Light vegetable or dal soup",
    "Kanji or soft rice with dal",
    "Fluids in small sips as tolerated"
  ],
  "unknown": [
    "Warm water or tulsi tea",
    "Soft idli or oats",
    "Banana or seasonal fruit",
    "Soft rice, dal and bottle gourd curry",
    "Vegetable soup",
    "Soft khichdi or pulagam",
    "Water or milk if tolerated"
  ]
};

export const MEAL_PLAN_NOTES = {
  "fever": "Choose food according to appetite and symptoms. Food does not lower fever reliably. A temperature of 99-100.3 F is not necessarily fever.",
  "headache": "Eat regularly and avoid individual headache triggers.",
  "eye": "These foods support general nutrition and eye health, but do not treat eye disease.",
  "cough_cold": "Choose comfortably warm foods. Avoid foods that irritate your throat.",
  "gastric": "This sample is for mild acidity or indigestion. Diarrhea, constipation and vomiting need different guidance.",
  "skin": "Exclude known or suspected allergens. Check every ingredient and possible cross-contact."
};
