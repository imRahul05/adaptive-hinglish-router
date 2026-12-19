# Label spec: Adaptive Hinglish Router (v1)

Every item is ONE short utterance a person might say to a voice assistant or customer-support bot in India
(as it would come out of speech-to-text). Exactly one label:

## english
Only English words. Allowed inside: proper nouns (people, places, brands, apps: Ramesh, Pune, Paytm, Zomato, IRCTC)
and Indian dish/garment names used in Indian English (chai, biryani, dosa, kurta, saree).
Indian-English phrasing is still english ("please do the needful", "prepone my meeting").
Script: Latin only.

## hindi
Only Hindi words, in Devanagari OR romanized Latin (e.g. "mujhe kal dilli jaana hai").
Allowed inside: proper nouns, and at most ONE of these fully naturalised loanwords:
phone, mobile, train, bus, ticket, doctor, bank, school, station, hospital, TV, police, petrol, car, office.
Anything more English than that is hinglish.

## hinglish
Code-mixed: Hindi grammar/words AND at least one English word that is not a proper noun and not the single
allowed loanword above (e.g. "mera order cancel kar do", "kal ka meeting reschedule karna hai",
"I am already late yaar, jaldi aao"). Can be Latin, Devanagari (मेरा ऑर्डर कैंसल कर दो) or mixed script
(मेरा order कब आएगा).

## Style rules for writing items
- Natural, varied, realistic. Mix lengths: about 20% very short (1-4 words), 60% medium (5-12), 20% long (13-25).
- About half should look like raw ASR output: lowercase, no punctuation. Some casual spelling variants for
  romanized Hindi (kya/kyaa, nahi/nahin/nhi, hai/h, mujhe/muje) and a few realistic typos.
- Spread across domains: banking/UPI, food delivery, rides & travel, train/flight booking, telecom/recharge,
  health/pharmacy, shopping/returns, weather, small talk, education/exams, government services
  (Aadhaar, ration, PAN), home services, music/entertainment, complaints/support, reminders/family,
  agriculture/mandi prices, jobs.
- No two items may be identical or differ only in one name/number. Do not reuse the same opening 3 words
  more than 3 times in your file. No offensive content, no real phone numbers, no real personal data.
- Every item must clearly satisfy its label under the rules above. If unsure, drop it.
