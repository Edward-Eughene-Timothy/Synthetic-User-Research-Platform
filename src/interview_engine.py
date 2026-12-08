import random


def generate_answer(question: str, persona: dict) -> dict:
    """Return a structured English interview response tailored to the persona's profile."""
    behavior = persona.get("behavior", "").lower()
    pain = persona.get("primary_pain_point", "high costs").lower()
    occ = persona.get("occupation", "user")
    budget = persona.get("budget", "Medium")
    device = persona.get("device", "Mobile")
    q_lower = question.lower()

    if any(k in q_lower for k in ["price", "pay", "subscription", "cost", "₹", "$", "fee", "discount"]):
        if behavior == "price conscious":
            answer = f"Honestly, {pain} is my biggest hurdle. As a {occ} on a {budget.lower()} budget, I would only use this if there is a generous free tier or student discount."
            sentiment, adoption = "Skeptical", random.randint(35, 60)
        elif behavior == "technology focused":
            answer = "If the automation saves me hours every week, paying a monthly subscription is completely fine."
            sentiment, adoption = "Positive", random.randint(75, 95)
        else:
            answer = "I prefer pay-as-you-go or clear upfront pricing without surprise lock-ins."
            sentiment, adoption = "Neutral", random.randint(55, 78)
    elif any(k in q_lower for k in ["feature", "expect", "problem", "frustration", "dislike", "missing"]):
        if behavior == "price conscious":
            answer = f"I expect zero hidden charges and instant deals to solve my {pain}."
            sentiment, adoption = "Neutral", random.randint(50, 75)
        elif behavior == "technology focused":
            answer = f"I expect fast AI personalization, shortcuts, and seamless sync on my {device} to fix {pain}."
            sentiment, adoption = "Positive", random.randint(78, 96)
        elif behavior == "value focused":
            answer = f"It needs to prove clear reliability and save effort around {pain} from day one."
            sentiment, adoption = "Positive", random.randint(65, 88)
        else:
            answer = f"A clean, 2-click workflow without clutter so I don't deal with {pain}."
            sentiment, adoption = "Positive", random.randint(68, 90)
    elif any(k in q_lower for k in ["hello", "hi", "who are you", "introduce", "yourself"]):
        answer = f"Hi! I'm {persona.get('name')}, a {persona.get('age')}-year-old {occ} from {persona.get('city')}. Right now my main frustration is {pain}."
        sentiment, adoption = "Positive", random.randint(65, 85)
    elif any(k in q_lower for k in ["recommend", "friend", "switch", "competitor", "alternative"]):
        if behavior == "value focused":
            answer = f"I would only switch from my current setup if this proves better ROI and eliminates {pain}."
            sentiment, adoption = "Neutral", random.randint(60, 82)
        else:
            answer = f"If it genuinely solves {pain} on {device}, I'd definitely recommend it to others."
            sentiment, adoption = "Positive", random.randint(70, 92)
    else:
        answer = f"As a {occ} ({behavior}), I'd adopt this if it directly addresses {pain} without adding extra friction."
        sentiment, adoption = random.choice(["Positive", "Neutral"]), random.randint(55, 85)

    return {
        "question": question,
        "answer": answer,
        "sentiment": sentiment,
        "adoption_score": adoption,
    }


def conduct_full_interview(questions: list[str], persona: dict, memory=None) -> list[dict]:
    transcript = []
    for q in questions:
        turn = generate_answer(q, persona)
        transcript.append(turn)
        if memory is not None:
            memory.add_memory(f"[{persona['name']}] {q}", turn["answer"])
    return transcript
