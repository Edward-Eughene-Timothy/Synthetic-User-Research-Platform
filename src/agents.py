from .feature_tester import simulate_journey, test_features
from .interview_engine import conduct_full_interview
from .persona_generator import generate_behavior, generate_persona, generate_psychology


def persona_agent():
    user = generate_persona()
    user = generate_behavior(user)
    user["psychology"] = generate_psychology()
    return user


def interview_agent(user, questions=None, memory=None):
    q_list = questions if questions else ["What do you expect from this product?"]
    return conduct_full_interview(q_list, user, memory=memory)


def journey_agent(user):
    return simulate_journey(user)


def product_testing_agent(features=None, user=None):
    return test_features(features, persona=user)


def main_orchestrator(questions=None, features=None, memory=None):
    user = persona_agent()
    interview = interview_agent(user, questions=questions, memory=memory)
    testing = product_testing_agent(features=features, user=user)
    journey = journey_agent(user)

    return {
        "user": user,
        "interview": interview,
        "testing": testing,
        "journey": journey,
    }
