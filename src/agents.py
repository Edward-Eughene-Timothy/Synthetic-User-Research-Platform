# Multi agent stuff
from .feature_tester import simulate_journey, test_features
from .interview_engine import generate_answer
from .persona_generator import generate_behavior, generate_persona


def persona_agent():
    user = generate_persona()
    return generate_behavior(user)


def interview_agent(user):
    question = "What do you expect?"
    return generate_answer(question, user)


def journey_agent(user):
    return simulate_journey(user)


def product_testing_agent():
    return test_features()


def main_orchestrator():
    user = persona_agent()
    interview = interview_agent(user)
    testing = product_testing_agent()
    journey = journey_agent(user)

    return {
        "user": user,
        "interview": interview,
        "testing": testing,
        "journey": journey,
    }


if __name__ == "__main__":
    print(main_orchestrator())
