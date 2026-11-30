#Multi agent stuff

def persona_agent():
  user= generate_persona()
  return generate_behavior(user)

def interview_agent(user):
  question ="What do you expect?"
  return generate_answer(question,user)

def journey_agent():
  return simulate_journey(user)

def product_testing_agent():
  return test_features()

def main_orchestrator():
  user = persona_agent()
  interview = interview_agent(user)
  testing = product_testing_agent()
  journey = journey_agent()

  return {
      "user":user,
      "interview":interview,
      "testing":testing,
      "journey":journey
  }

print(main_orchestrator())
