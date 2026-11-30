def generate_answer(question, persona):

    if persona['behavior'] == 'Price Conscious':

        answer = {
            'I would prefer affordable pricing'
            'and attractive discounts.'
        }

    elif persona['behavior'] == 'Technology Focused':

        answer = {
            'I would prefer advanced features'
            'and a smooth digital experience.'
        }

    else:

        answer = {
            'I would prefer a simple and convenient'
            'application.'
        }

    return answer
if __name__ == "__main__":
    user = generate_persona()

    user = generate_behavior(user)

    question = 'what do you expect from this product?'

    print(generate_answer(question, user))
