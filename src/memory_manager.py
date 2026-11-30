class UserMemory:
    def __init__(self):
        self.memory = []

    def add_memory(self, question, answer):
        self.memory.append({
            "question": question,
            "answer": answer
        })

    def show_memory(self):
        return self.memory


if __name__ == "__main__":
    user_memory = UserMemory()

    user_memory.add_memory(
    "Shopping budget",
    "2000"
    )

    user_memory.add_memory(
    "Preferred category",
    "Electronics"
    )

    print(user_memory.show_memory())
