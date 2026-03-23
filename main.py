def greet(name: str) -> str:
    return f"Hello, {name}"


def prompt_and_greet() -> str:
    name = input("Please enter your name: ")
    message = greet(name)
    print(message)
    return message


if __name__ == "__main__":
    prompt_and_greet()
