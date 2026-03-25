from agent import ReActAgent


TASKS = [
    "What fraction of Japan's population is Taiwan's population as of 2025?",
    "Compare the main display specs of iPhone 15 and Samsung S24.",
    "Who is the CEO of the startup 'Morphic' AI search?",
]


def main() -> None:
    agent = ReActAgent()

    for index, task in enumerate(TASKS, start=1):
        result = agent.run(task)
        print(f"=== Task {index} ===")
        print(result.trace)
        print()


if __name__ == "__main__":
    main()
