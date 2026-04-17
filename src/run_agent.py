from agent import MLPredictionAgent


def main() -> None:
    agent = MLPredictionAgent()

    print("MLPredictionAgent ready.")
    print("Input features as: feature_0=..., feature_1=..., feature_2=..., feature_3=...")
    print("Type 'exit' to quit.")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Agent: Goodbye!")
            break

        try:
            response = agent.respond(user_input)
            print(f"Agent: {response}")
        except Exception as exc:
            print(f"Agent: Error -> {exc}")


if __name__ == "__main__":
    main()
