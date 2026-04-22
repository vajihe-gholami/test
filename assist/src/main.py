#!/usr/bin/env python
import sys
from crew import AssistCrew
from dotenv import load_dotenv
load_dotenv()


def run():
    """
    Run the crew.
    """
    inputs = {
        'topic': 'customer support tickets and their current status'
    }
    AssistCrew().crew().kickoff(inputs=inputs)


def train():
    """
    Train the crew for a given number of iterations.
    """
    inputs = {
        "topic": "customer support tickets and their current status"
    }
    try:
        AssistCrew().crew().train(n_iterations=int(sys.argv[1]), filename=sys.argv[2], inputs=inputs)

    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")


def replay():
    """
    Replay the crew execution from a specific task.
    """
    try:
        AssistCrew().crew().replay(task_id=sys.argv[1])

    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")


if __name__ == '__main__':
    run()
