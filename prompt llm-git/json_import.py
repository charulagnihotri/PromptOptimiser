import json

# Define your knowledge base entries (add more as needed)
prompt_knowledge = [
    {
        "type": "Technique",
        "title": "Chain-of-Thought Prompting",
        "content": (
            "Prompting can be improved by instructing the model to reason about the task when responding. "
            "Useful for tasks that require reasoning. Can be used in zero-shot or few-shot formats. "
            "Example: Add 'Let's think step by step.'"
        ),
        "structure": {
            "Role": "Reasoning Assistant",
            "Input": "Complex task or question",
            "Output": "Step-by-step explanation",
            "Tips": "Use 'Let's think step by step' to guide model reasoning"
        }
    },
    {
        "type": "Prompt Template",
        "title": "Role-Based Template",
        "content": (
            "This prompt structure clearly defines a role, task, context, and expected format.\n"
            "Example: 'Acting as a [Role], perform [Task] with [Context] in [Format]'"
        ),
        "structure": {
            "Role": "[e.g., Data Analyst]",
            "Input": "[e.g., Sales Data]",
            "Output": "[e.g., Summary Table]",
            "Tips": "Clearly define the role to help the model adopt the right tone"
        }
    },
    {
        "type": "Example",
        "title": "Text Classification",
        "content": (
            "Classify the sentiment of a given sentence as Neutral, Positive, or Negative.\n"
            "Example: 'I think the food was okay.' => Sentiment: Neutral"
        ),
        "structure": {
            "Role": "Sentiment Classifier",
            "Input": "Text: 'I think the food was okay.'",
            "Output": "Sentiment: Neutral",
            "Tips": "Use explicit instructions like 'Classify the sentiment as...'"
        }
    },
    {
        "type": "Technique",
        "title": "Few-Shot Prompting",
        "content": (
            "Few-shot prompting provides exemplars in the prompt to guide the model’s output. "
            "It improves generalization in unfamiliar tasks."
        ),
        "structure": {
            "Role": "Prompt Designer",
            "Input": "Task with a few formatted examples",
            "Output": "Correct continuation or answer",
            "Tips": "Use clear and consistent formatting for examples"
        }
    },
    {
        "type": "Technique",
        "title": "Self-Consistency",
        "content": (
            "Self-consistency improves performance by sampling multiple reasoning paths and choosing the most common or coherent answer."
        ),
        "structure": {
            "Role": "Reasoning Verifier",
            "Input": "Reasoning question",
            "Output": "Most consistent final answer from multiple trials",
            "Tips": "Sample multiple outputs, then choose the most consistent result"
        }
    }
]

# Save to JSON
with open('prompt_knowledge_base.json', 'w') as f:
    json.dump(prompt_knowledge, f, indent=4)

print("JSON file successfully created.")