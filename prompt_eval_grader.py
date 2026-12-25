from dotenv import load_dotenv
from anthropic import Anthropic
import json
from statistics import mean

load_dotenv()
client = Anthropic()

def add_user_message(messages, content):
    messages.append({"role": "user", "content": content})

def chat(messages):
    params = {
        "model": "claude-sonnet-5-5",
        "messages": messages,
        "max_tokens": 1000,
    }
    response = client.messages.create(**params)
    text_blocks = [block.text for block in response.content if block.type == "text"]
    return "\n".join(text_blocks).strip()

def clean_json_response(text):
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text

def generate_dataset():
    prompt_text = """
Generate an evaluation dataset for a prompt evaluation. The dataset will be used to evaluate prompts
that generate Python, Java, or Regex specifically for AWS-related tasks. Generate an array of JSON objects,
each representing a task that requires Python, Java, or a Regex to complete.

Respond ONLY with valid raw JSON. Do NOT wrap the output in markdown code blocks (no ```json).

Example output:
[
    {
        "task": "Description of task",
        "format": "Java" or "python" or "regex"
    }
]

* Focus on tasks that can be solved by writing a single Python function, a single Java function, or a regular expression.
* Focus on tasks that do not require writing much code.

Please generate 3 objects.
"""
    messages = []
    add_user_message(messages, prompt_text)
    response = chat(messages)
    return json.loads(clean_json_response(response))

# 1. THE PROMPT UNDER TEST: Modify this template to test how different prompts perform
def generate_solution(test_case):
    prompt_template = f"""
You are a senior AWS developer. Solve the following task using {test_case["format"]}.
Provide clean, concise, production-ready code with brief error handling. 
Return only the code or regex without extra conversational text.

Task:
{test_case["task"]}
"""
    messages = []
    add_user_message(messages, prompt_template)
    return chat(messages)

# 2. THE GRADER: Evaluates the generated solution
def grade_by_model(test_case, output):
    eval_prompt = f"""
You are an expert AWS code reviewer. Your task is to evaluate the following AI-generated solution.

Original Task:
<task>
{test_case["task"]}
</task>

Solution to Evaluate:
<solution>
{output}
</solution>

Output Format:
Respond ONLY with a valid raw JSON object (no markdown ```json fences) with the following fields in this order:
- "strengths": An array of 1-3 key strengths
- "weaknesses": An array of 1-3 key areas for improvement
- "reasoning": A concise explanation of your overall assessment
- "score": A number between 1-10
"""
    messages = []
    add_user_message(messages, eval_prompt)
    eval_text = chat(messages)
    return json.loads(clean_json_response(eval_text))

def run_prompt_eval_grader():
    # Generate and save dataset
    print("Generating evaluation dataset...")
    dataset = generate_dataset()
    with open('dataset.json', 'w') as f:
        json.dump(dataset, f, indent=4)

    all_scores = []
    full_results = []

    for index, task in enumerate(dataset, start=1):
        print(f"\n[{index}/{len(dataset)}] Running Task: {task['task']}")
        
        # Step A: Automatically generate the solution using your prompt template
        generated_solution = generate_solution(task)
        print("\nGenerated Solution:")
        print(generated_solution)
        
        # Step B: Automatically grade the generated solution
        evaluation = grade_by_model(task, generated_solution)
        print("\nEvaluation Results:")
        print(json.dumps(evaluation, indent=4))
        print("\n" + "="*50)

        model_score = evaluation.get("score")
        if isinstance(model_score, (int, float)):
            all_scores.append(model_score)

        full_results.append({
            "test_case": task,
            "generated_solution": generated_solution,
            "evaluation": evaluation
        })

    # Save full run report
    with open('eval_results.json', 'w') as f:
        json.dump(full_results, f, indent=4)

    if all_scores:
        print(f"\nOverall Average Score: {mean(all_scores):.2f} / 10")
        print("Full report saved to eval_results.json")

if __name__ == "__main__":
    run_prompt_eval_grader()
