from datasets import load_from_disk, Dataset

def format_for_llm(example):
    task = (
        "Given an error_name to find the description of error.\n\n"
        "Input Format: A error_name or error_code.\n"
        "Output Format: The description of the error."
    )
    # Using error_name as input, as it's more descriptive than the code
    input_text = example['error_name']
    # Formatting the output as a JSON string
    expected_output = f'{{"description": "{example["description"]}"}}'
    
    return {
        "task": task,
        "input": input_text,
        "code": example['error_code'],
        "expected_output": expected_output
    }

if __name__ == '__main__':
    # Load the initial dataset
    try:
        initial_dataset = load_from_disk('Error_codes_dataset')
    except FileNotFoundError:
        print("Error: 'Error_codes_dataset' not found.")
        print("Please run 'create_initial_dataset.py' first to generate it.")
        exit()

    # Transform it for LLM training
    llm_training_dataset = initial_dataset.map(format_for_llm)
    
    # Remove the original columns as they are now redundant
    llm_training_dataset = llm_training_dataset.remove_columns(['error_name', 'error_code', 'description'])

    # Save the new LLM-ready dataset
    llm_training_dataset.save_to_disk('llm_training_dataset')
    print("LLM training dataset created and saved to 'llm_training_dataset'.")
    print(llm_training_dataset)
    print(llm_training_dataset[0])
