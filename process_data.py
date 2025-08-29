
import pandas as pd
from datasets import Dataset

def create_huggingface_dataset(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    data = []
    i = 0
    while i < len(lines):
        # Find the start of the next entry
        if lines[i].startswith('ERROR_'):
            error_name = lines[i]
            
            # The next line should be the error code
            i += 1
            if i < len(lines):
                error_code = lines[i]
            else:
                # Reached end of file
                data.append({'error_name': error_name, 'error_code': '', 'description': ''})
                break

            # The following lines are the description, until the next ERROR_
            i += 1
            description_lines = []
            while i < len(lines) and not lines[i].startswith('ERROR_'):
                description_lines.append(lines[i])
                i += 1
            
            description = ' '.join(description_lines)
            data.append({
                'error_name': error_name,
                'error_code': error_code,
                'description': description
            })
        else:
            # If a line doesn't start with ERROR_, skip it to find the next entry
            i += 1


    # Convert to pandas DataFrame
    df = pd.DataFrame(data)

    # Create Hugging Face Dataset
    hf_dataset = Dataset.from_pandas(df)

    return hf_dataset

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
        "expected_output": expected_output
    }

if __name__ == '__main__':
    # Step 1: Create and save the initial dataset from data.txt
    initial_dataset = create_huggingface_dataset('data.txt')
    initial_dataset.save_to_disk('Error_codes_dataset')
    print("Initial dataset created and saved to 'Error_codes_dataset'.")
    print(initial_dataset)

    # Step 2: Load the initial dataset and transform it for LLM training
    llm_training_dataset = initial_dataset.map(format_for_llm)
    
    # Step 3: Remove the original columns as they are now redundant
    llm_training_dataset = llm_training_dataset.remove_columns(['error_name', 'error_code', 'description'])

    # Step 4: Save the new LLM-ready dataset
    llm_training_dataset.save_to_disk('llm_training_dataset')
    print("\nLLM training dataset created and saved to 'llm_training_dataset'.")
    print(llm_training_dataset)
    print(llm_training_dataset[0])



# {'task': "Given an error_name to find the description of error.\n\n
# Input Format: A error_name or error_code.\n
# Output Format: The description of the error.",
#  'input': '{error_code}',
#  'expected_output': '{"description": "error_code"}',