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

if __name__ == '__main__':
    # Create and save the initial dataset from data.txt
    initial_dataset = create_huggingface_dataset('data.txt')
    initial_dataset.save_to_disk('Error_codes_dataset')
    print("Initial dataset created and saved to 'Error_codes_dataset'.")
    print(initial_dataset)
