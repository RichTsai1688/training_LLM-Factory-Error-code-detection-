from datasets import load_from_disk

# 使用 load_from_disk 載入資料集
# 這是載入透過 save_to_disk 儲存的資料集的標準方法
dataset = load_from_disk("llm_training_dataset")

# 如果您只需要前1000筆資料，可以在載入後選取
# dataset = dataset.select(range(1000))

# 印出前五筆資料
print("前五筆資料：")
print(dataset[:5])