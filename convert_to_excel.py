import os
import pandas as pd

# Input and Output folder
INPUT_FOLDER = "input_txt"
OUTPUT_FOLDER = "output_excel"

# Create output folder if not exists
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

def txt_to_excel():
    files = os.listdir(INPUT_FOLDER)

    txt_files = [f for f in files if f.endswith(".txt")]

    if not txt_files:
        print("❌ No TXT files found in input_txt folder!")
        return

    for file in txt_files:
        file_path = os.path.join(INPUT_FOLDER, file)

        try:
            # Read txt file
            with open(file_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

            # Convert to table (split by space/tab)
            data = []
            for line in lines:
                row = line.strip().split()
                data.append(row)

            # Create DataFrame
            df = pd.DataFrame(data)

            # Output file name
            excel_name = file.replace(".txt", ".xlsx")
            output_path = os.path.join(OUTPUT_FOLDER, excel_name)

            # Save to Excel
            df.to_excel(output_path, index=False, header=False)

            print(f"✅ Converted: {file} → {excel_name}")

        except Exception as e:
            print(f"❌ Error in {file}: {e}")

    print("\n🎉 All files converted successfully!")


if __name__ == "__main__":
    txt_to_excel()
