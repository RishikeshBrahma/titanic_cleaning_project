import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

def main():
    print("Starting Titanic Data Cleaning Process...\n")

    # --- Setup File Paths ---
    # This automatically finds the current folder of the script and maps to the data folders
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, '../data/raw/titanic.csv')
    output_csv_path = os.path.join(script_dir, '../data/processed/cleaned_titanic.csv')
    output_plot_path = os.path.join(script_dir, '../data/processed/age_distribution.png')

    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

    # --- Step 1: Load Dataset ---
    try:
        df = pd.read_csv(input_path)
        print("Successfully loaded dataset.\n")
    except FileNotFoundError:
        print(f"Error: Could not find dataset at {input_path}")
        print("Please ensure titanic.csv is in the data/raw/ folder.")
        return

    # --- Step 2: Handle Missing Data ---
    print("Filling missing values...")
    # Fill Age with median
    median_age = df['Age'].median()
    df['Age'] = df['Age'].fillna(median_age)

    # Fill Embarked with mode
    mode_embarked = df['Embarked'].mode()[0]
    df['Embarked'] = df['Embarked'].fillna(mode_embarked)

    # Drop Cabin due to too many missing values
    df = df.drop(columns=['Cabin']) 

    # --- Step 3: Encode Categorical Variables ---
    print("Encoding categorical columns...")
    # Encode 'Sex' (Binary)
    label_encoder = LabelEncoder()
    df['Sex'] = label_encoder.fit_transform(df['Sex'])

    # Encode 'Embarked' (One-Hot)
    one_hot_encoder = OneHotEncoder(sparse_output=False)
    embarked_encoded = one_hot_encoder.fit_transform(df[['Embarked']])
    
    # Create dataframe for new columns and merge
    embarked_df = pd.DataFrame(
        embarked_encoded, 
        columns=one_hot_encoder.get_feature_names_out(['Embarked']),
        index=df.index
    )
    df = pd.concat([df, embarked_df], axis=1)
    df = df.drop(columns=['Embarked'])

    # --- Step 4: Output Cleaned Dataset ---
    df.to_csv(output_csv_path, index=False)
    print(f"Success! Cleaned dataset saved to: {output_csv_path}\n")

    # --- Step 5: Visualize and Save Age Distribution ---
    print("Generating Age Distribution Plot...")
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Age'], bins=30, kde=True, color='skyblue')
    plt.title('Age Distribution of Titanic Passengers (Post-Imputation)', fontsize=16)
    plt.xlabel('Age', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    
    # Save the chart to the processed folder
    plt.savefig(output_plot_path, dpi=300, bbox_inches='tight')
    print(f"Chart saved successfully to: {output_plot_path}\n")

    print("Close the plot window to finish the script.")
    plt.show()

if __name__ == "__main__":
    main()