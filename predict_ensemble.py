import pandas as pd
import os

PRED_FOLDER = "./predictions"

FILE_EVA = os.path.join(PRED_FOLDER, "submission_eva02.csv")
FILE_CONV = os.path.join(PRED_FOLDER, "submission_convnext_xxlarge.csv")

OUTPUT_FILE = os.path.join(PRED_FOLDER, "submission_ensemble_70_30.csv")

def main():
    print(f"Loading predictions from {PRED_FOLDER}")

    try:
        df_eva = pd.read_csv(FILE_EVA)
        df_conv = pd.read_csv(FILE_CONV)
        print(f"Loaded EVA-02: {len(df_eva)} rows")
        print(f"Loaded ConvNeXt: {len(df_conv)} rows")
    except FileNotFoundError as e:
        print(f"Error: Could not find file. {e}")
        return

    df_eva = df_eva.rename(columns={'score': 'score_eva'})
    df_conv = df_conv.rename(columns={'score': 'score_conv'})

    df_final = pd.merge(df_eva, df_conv, on='image', how='inner')

    if len(df_final) != len(df_eva):
        print(f"Warning: Merge resulted in {len(df_final)} rows. Check for missing images.")

    weight_eva = 0.70
    weight_conv = 0.30
    
    print(f"Applying Weights: EVA-02 ({weight_eva}) | ConvNeXt ({weight_conv})")
    
    df_final['score'] = (df_final['score_eva'] * weight_eva) + (df_final['score_conv'] * weight_conv)

    submission = df_final[['image', 'score']]
    submission.to_csv(OUTPUT_FILE, index=False)

    print(f"Ensemble saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()