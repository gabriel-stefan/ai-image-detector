import pandas as pd
import os

PRED_FOLDER = "./predictions"

FILE_EVA = os.path.join(PRED_FOLDER, "submission_eva02_hard.csv")
FILE_CONV = os.path.join(PRED_FOLDER, "submission_convnext_hard.csv")
FILE_BEIT = os.path.join(PRED_FOLDER, "submission_beit_hard.csv")

OUTPUT_FILE = os.path.join(PRED_FOLDER, "submission_hard.csv")

def main():
    print(f"Loading predictions from {PRED_FOLDER}")

    try:
        df_eva = pd.read_csv(FILE_EVA)
        df_conv = pd.read_csv(FILE_CONV)
        df_beit = pd.read_csv(FILE_BEIT)
        
        print(f"Loaded EVA-02: {len(df_eva)} rows")
        print(f"Loaded ConvNeXt: {len(df_conv)} rows")
        print(f"Loaded BEiT: {len(df_beit)} rows")
    except FileNotFoundError as e:
        print(f"Error: Could not find file. {e}")
        return

    df_eva = df_eva.rename(columns={'image': 'image_name', 'score': 'score_eva'})
    df_conv = df_conv.rename(columns={'image': 'image_name', 'score': 'score_conv'})
    df_beit = df_beit.rename(columns={'score': 'score_beit'})

    df_final = pd.merge(df_eva, df_conv, on='image_name', how='inner')
    df_final = pd.merge(df_final, df_beit, on='image_name', how='inner')

    if len(df_final) != len(df_eva):
        print(f"Warning: Merge resulted in {len(df_final)} rows. Check for missing images.")

    weight_eva = 0.60
    weight_beit = 0.20
    weight_conv = 0.20
    
    print(f"Applying Weights: EVA-02 ({weight_eva}) | BEiT ({weight_beit}) | ConvNeXt ({weight_conv})")
    
    df_final['score'] = (df_final['score_eva'] * weight_eva) + \
                        (df_final['score_beit'] * weight_beit) + \
                        (df_final['score_conv'] * weight_conv)

    submission = df_final[['image_name', 'score']]
    submission.to_csv(OUTPUT_FILE, index=False)

    print(f"Ensemble saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()