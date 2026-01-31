import os, json
import pandas as pd

def run_eda(data_path: str, output_path:str, target) -> dict:
    df = pd.read_csv(data_path)

    if target not in df.columns:
        raise ValueError(f'target {target} is not found in data')
    
    report = {
        'shape': {'row':df.shape[0], 'cols': df.shape[1]},
        'columns': df.columns.to_list(),
        'dtypes': df.dtypes.astype('str').to_dict(),
        'missing_values': df.isna().sum().to_dict(),
        'target_info': {
            'name': target,
        }
    }

    os.makedirs(output_path, exist_ok=True)

    report_file = os.path.join(output_path, 'eda_report.json')

    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4)

    return report