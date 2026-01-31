import os, json

def save_run_summary(output_path: str, eda_report: dict, train_metrics: dict, test_metrics: dict):
    summary = {
        'report': eda_report,
        'train_results': train_metrics,
        'test_results': test_metrics
    }

    os.makedirs(output_path, exist_ok=True)

    summary_file=os.path.join(output_path, 'run_summary.json')

    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4)