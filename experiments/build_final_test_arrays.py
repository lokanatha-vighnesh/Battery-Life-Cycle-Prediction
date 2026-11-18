from nbclient import NotebookClient

from build_corrected_preprocessing import configure_notebook
from config import PROJECT_ROOT
from final_lock import verify_final_lock


def main():
    verify_final_lock()
    output = PROJECT_ROOT / "data" / "processed" / "final_test"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Final test arrays already exist; do not rebuild them: {output}"
        )
    notebook = configure_notebook(include_test=True, persist=False)
    NotebookClient(
        notebook,
        timeout=1200,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    ).execute()
    print(f"Final test arrays generated once in {output}")
    print("No model predictions or metrics were produced by this step.")


if __name__ == "__main__":
    main()
