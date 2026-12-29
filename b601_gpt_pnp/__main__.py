"""Offline public result checker. The default entry point never loads a policy."""
import argparse
import json

from .results import describe, verify


def main():
    parser = argparse.ArgumentParser(description="Validate the frozen B601-DM experiment records.")
    parser.add_argument("--json", action="store_true", help="Print the selected layout and historical V5 summaries")
    options = parser.parse_args()
    try:
        result = verify()
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(f"verification failed: {exc}")
    print(json.dumps(result, indent=2, ensure_ascii=False) if options.json else describe(result))


if __name__ == "__main__":
    main()
