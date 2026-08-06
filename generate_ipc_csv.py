"""
One-time utility: reads WIPO IPC section text files (A–H) from the
classes/ directory, converts the WIPO-format codes to standard IPC
notation, and writes a consolidated ipc_definitions.csv that the
Streamlit app uses for TF-IDF cosine-similarity search.

Usage:
    python generate_ipc_csv.py
"""

import os
import re
import csv


CLASSES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "classes")
OUTPUT_CSV = os.path.join(CLASSES_DIR, "ipc_definitions.csv")

SECTIONS = "ABCDEFGH"


def wipo_code_to_standard(wipo_code: str) -> str | None:
    """
    Converts a WIPO text-file code to standard IPC format.

    Examples:
        H01M0010420000  ->  H01M 10/42
        A01B0001020000  ->  A01B 1/02
        B60L0053100000  ->  B60L 53/10

    Returns None for codes that don't match the expected pattern
    (section headers like 'A', class headers like 'A01', or subclass
    headers like 'A01B').
    """
    # Expect: 4-char subclass + 4-digit group + 6-digit subgroup = 14 chars
    match = re.match(r'^([A-H]\d{2}[A-Z])(\d{4})(\d{6})$', wipo_code)
    if not match:
        return None

    subclass = match.group(1)        # e.g. H01M
    group_padded = match.group(2)    # e.g. 0010
    subgroup_padded = match.group(3) # e.g. 420000

    # Group: strip leading zeros (0010 -> 10)
    group = str(int(group_padded))

    # Subgroup: strip trailing '00' pairs (420000 -> 42, 100000 -> 10, 000000 -> 00)
    # The WIPO format right-pads with zeros in pairs to 6 digits
    subgroup = subgroup_padded
    while len(subgroup) > 2 and subgroup.endswith("00"):
        subgroup = subgroup[:-2]

    return f"{subclass} {group}/{subgroup}"


def main():
    rows = []

    for letter in SECTIONS:
        filename = f"EN_ipc_section_{letter}_title_list_20260101.txt"
        filepath = os.path.join(CLASSES_DIR, filename)

        if not os.path.exists(filepath):
            print(f"  WARNING: {filename} not found, skipping section {letter}")
            continue

        section_count = 0
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if "\t" not in line:
                    continue

                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue

                wipo_code, definition = parts[0].strip(), parts[1].strip()
                if not definition:
                    continue

                standard_code = wipo_code_to_standard(wipo_code)
                if standard_code is None:
                    # This is a section/class/subclass header — keep it
                    # only if it's a subclass (4-char code like A01B)
                    if re.match(r'^[A-H]\d{2}[A-Z]$', wipo_code):
                        rows.append((wipo_code, definition))
                        section_count += 1
                    continue

                rows.append((standard_code, definition))
                section_count += 1

        print(f"  Section {letter}: {section_count} entries")

    # Write CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_code", "definition"])
        writer.writerows(rows)

    print(f"\nDone! Wrote {len(rows)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
