import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathlib import Path
from forgeai.pipeline import run_factory

ROOT = Path(__file__).resolve().parents[1]
DEMOS = [
    ("HR", "Build a shore-staff HR assistant that answers questions about annual leave, sick leave, attendance and shift reporting using only the supplied policies.",
     [ROOT/"data/demo_hr/leave_policy.md", ROOT/"data/demo_hr/attendance_policy.md"], ROOT/"runs/demo_01_hr"),
    ("Marine Procurement", "Build a marine procurement assistant that answers supplier and spare-parts questions, looks up catalogue SKUs and calculates order totals using supplied catalogue and supplier terms.",
     [ROOT/"data/demo_procurement/supplier_terms.md", ROOT/"data/demo_procurement/catalogue.csv"], ROOT/"runs/demo_02_procurement")
]
for name, brief, docs, out in DEMOS:
    print(f"\\n=== Building {name} ===")
    try:
        result, _ = run_factory(brief, docs, out)
        print(result["scorecard"]["overall_pass_rate"], result["retrieval_diagnostics"])
    except Exception as exc:
        print(f"FAILED: {exc}")
