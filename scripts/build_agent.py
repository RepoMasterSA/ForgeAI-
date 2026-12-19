import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forgeai.ingestion import load_documents
from forgeai.factory import inspect_requirements
from forgeai.pipeline import run_factory

parser=argparse.ArgumentParser(description="Build a document-grounded assistant")
parser.add_argument("--brief",required=True)
parser.add_argument("--docs",nargs="+",required=True)
parser.add_argument("--output",default="runs/custom_agent")
args=parser.parse_args()

brief_text = Path(args.brief).read_text(encoding="utf-8-sig")

chunks = load_documents(args.docs)
requirements = inspect_requirements(brief_text, chunks)
print(f"\nPlanning: {requirements.name}")
answers=[]
for index, question in enumerate(requirements.clarifying_questions[:5],1):
    answer=input(f"\n{index}. {question}\nYour answer (Enter to skip): ").strip()
    if answer: answers.append(answer)
payload, _ = run_factory(brief_text, args.docs, args.output, clarifications=answers)
print("\nBuild finished.")
print("Quality report:",payload["scorecard"])
print("Agent definition:",Path(args.output)/"agent_definition.json")
