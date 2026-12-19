import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from forgeai.loader import load_agent, ask

p=argparse.ArgumentParser()
p.add_argument("--definition",required=True)
p.add_argument("--docs",nargs="+",required=True)
args=p.parse_args()
agent,chunks=load_agent(args.definition,args.docs)
print(f"{agent.name} is ready. Type exit to quit.")
while True:
    q=input("\\nYou: ").strip()
    if q.lower() in {"exit","quit"}: break
    response,_=ask(agent,chunks,q,args.docs)
    print("\\nAssistant:",response.answer)
    if response.citations: print("Sources:",", ".join(response.citations))
