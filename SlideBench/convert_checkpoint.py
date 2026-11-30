import argparse
import sys
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from xtuner.model.utils import guess_load_checkpoint

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True, help="DeepSpeed ZeRO checkpoint directory")
parser.add_argument("--output", required=True, help="Output .pt file path")
args = parser.parse_args()

torch.save(guess_load_checkpoint(args.checkpoint), args.output)
print(f"Saved merged state_dict to {args.output}")
