import argparse
import gc
import os
import shutil
import sys
import traceback
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../'))  # repo root

import numpy as np
import timm
import torch
import torch.nn.functional as F

from gigapath.pipeline import run_inference_with_tile_encoder, tile_one_slide
from gigapath.slide_encoder import LongNetViT, create_model

N_TOKENS = 576  # tokens per slide
OUT_DIM = 1024  # 768-d features zero-padded


def rss_gb():
    """Current resident memory (GB), Linux only."""
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3


def forward_576(self, x, coords, all_layer_embed=False):
    """LongNetViT.forward, but global_pool=True pools tile tokens to 576 tokens instead of one mean vector."""
    x = self.patch_embed(x)
    pos = self.coords_to_pos(coords, self.tile_size)
    x = x + self.pos_embed[:, pos, :].squeeze(0)
    cls_tokens = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
    x = torch.cat((cls_tokens, x), dim=1)
    if all_layer_embed:
        x_list = self.encoder(src_tokens=None, token_embeddings=x, return_all_hiddens=True)["encoder_states"]
    else:
        x_list = [self.encoder(src_tokens=None, token_embeddings=x)["encoder_out"]]
    outcomes = []
    for x in x_list:
        if self.global_pool:
            x = x[:, 1:, :]
            x = F.adaptive_avg_pool1d(x.permute(0, 2, 1), N_TOKENS).permute(0, 2, 1)
            outcome = self.norm(x)
        else:
            outcome = self.norm(x)[:, 0]
        outcomes.append(outcome)
    return outcomes


def load_encoders(tile_ckpt: str, slide_ckpt: str):
    """Build both encoders from local checkpoints (the HF hub repo is gated) and enable the 576-token pooling."""
    LongNetViT.forward = forward_576
    tile_encoder = timm.create_model(f"local-dir:{Path(tile_ckpt).parent}", pretrained=True)
    slide_encoder = create_model(slide_ckpt, "gigapath_slide_enc12l768d", 1536, global_pool=True)
    return tile_encoder, slide_encoder


def order_tiles(tile_embeds, coords, order: str):
    """listdir: keep os.listdir order (as in the demo), name: by file name, yx: by (y, x)."""
    if order == "name":
        names = [f"{int(x)}x_{int(y)}y.png" for x, y in coords.tolist()]
        idx = torch.tensor(sorted(range(len(names)), key=names.__getitem__))
    elif order == "yx":
        idx = torch.from_numpy(np.lexsort((coords[:, 0].numpy(), coords[:, 1].numpy())))
    else:
        return tile_embeds, coords
    return tile_embeds[idx], coords[idx]


@torch.no_grad()
def slide_features(slide_encoder, tile_embeds, coords):
    """Tile embeddings (N, 1536) + coords (N, 2) -> (576, 1024) float32 feature (last layer, zero padded)."""
    with torch.cuda.amp.autocast(dtype=torch.float16):
        # same as gigapath.pipeline.run_inference_with_slide_encoder: all layers, take the last one
        feats = slide_encoder(tile_embeds.unsqueeze(0).cuda(), coords.unsqueeze(0).cuda(), all_layer_embed=True)[-1]
    feats = feats.squeeze(0).float().cpu()  # (576, 768)
    assert feats.shape == (N_TOKENS, 768), feats.shape
    return F.pad(feats, (0, OUT_DIM - feats.shape[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsi_dir", required=True, help="directory with slide files (.svs, .jpg, ...)")
    ap.add_argument("--out_dir", required=True, help="outputs: <out_dir>/pt/<slide>.pt (+ tiling/, tile_features/)")
    ap.add_argument("--ext", default=".svs")
    ap.add_argument("--level", type=int, default=0, help="pyramid level to tile (BCNB/CPTAC: level 0 = 20x)")
    ap.add_argument("--tile_size", type=int, default=256,
                    help="tile size in pixels at --level (e.g. 256 at 20x level 0)")
    ap.add_argument("--tile_encoder_ckpt", required=True, help="local pytorch_model.bin")
    ap.add_argument("--slide_encoder_ckpt", required=True, help="local slide_encoder.pth")
    ap.add_argument("--batch_size", type=int, default=128, help="tile encoder batch size")
    ap.add_argument("--keep_tiles", action="store_true", help="keep tile PNGs (deleted after encoding by default)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--order", choices=["name", "yx", "listdir"], default="yx",
                    help="tile order: listdir = os.listdir order as in the demo (file-system dependent), name = by file name, yx = by (y, x)")
    ap.add_argument("--pt_subdir", default="pt", help="output sub-directory under --out_dir (to keep variants)")
    ap.add_argument("--num_shards", type=int, default=1, help="number of shards")
    ap.add_argument("--shard_id", type=int, default=0, help="shard index")
    ap.add_argument("--num_threads", type=int, default=8, help="CPU threads for torch (limits CPU usage)")
    args = ap.parse_args()
    torch.set_num_threads(args.num_threads)

    out_dir = Path(args.out_dir)
    pt_dir, feat_dir, tiling_dir = out_dir / args.pt_subdir, out_dir / "tile_features", out_dir / "tiling"
    for d in (pt_dir, feat_dir, tiling_dir):
        d.mkdir(parents=True, exist_ok=True)

    slides = [Path(args.wsi_dir) / fn for fn in sorted(os.listdir(args.wsi_dir))
              if fn.lower().endswith(args.ext.lower())]
    if not slides:
        sys.exit(f"No *{args.ext} files in {args.wsi_dir}")
    slides = slides[args.shard_id::args.num_shards]
    print(f"{len(slides)} slides found (shard {args.shard_id}/{args.num_shards})")

    todo = [s for s in slides if args.overwrite or not (pt_dir / f"{s.stem}.pt").exists()]
    if not todo:
        print("Nothing to do (all .pt exist; use --overwrite)")
        return

    tile_encoder, slide_encoder = load_encoders(args.tile_encoder_ckpt, args.slide_encoder_ckpt)
    slide_encoder = slide_encoder.cuda().eval()

    failed = []
    print(f"[mem] start RSS {rss_gb():.1f} GB", flush=True)
    for slide in todo:
        stem = slide.stem
        try:
            # ---- 1) tiling (cached tile embeddings skip this step) ----
            feat_path = feat_dir / f"{stem}.pt"
            if feat_path.exists() and not args.overwrite:
                cached = torch.load(feat_path, map_location="cpu")
                tile_embeds, coords = cached["tile_embeds"], cached["coords"]
                print(f"[{stem}] reuse tile embeddings {tuple(tile_embeds.shape)}")
            else:
                save_dir = tiling_dir / stem
                if save_dir.exists():
                    shutil.rmtree(save_dir)
                tile_one_slide(str(slide), save_dir=str(save_dir), level=args.level, tile_size=args.tile_size)
                print(f"[mem] {stem} after tiling RSS {rss_gb():.1f} GB", flush=True)
                tile_dir = save_dir / "output" / slide.name
                tile_paths = [str(tile_dir / f) for f in os.listdir(tile_dir) if f.endswith(".png")]  # as in the demo
                print(f"[{stem}] {len(tile_paths)} tiles")

                # ---- 2) tile encoder ----
                out = run_inference_with_tile_encoder(tile_paths, tile_encoder, batch_size=args.batch_size)
                tile_embeds, coords = out["tile_embeds"], out["coords"]
                print(f"[mem] {stem} after tile encoder RSS {rss_gb():.1f} GB", flush=True)
                torch.save({"tile_embeds": tile_embeds, "coords": coords}, feat_path)
                if not args.keep_tiles:
                    shutil.rmtree(save_dir)

            # ---- 3) slide encoder (576 tokens) -> pad -> save ----
            tile_embeds, coords = order_tiles(tile_embeds, coords, args.order)
            feats = slide_features(slide_encoder, tile_embeds, coords)
            torch.save(feats, pt_dir / f"{stem}.pt")
            print(f"[{stem}] saved {pt_dir / (stem + '.pt')} {tuple(feats.shape)} {feats.dtype}")
        except Exception:
            traceback.print_exc()
            failed.append(slide.name)
        # drop per-slide tensors and return freed memory to the OS before the next slide
        tile_embeds = coords = feats = out = None
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[mem] {stem} end of slide RSS {rss_gb():.1f} GB", flush=True)

    print(f"done: {len(todo) - len(failed)}/{len(todo)} ok", f"failed: {failed}" if failed else "")


if __name__ == "__main__":
    main()
