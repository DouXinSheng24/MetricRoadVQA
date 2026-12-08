#!/usr/bin/env python
"""LoRA SFT of Qwen2.5-VL-3B on Rope3D-QA. torchrun DDP (8 GPUs), saves a LoRA adapter per epoch.

  torchrun --nproc_per_node=8 scripts/train.py --epochs 5 --out outputs/sft_lora

Design: freeze base (fp16) + vision tower; LoRA (fp32) on LLM q/k/v/o/gate/up/down; per-GPU batch 1 +
grad-accum (effective batch = nproc*accum); answer-only loss (prompt/image masked -100); CE in fp32
(Qwen internal fp16 CE over 150k vocab overflows). Prompt via shared gar.qa_prompt (train==test).
"""
import os, sys, json, math, argparse, random
from contextlib import nullcontext
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO)
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from gar.llm.qwen_vl import load_model
from gar.qa_prompt import build_messages, build_messages_train, MAX_PIXELS
from gar.modules.lora import add_lora
from gar.gp_rope import install_gp_rope, scene_metric_hw, set_scene_hw
from gar.gar import attn_col_profile, attn_row_col_profiles, render_fovea_sd_scene, render_gar_scene, render_attwarp_scene, render_two_plane_scene
from qwen_vl_utils import process_vision_info

IMAGE_TOKEN_ID = 151655


class QAData(Dataset):
    def __init__(self, path, split, limit=0):
        self.rows = [r for r in (json.loads(l) for l in open(path)) if r["split"] == split]
        if limit:
            self.rows = self.rows[:limit]
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]


class PoseHead(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden, 256), nn.GELU(), nn.Linear(256, 2))
        self.float()
    def forward(self, x): return self.net(x.float())


def build_pose_target(full, row, device):
    if row.get("subtype") != "orientation":
        return None
    grids = full.get("image_grid_thw")
    if grids is None or grids.shape[0] < 2:
        return None
    img_pos = (full["input_ids"][0] == IMAGE_TOKEN_ID).nonzero(as_tuple=False).flatten()
    h0, w0 = int(grids[0, 1]), int(grids[0, 2])
    h1, w1 = int(grids[1, 1]), int(grids[1, 2])
    scene_ntok = (h0 // 2) * (w0 // 2)
    crop_ntok = (h1 // 2) * (w1 // 2)
    idx = img_pos[scene_ntok:scene_ntok + crop_ntok]
    if idx.numel() != crop_ntok or crop_ntok == 0:
        return None
    theta = math.radians(float(row["gt"]["ry_deg"]))
    gt = torch.tensor([math.sin(theta), math.cos(theta)], device=device, dtype=torch.float32)
    return {"idx": idx.to(device), "gt": gt}


def make_inputs(proc, row, device, max_pixels, use_crops=False, crop_pad=0.4, crop_max_pixels=200704, max_crops=4, pose=False, gp_rope=False, use_warp=False, scene_image=None, warp_shape="logz"):
    """Return (model_inputs, labels, pose) for one sample; labels mask everything but the answer tokens."""
    img = os.path.join(REPO, row["image"])
    full_msgs = build_messages_train(img, row["question"], row["format"], row["answer"], max_pixels,
                                     use_crops=use_crops, crop_pad=crop_pad,
                                     crop_max_pixels=crop_max_pixels, max_crops=max_crops,
                                     use_warp=use_warp, scene_image=scene_image, warp_shape=warp_shape)
    prompt_msgs = build_messages(img, row["question"], row["format"], max_pixels,
                                 use_crops=use_crops, crop_pad=crop_pad,
                                 crop_max_pixels=crop_max_pixels, max_crops=max_crops,
                                 use_warp=use_warp, scene_image=scene_image, warp_shape=warp_shape)
    full_text = proc.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
    prompt_text = proc.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    imgs, vids = process_vision_info(full_msgs)
    full = proc(text=[full_text], images=imgs, videos=vids, return_tensors="pt")
    prompt = proc(text=[prompt_text], images=imgs, videos=vids, return_tensors="pt")
    plen = prompt.input_ids.shape[1]
    assert plen < full.input_ids.shape[1], "no answer tokens (prompt >= full)"
    labels = full.input_ids.clone()
    labels[:, :plen] = -100                      # mask system+image+question (+assistant header)
    full = {k: v.to(device) for k, v in full.items()}
    gp_hw = None
    if gp_rope:
        gh0, gw0 = int(full["image_grid_thw"][0, 1]), int(full["image_grid_thw"][0, 2])
        gp_hw = scene_metric_hw(img, gh0, gw0)
    pose_tgt = build_pose_target(full, row, device) if pose and use_crops else None
    return full, labels.to(device), pose_tgt, gp_hw


def gar_profile(model, core, proc, row, device, max_pixels, use_vwarp, gp_rope=False):
    img = os.path.join(REPO, row["image"])
    msgs = build_messages(img, row["question"], row["format"], max_pixels, use_warp=use_vwarp)
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    imgs, vids = process_vision_info(msgs)
    inputs = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt").to(device)
    gp_hw = None
    if gp_rope:
        gh0, gw0 = int(inputs["image_grid_thw"][0, 1]), int(inputs["image_grid_thw"][0, 2])
        gp_hw = scene_metric_hw(img, gh0, gw0)
    with torch.no_grad():
        set_scene_hw(core, gp_hw)
        try:
            out = core(**inputs, output_attentions=True)   # unwrapped module: a read-only no_grad glance must NOT
                                                            # go through the DDP wrapper (forward-without-backward leaks).
        finally:
            set_scene_hw(core, None)
    prof = attn_row_col_profiles(inputs, out.attentions)
    del out, inputs
    return prof


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data/MetricRoadVQA/dataset.jsonl"))
    ap.add_argument("--model", default=os.path.join(REPO, "pretrained/Qwen2.5-VL-3B-Instruct"))
    ap.add_argument("--out", default=os.path.join(REPO, "outputs/sft_lora"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--vit-lora", action="store_true")        # also adapt visual.blocks.* linears; higher activation memory
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    ap.add_argument("--fp32", action="store_true")           # full fp32 (kills fp16 NaN, but OOMs at max_crops=4); default fp16
    ap.add_argument("--grad-ckpt", action="store_true")      # gradient checkpointing (fp32-safe); enable if fp32 OOMs
    ap.add_argument("--crops", action="store_true")          # add high-res referenced-object crops after the scene image
    ap.add_argument("--crop-pad", type=float, default=0.4)
    ap.add_argument("--crop-max-pixels", type=int, default=200704)
    ap.add_argument("--max-crops", type=int, default=4)
    ap.add_argument("--pose", action="store_true")          # train-only auxiliary sin/cos(rotation_y) head on orientation rows
    ap.add_argument("--gp-rope", action="store_true")       # metric ground-plane h/w RoPE for scene image tokens only
    ap.add_argument("--warp", action="store_true")          # use pre-rendered log-Z warped scene image; crops stay original
    ap.add_argument("--warp-shape", choices=["logz", "linearz", "invz"], default="logz")
    ap.add_argument("--gar-h", action="store_true")         # uniform vertical + attention-allocated horizontal warp
    ap.add_argument("--gar-vh", action="store_true")        # log-Z vertical + attention-allocated horizontal warp
    ap.add_argument("--attwarp-vh", action="store_true")    # attention-only vertical + horizontal warp (AttWarp baseline)
    ap.add_argument("--fovea-sd", action="store_true")      # frozen training-set spatial KDE warp (FOVEA-SD baseline)
    ap.add_argument("--fovea-prior", default=os.path.join(REPO, "data/MetricRoadVQA/fovea_sd_prior.npz"))
    ap.add_argument("--two-plane", action="store_true")     # frozen two-plane perspective-prior warp baseline
    ap.add_argument("--two-plane-prior", default=os.path.join(REPO, "data/MetricRoadVQA/two_plane_prior.json"))
    ap.add_argument("--gar-warmup", type=int, default=200)  # optimizer steps before online attention warp
    ap.add_argument("--gar-floor", type=float, default=0.5)
    ap.add_argument("--gar-sigma", type=float, default=1.5)
    ap.add_argument("--pose-lambda", type=float, default=0.5)
    ap.add_argument("--pose-layer", type=int, default=18)   # hidden_states index: 0=embeddings/ViT-output, 1..N=decoder layers
    ap.add_argument("--limit", type=int, default=0)       # cap dataset (smoke test)
    ap.add_argument("--probe", type=int, default=0)       # stop after N optimizer steps (smoke test)
    ap.add_argument("--resume-lora", default="")          # load a saved LoRA adapter before training
    ap.add_argument("--start-epoch", type=int, default=1) # first epoch index to run after --resume-lora
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpus", type=int, default=0)        # 0 = all visible GPUs
    ap.add_argument("--port", type=int, default=29531)
    args = ap.parse_args()
    if sum((args.gar_h, args.gar_vh, args.attwarp_vh, args.fovea_sd, args.two_plane)) > 1:
        ap.error("only one non-uniform warp mode may be set")
    if (args.gar_h or args.gar_vh or args.attwarp_vh or args.fovea_sd or args.two_plane) and (args.crops or args.warp):
        ap.error("non-uniform warp modes cannot be combined with --crops or --warp")
    if args.fovea_sd and not os.path.exists(args.fovea_prior):
        ap.error("FOVEA prior not found: %s; supply a generated FOVEA-SD prior" % args.fovea_prior)
    if args.two_plane and not os.path.exists(args.two_plane_prior):
        ap.error("Two-Plane prior not found: %s; supply a generated two-plane prior" % args.two_plane_prior)
    if args.start_epoch < 1:
        ap.error("--start-epoch must be >= 1")
    return args


def load_lora_adapter(model, path, is_main=False):
    payload = torch.load(path, map_location="cpu")
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    params = dict(model.named_parameters())
    missing = [k for k in state if k not in params]
    if missing:
        raise RuntimeError(f"{path} has {len(missing)} unknown LoRA keys, first={missing[0]}")
    with torch.no_grad():
        for k, v in state.items():
            if params[k].shape != v.shape:
                raise RuntimeError(f"{path} shape mismatch for {k}: checkpoint={tuple(v.shape)} model={tuple(params[k].shape)}")
            params[k].copy_(v.to(device=params[k].device, dtype=params[k].dtype))
    if is_main:
        print(f"[resume] loaded {len(state)} tensors from {path}", flush=True)


def run(args):
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if ddp:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    torch.manual_seed(args.seed); random.seed(args.seed)
    is_main = (rank == 0)
    if is_main:
        os.makedirs(args.out, exist_ok=True)

    model, proc = load_model(args.model, device)
    if args.gp_rope:
        install_gp_rope(model)
    for p in model.parameters():
        p.requires_grad_(False)                  # freeze EVERYTHING (incl lm_head/embeddings/vision); LoRA adds the only trainable params
    n = add_lora(model, r=args.lora_r, alpha=2 * args.lora_r, vit=args.vit_lora)   # base fp16; LoRA adapters fp32 (lora.py)
    if args.resume_lora:
        load_lora_adapter(model, args.resume_lora, is_main)
    if args.fp32:
        model.float()                            # optional: full fp32 kills fp16 overflow NaN (nan_skip/bad_step),
                                                 # but max_crops=4 OOMs on 32G -> default is fp16 (accepts ~33% grad-skip).
    model.config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # safe under fp32; saves activation memory
    core = model
    if args.pose:
        core.pose_head = PoseHead(model.config.hidden_size).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if is_main:
        lora_msg = f"LoRA modules={n}"
        if args.vit_lora:
            n_llm, n_vit = n
            lora_msg = f"LoRA modules={n_llm + n_vit} (llm={n_llm}, vit={n_vit})"
        print(f"[init] {lora_msg} | trainable params={sum(p.numel() for p in trainable)/1e6:.1f}M | world={world}", flush=True)
    if ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    core = model.module if ddp else model

    ds = QAData(args.data, "train", args.limit)
    sampler = DistributedSampler(ds, shuffle=True, seed=args.seed) if ddp else None
    loader = DataLoader(ds, batch_size=1, sampler=sampler, shuffle=(sampler is None),
                        num_workers=0, collate_fn=lambda b: b[0])   # num_workers=0: avoid pickling under mp.spawn

    steps_per_epoch = math.ceil(len(loader) / args.accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup))
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    def lr_at(step):
        if step < warmup_steps: return step / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    if args.start_epoch > args.epochs:
        if is_main:
            print(f"[resume] nothing to run: start_epoch={args.start_epoch} > epochs={args.epochs}", flush=True)
        if ddp: dist.destroy_process_group()
        return
    gstep = steps_per_epoch * (args.start_epoch - 1); nb = len(loader)                           # pure fp32 (model.float()) — V100 has no bf16; fp16/AMP overflows here
    for ep in range(args.start_epoch, args.epochs + 1):
        if sampler: sampler.set_epoch(ep)
        model.train(); opt.zero_grad(); running = 0.0; rcount = 0; pose_running = 0.0; pose_count = 0; micro = 0; nan_skips = 0; bad_steps = 0
        for it, row in enumerate(loader):
            use_gar = args.gar_h or args.gar_vh or args.attwarp_vh
            scene_image = None
            use_warp = args.warp
            if args.fovea_sd:
                img = os.path.join(REPO, row["image"])
                scene_image, _, _ = render_fovea_sd_scene(img, row["split"], args.fovea_prior)
                use_warp = False
            elif args.two_plane:
                img = os.path.join(REPO, row["image"])
                scene_image, _, _ = render_two_plane_scene(img, row["split"], args.two_plane_prior)
                use_warp = False
            elif use_gar:
                use_warp = args.gar_vh
                if gstep >= args.gar_warmup:
                    prof = gar_profile(model, core, proc, row, device, args.max_pixels, args.gar_vh, args.gp_rope)
                    img = os.path.join(REPO, row["image"])
                    if args.attwarp_vh:
                        scene_image, _, _ = render_attwarp_scene(img, row["split"], prof[0], prof[1],
                                                                   floor=args.gar_floor, sigma=args.gar_sigma)
                    else:
                        scene_image, _ = render_gar_scene(img, row["split"], prof[1], use_vwarp=args.gar_vh,
                                                          floor=args.gar_floor, sigma=args.gar_sigma)
                    use_warp = False
            full, labels, pose, gp_hw = make_inputs(proc, row, device, args.max_pixels, args.crops,
                                                    args.crop_pad, args.crop_max_pixels, args.max_crops, args.pose, args.gp_rope,
                                                    use_warp, scene_image=scene_image,
                                                    warp_shape=args.warp_shape if args.warp and not use_gar else "logz")
            if args.gp_rope:
                set_scene_hw(core, gp_hw)
            try:
                out = model(**full, output_hidden_states=True) if args.pose else model(**full)
            finally:
                if args.gp_rope:
                    set_scene_hw(core, None)
            sh_logits = out.logits[:, :-1, :]; sh_labels = labels[:, 1:]
            m = sh_labels != -100
            loss = F.cross_entropy(sh_logits[m].float(), sh_labels[m])   # fp32 CE on answer tokens
            good = bool(torch.isfinite(loss))
            if not good:                                     # safety: 0-grad finite surrogate (keeps DDP aligned)
                nan_skips += 1
                loss = sh_logits.float().sum() * 0.0
            total = loss
            if args.pose:
                hs = out.hidden_states[args.pose_layer][0]
                if pose is not None:
                    anchor = pose["idx"]
                else:
                    anchor = (full["input_ids"][0] == IMAGE_TOKEN_ID).nonzero(as_tuple=False).flatten()
                    if anchor.numel() == 0:
                        anchor = torch.tensor([hs.shape[0] - 1], device=device, dtype=torch.long)
                feat = hs[anchor].float().mean(0)
                pred = F.normalize(core.pose_head(feat), dim=0)
                pose_loss = (1.0 - F.cosine_similarity(pred, pose["gt"], dim=0)) if pose is not None else pred.sum() * 0.0
                pose_good = bool(torch.isfinite(pose_loss))
                if not pose_good:
                    pose_loss = torch.nan_to_num(pose_loss, nan=0.0, posinf=0.0, neginf=0.0)
                total = total + args.pose_lambda * pose_loss
                if pose is not None and pose_good:
                    pose_running += pose_loss.item(); pose_count += 1
            (total / args.accum).backward()
            if good: running += loss.item(); rcount += 1
            micro += 1
            if micro == args.accum or it == nb - 1:
                gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if torch.isfinite(gn):
                    opt.step()                               # hard guard: never apply a non-finite grad (DDP-synced gn → same decision all ranks)
                else:
                    bad_steps += 1
                sched.step(); opt.zero_grad(); gstep += 1; micro = 0
                if is_main and gstep % (5 if args.probe else 20) == 0:
                    msg = f"[ep{ep} step{gstep}/{total_steps}] loss={running/max(1,rcount):.4f}"
                    if args.pose:
                        msg += f" pose_loss={pose_running/max(1,pose_count):.4f}"
                    print(f"{msg} lr={sched.get_last_lr()[0]:.2e} nan_skip={nan_skips} bad_step={bad_steps}", flush=True)
                    running = 0.0; rcount = 0; pose_running = 0.0; pose_count = 0
                if args.probe and gstep >= args.probe:
                    if is_main: print("[probe] stop", flush=True)
                    if ddp: dist.destroy_process_group()
                    return
        if is_main:
            sd = {k: v.detach().cpu() for k, v in core.named_parameters()
                  if v.requires_grad and not k.startswith("pose_head.")}
            path = os.path.join(args.out, f"lora_ep{ep}.pt")
            payload = {"state_dict": sd, "lora_r": args.lora_r, "alpha": 2 * args.lora_r}
            if args.pose:
                payload["pose_head"] = core.pose_head.state_dict()
            torch.save(payload, path)
            print(f"[ep{ep}] saved {path} ({len(sd)} tensors)", flush=True)
        if ddp: dist.barrier()
    if ddp: dist.destroy_process_group()


def worker(rank, world, args):
    os.environ["RANK"] = str(rank); os.environ["LOCAL_RANK"] = str(rank); os.environ["WORLD_SIZE"] = str(world)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ["MASTER_PORT"] = str(args.port)
    run(args)


def main():
    args = parse_args()
    if "RANK" in os.environ:                       # launched by torchrun
        run(args); return
    world = args.gpus or torch.cuda.device_count() or 1
    if world <= 1:
        os.environ.update(WORLD_SIZE="1", RANK="0", LOCAL_RANK="0"); run(args)
    else:
        args.port = random.randint(20000, 40000)             # avoid stale-port bind clashes
        mp.spawn(worker, args=(world, args), nprocs=world)   # spawn DDP workers, no torchrun


if __name__ == "__main__":
    main()
