"""Line-oriented demo worker inside the isolated Tower GPU container."""
from contextlib import ExitStack
import json
import sys
import time
import traceback

import torch
import torch.nn.functional as F
from codec import local
from digits import Digits
from gpu_digits import Engine, dirty
from language import Transformer, demo
from learned import av1_model
from lesson import lesson
from resident import Av1
from story_models import STORIES


def send(data):
    print(json.dumps(data, allow_nan=False, separators=(",", ":")), flush=True)


def center_drawing(x):
    """Like MNIST: fit the ink to 20 pixels and center its mass in the 28px frame."""
    a = x[0].float()
    axis = torch.arange(28, device=x.device, dtype=torch.float32)
    y, z = torch.meshgrid(axis, axis, indexing="ij")
    mass = a.sum().clamp_min(1)
    cy, cx = (a*y).sum()/mass, (a*z).sum()/mass
    def extent(v):
        present = v >= 24
        return axis.masked_fill(~present, -1).amax()-axis.masked_fill(~present, 28).amin()+1
    width = torch.maximum(extent(a.amax(0)), extent(a.amax(1)))
    scale = (width/20).clamp_min(.5)
    grid = torch.stack([(z-13.5)*scale+cx, (y-13.5)*scale+cy], dim=-1)/13.5-1.
    return F.grid_sample(a[None, None], grid[None], align_corners=True)[0].round().byte()


class Worker:
    def __init__(self):
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        self.stack = ExitStack()
        self.mode = None

    def switch(self, mode, memory=False):
        if (mode, memory) == self.mode:
            return
        # Keep the encoder session count bounded even when both panels are used.
        self.close()
        if mode == "text":
            self.lm = self.stack.enter_context(Transformer(local("textnet.npz")))
        elif mode in STORIES:
            from prose_eval import Story
            name, path = STORIES[mode]
            config = json.loads(local("stories.json").read_text())["models"][name]
            if memory and config["memory"] is None:
                raise ValueError("No trained memory for this checkpoint")
            recall = local(config["memory"]["file"]) if memory else None
            self.lm = Story(self.stack, local(name+".npz"), local("prose.model"), path, verify=True,
                            groups=4, native=True, tight=True, memory=recall)
            if self.lm.step != config["step"]:
                raise ValueError("Restage the current model catalog")
            # Keep one encoder session per channel width. The 35.8M model
            # uses widths 16 and 64 with memory; larger models share one.
            self.lm.video.fixed_rows = 8
        elif mode in ("mnist", "robust", "video", "learned", "tricodec"):
            self.learned = mode in ("video", "learned", "tricodec")
            model = "robust" if mode == "learned" else mode
            spec = json.loads(local("learned.json").read_text())
            self.preset = spec["taps"] if self.learned else [0, 8, 32]*2
            self.net = Engine(Digits.load(local(model+".npz")), self.stack,
                              threshold=spec["threshold"] if self.learned else 100, parallel=True)
            self.net.filter = self.stack.enter_context(Av1(local("identity-256-8.ivf")))
            self.configured = None
            self.sums = self.net.q1.view(256, 3, 256).sum(2, dtype=torch.int32)
        else:
            raise ValueError("Unknown model")
        self.mode = mode, memory

    @torch.no_grad()
    def digit(self, req):
        self.switch(req["model"])
        net = self.net
        taps = req.get("taps", self.preset)
        if taps != self.configured:
            self.packet = net.filter.configure(taps)
            self.taps = torch.tensor(taps, dtype=torch.float32, device="cuda")
            self.configured = list(taps)
        image = torch.tensor(req["pixels"], device="cuda", dtype=torch.uint8).reshape(1, 28, 28)
        if req.get("drawing"):
            image = center_drawing(image)
        noisy = dirty(image, req["seed"], req["noise"]/100)
        torch.cuda.synchronize()
        start = time.perf_counter()
        filtered = net.filtered(noisy.expand(64, -1, -1))
        # Put the comparison in the same ME submission. Pad the unused rows.
        x = net.features(torch.cat([noisy, filtered[:63]]))
        logits, first, last = net.forward(x)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-start)*1000
        net.check()
        # Read actual cost words from the motion buffers. All cross-checks
        # below and serialization of the visible data are outside timing.
        costs = net.costs(1)
        dots = (1024-costs//8+self.sums)//2
        gold, g1, g2 = net.forward(x, reference=True)
        blur = av1_model(noisy.expand(64, -1, -1), self.taps).byte()[0]
        if not (torch.equal(dots.sum(1), first[1]) and torch.equal(blur, filtered[0])
                and torch.equal(gold, logits) and torch.equal(g1, first) and torch.equal(g2, last)):
            raise ArithmeticError("Hardware and CUDA reference disagree")
        if net.hevc:
            hidden = net.last_hidden[1].byte()
            if not torch.equal(hidden, ((3*g1[1]+16)//32).clamp(0, 15)):
                raise ArithmeticError("HEVC and CUDA hidden activations differ")
        else:
            hidden = ((first[1].float()*net.s1+net.b1)/net.hs).round().clamp(0, 15).byte()
        return dict(backend="nvenc", ms=elapsed, raw=noisy.ravel().tolist(),
                    filtered=filtered[0].ravel().tolist(), scores=logits[:2].softmax(1).tolist(),
                    hidden=hidden.tolist(), sums=self.sums.tolist(), costs=costs.tolist(),
                    dots=dots.tolist(), bias=net.b1.tolist(), s1=net.s1, hs=net.hs,
                    nvenc_dots=sum(op.b*op.bits*op.k for op in net.layers),
                    submissions=len(net.layers), checked=64*266, checked_pixels=784,
                    taps=taps, tile=self.packet.hex(), threshold=net.threshold, hevc=net.hevc,
                    filter="custom" if "taps" in req else "learned" if self.learned else "blur")

    def __call__(self, req):
        if req["action"] == "digit":
            return self.digit(req)
        if req["action"] == "generate":
            model = req.get("model", "text")
            self.switch(model, req.get("memory", False))
            if model in STORIES:
                return self.lm.generate(req["prompt"], req["length"], req["seed"], req["temperature"],
                                        repetition=.13 if req["temperature"] else 0.,
                                        phrase=1.5 if req.get("avoid_repeat") else 0.,
                                        on_chunk=send if req.get("_stream") else None)
            return demo(self.lm, req["prompt"], req["length"], req["seed"], req["temperature"], 10)
        if req["action"] == "train":
            self.close()
            return lesson(req["seed"], req["steps"])
        raise ValueError("Unknown action")

    def close(self):
        self.mode = None
        self.stack.close()
        self.lm = self.net = None


if __name__ == "__main__":
    worker = Worker()
    try:
        for line in sys.stdin:
            try:
                answer = worker(json.loads(line))
                send(answer)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                print(json.dumps({"error": str(exc)}), flush=True)
                break
    finally:
        worker.close()
