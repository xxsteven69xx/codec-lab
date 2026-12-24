"""Check the optional rolling cache against single-token inference across eviction."""
from contextlib import ExitStack

import torch

from codec import local
from novel import log
from prose_eval import Story
from stream_eval import hidden_states


@torch.no_grad()
def main():
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(7601)
    with ExitStack() as stack:
        s = Story(stack, local("folio.npz"), local("prose.model"), "hybrid", verify=True,
                  memory=local("folio-conditional.npz"))
        s.video.fixed_rows = 256
        w = s.model.window
        x = torch.randint(4, 8192, (1, w*2+19), device="cuda")
        for sinks in (0, 4):
            def batched(ids):
                return torch.cat([h for _, _, h in hidden_states(s, ids, str(sinks))], 1)
            full = batched(x)
            first = s.model(x[:, :w], s.ref.forward(s.model.codes(x[:, :w])), hidden=True)
            torch.testing.assert_close(first, full[:, :w], rtol=0, atol=2e-5)
            changed = x.clone()
            changed[:, w+63:] = 5
            if not torch.equal(batched(changed)[:, :w+63], full[:, :w+63]):
                raise ArithmeticError("Cache leaked an unseen token")
            # Independent chunking, with single-token updates on both sides
            # of the first eviction. Check every hidden coordinate.
            hist = torch.zeros((1, s.ref.history, s.model.channels), dtype=torch.int32, device="cuda")
            seq = [w-8]+[1]*31+[w-8, 4]
            cache = s.model.rolling(sinks)
            parts = []
            for t in x.split(seq, dim=1):
                f, hist = s.ref.forward(s.model.codes(t), hist)
                parts.append(s.model(t, f, cache, hidden=True))
                if cache.size > w-1 or any(k.size(2) != cache.size or v.size(2) != cache.size
                                          for k, v in cache.layers):
                    raise ArithmeticError("Invalid cache length")
            err = (torch.cat(parts, 1)-full).abs().max().item()
            if not err < .002 or cache.seen != x.size(1):
                raise ArithmeticError(f"Streaming output changed by {err}")
            log(test="rolling", sinks=sinks, length=cache.seen, window=w, coordinates=full.numel(),
                changed_future=x.size(1)-w-63, max_abs=err, errors=0)
        s.video.fixed_rows = 8
        r = s.generate("The rain was falling on the road. "*82, length=12, temperature=.75,
                       compare=True, sinks=4)
        if r["used_prompt_tokens"] <= w or r["processed_tokens"] != r["used_prompt_tokens"]+11:
            raise ArithmeticError("Long prompt lost or duplicated tokens")
        s.check()
        log(test="generation", prompt_tokens=r["used_prompt_tokens"], checked_tokens=r["checked_tokens"],
            memory_entries=r["memory_entries"], errors=0, counters=s.stats())


if __name__ == "__main__":
    main()
