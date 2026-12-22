import hashlib
import torch


def rng(seed):
    return torch.Generator().manual_seed(seed)


def generated(g, size, stress=False, length=512):
    def rand():
        return torch.rand((size, length), generator=g)
    def noise():
        return torch.randn((size, length), generator=g)
    # Unit = four log basis points. Independent innovations plus persistent and changing drifts.
    drift = torch.randn((size, (length+31)//32), generator=g).repeat_interleave(32, 1)[:, :length]
    scale = (.25 + rand() * 1.4)
    body = (.35 * drift + noise() * .8) * scale
    gap = noise() * (.04 + 1.7 * (rand() < .06))
    upper, lower = (noise().abs() * scale * .48 * (rand() > .25) for _ in range(2))
    if stress:
        body[:, :128] += .75
        body[:, 128:256] -= .75
        body[:, 256:320] *= .05
        gap[:, 64::121] += 5.
        gap[:, 127::121] -= 4.
        upper[:, 94::113] += 6.
        lower[:, 95::113] += 6.
    gap[:, 0] = 0
    return torch.stack((gap+body, gap, upper, lower), -1)


def digest(net):
    return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
