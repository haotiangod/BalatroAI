"""Public Blue/Gold facts for a revision-5 policy. No simulation, seed, or future draw."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# Base blind chips for Purple and higher stakes, with the ante-zero fallback.
BASE_CHIPS = (100, 300, 1000, 3200, 9000, 25000, 60000, 110000, 200000)


def ladder():
    # Index 0 is the current ante. Row i carries the public remaining schedule
    # in chronological order, never the identity / multiplier of a future boss.
    out = np.zeros((9, 9, 4), dtype=np.float32)
    for current in range(9):
        for j, amount in enumerate(BASE_CHIPS[current:]):
            out[current, j] = (*[np.log2(1 + amount * m)/16 for m in (1, 1.5, 2)],
                               np.log2(amount/BASE_CHIPS[current])/16)
    return torch.tensor(out.reshape(9, -1))


def zero_linear(src, dst):
    layer = nn.Linear(src, dst, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


class RuleInputs(nn.Module):
    def __init__(self, be, width):
        super().__init__()
        keys = be.catalog_keys()
        vk = [k for k in keys if k.startswith("v_")]
        tk = be.tag_keys()
        v, vc = be.desc_voucher()
        tags, tc = be.desc_tag()
        if len(vk) != 32 or v.shape != (33, 37) or tags.shape != (24, 35):
            raise ValueError("Unexpected engine tables")
        v = torch.tensor(v[1:], dtype=torch.float32)
        family = v[:, [i for i, k in enumerate(vc) if k.startswith("v_family_")]]
        tier = v[:, vc.index("v_tier2")]
        if (not torch.equal(family[::2], torch.eye(16)) or not torch.equal(family[1::2], torch.eye(16))
                or not torch.equal(tier, torch.arange(32) % 2)
                or v[vk.index("v_hieroglyph"), vc.index("v_hands")] >= 0):
            raise ValueError("Unexpected family or content order")
        # First 37 fields describe immediate effects. The second 37 describe
        # the upper voucher that a lower one makes eligible, never a promised draw.
        upper = torch.zeros_like(v)
        upper[::2] = v[1::2]
        encoded = torch.cat((v, upper), 1)
        bank = torch.zeros(len(keys), encoded.size(1))
        bank[[keys.index(k) for k in vk]] = encoded
        self.register_buffer("catalog", bank)
        self.register_buffer("owned", encoded)
        self.register_buffer("schedule", ladder())
        self.register_buffer("tags", torch.tensor(tags, dtype=torch.float32))
        self.vtag = tk.index("tag_voucher")
        self.sale = vk.index("v_clearance_sale")
        self.liquid = vk.index("v_liquidation")
        if tags[self.vtag, tc.index("tt_voucher_add")] != 1 or tags[tk.index("tag_coupon"), tc.index("tf_shop_free")] != 1:
            raise ValueError("Wrong shop-tag mapping")
        # All new contributions initially zero. Keep existing parameters in
        # their original order so that the Adam state can be continued by ID.
        self.to_global = nn.Sequential(nn.Linear(36 + 3 + 3*35 + 74 + 7, 96),
                                       nn.GELU(), zero_linear(96, width))
        self.to_shop = nn.Sequential(nn.Linear(74 + 3, 48, bias=False), nn.GELU(), zero_linear(48, width))

    def features(self, obs):
        g = obs["global"].float()
        a = (g[:, 17] * 8).round().long().clamp(0, 8)
        scores = F.embedding(a, self.schedule)
        # Columns 7..9 use the actual public boss, including large/small bosses.
        requirements = obs["g_pv"][:, 7:10].float()
        held = g[:, 129:161]
        counts = g[:, 161:233].reshape(-1, 3, 24)
        # Exact visible shop prices are used below. Before the shop only the
        # discounted base price is known. Cash at choice is not cash after a win.
        funds = g[:, 21:23].clamp(-20, 20)
        amount = (torch.exp2(funds.abs())-1) * funds.sign()
        spend = (amount[:, :1] - amount[:, 1:2]).round()
        price = (10 - 3*held[:, self.sale:self.sale+1] - 2*held[:, self.liquid:self.liquid+1])
        gap = ((spend - price)/10).clamp(-2, 2)
        visible = counts[:, :, self.vtag]
        budget = torch.cat([price/10, visible * (price/10), visible * gap], 1)
        context = torch.cat((scores, requirements, (counts @ self.tags).flatten(1),
                             held @ self.owned, budget), 1)
        ids = obs["shop_id"]
        shop = obs["shop"].float()
        voucher = shop[:, :, 4:5]
        cost = (torch.exp2(shop[:, :, 6:7].clamp(0, 20)) - 1).round()
        left = spend.unsqueeze(1) - cost
        info = torch.cat((F.embedding(ids, self.catalog), cost/10, (left/10).clamp(-2, 2),
                          (left >= 0).float()), 2) * voucher
        return context, info

    def forward(self, obs):
        context, info = self.features(obs)
        return self.to_global(context).unsqueeze(1), self.to_shop(info)
