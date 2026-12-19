"""Build the Chinese evidence index from local reports. Does not import a game or model."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parent
FORK = ROOT.parent/"work/Forkei-BalatroAI"
GAME = Path("C:/Program Files (x86)/Steam/steamapps/common/Balatro/Balatro.exe")
EPS = 1e-4
WEIGHTS = {
    "main":"bc6c931cb4bf8ef82b819e4b87fba9b04ad0a6755150634514aa0767ebfd3e6a",
    "night":"d02f755726eeea26ffaa01f4bde26016954b0a75fd326d6e0a33308f6c80b4ac",
}
FILES = {"catalog":"catalog-1219/report", "special":"special-1219/report",
         "knowledge":"knowledge-1219/report", "shop":"knowledge-1219/shop"}
RANKS = [str(x) for x in range(2,11)]+list("JQKA")
SUITS = dict(Spades="黑桃", Hearts="红桃", Clubs="梅花", Diamonds="方片")
STAKE = "white red green black blue purple orange gold".split()
HAND = dict(FlushFive="同花五条",FlushHouse="同花葫芦",FiveOfAKind="五条",StraightFlush="同花顺",
            FourOfAKind="四条",FullHouse="葫芦",Flush="同花",Straight="顺子",
            ThreeOfAKind="三条",TwoPair="两对",Pair="对子",HighCard="高牌")
LEGEND = {
    "j_caino":("canio_scales_only_for_destroyed_faces","每销毁一张人头牌，乘数增加 1。销毁 Q 和 J 后从 ×1 到 ×3"),
    "j_triboulet":("triboulet_triggers_only_on_scored_kings_and_queens","每张参与计分的 Q 或 K 使倍率翻倍。单出 Q 预览 15→30，A 保持 16"),
    "j_yorick":("yorick_counts_discarded_cards_and_carries_over","累计每弃 23 张，乘数增加 1。按张计数，余量记在筹码列"),
    "j_chicot":("chicot_disables_the_needle_on_blind_selection","选中 Boss 时禁用其能力。对针保留蓝牌的 5 次出牌"),
    "j_perkeo":("perkeo_copies_a_negative_consumable_on_end_shop_only","离店时随机复制一张持有的消耗牌，副本为负片"),
}
SPECTRAL = {
    "c_familiar":"随机销毁一张手牌，加入三张增强人头牌",
    "c_grim":"随机销毁一张手牌，加入两张增强 A",
    "c_incantation":"随机销毁一张手牌，加入四张增强数字牌",
    "c_talisman":"为目标牌加金色蜡封",
    "c_aura":"为无版本目标随机加闪箔、镭射或多彩",
    "c_wraith":"生成一张稀有小丑，现金归零",
    "c_sigil":"全部手牌变为同一随机花色",
    "c_ouija":"全部手牌变为同一随机点数，手牌上限减 1",
    "c_ectoplasm":"随机给无版本小丑加负片，前两次分别减 1、2 手牌上限",
    "c_immolate":"随机销毁五张手牌，获得 20 元",
    "c_ankh":"随机复制一张小丑，副本去负片，销毁其余可销毁小丑",
    "c_deja_vu":"为目标牌加红色蜡封",
    "c_hex":"随机给无版本小丑加多彩，销毁其余可销毁小丑",
    "c_trance":"为目标牌加蓝色蜡封",
    "c_medium":"为目标牌加紫色蜡封",
    "c_cryptid":"复制目标手牌两次，保留强化、版本和蜡封",
    "c_soul":"生成一张传奇小丑，描述表未明确传奇稀有度",
    "c_black_hole":"全部十二种牌型各升一级",
}
ACTION = ("选盲","跳盲","出牌","弃牌","出售小丑","出售消耗牌","使用消耗牌","移动小丑",
          "购买","购买并使用","刷新商店","开包","从包中选牌","跳过包","兑现回合收入","离店",
          "交换手牌","重抽 Boss","跨窗口换入手牌")
NO, YES, STATIC = "—", "✓", "字段"


def names(game=GAME):
    """Read names only. Never execute the binary or extract game files."""
    with zipfile.ZipFile(game) as archive:
        text = archive.read("localization/zh_CN.lua").decode("utf8")
    labels = dict(re.findall(r'(\w+)\s*=\s*\{\s*name\s*=\s*["\x27]([^"\x27\n]+)',text))
    labels.update(re.findall(r'(c_\w+_1)\s*=\s*["\x27]([^"\x27\n]+)',text))
    return labels


def inventory():
    src = FORK/"engine/src"
    content = (src/"content.rs").read_text(encoding="utf8")
    item = (src/"item_gen.rs").read_text(encoding="utf8")
    def section(text,name):
        return text.split("pub static "+name+":",1)[1].split("];",1)[0]
    groups = {k:re.findall(r'key: "(\w+)"',section(content,k)) for k in
              ("JOKERS","TAROTS","PLANETS","SPECTRALS","VOUCHERS","BLINDS","TAGS","BACKS","EDITIONS","ENHANCEMENTS")}
    groups["BOOSTERS"] = re.findall(r'key: "(\w+)"',section(item,"BOOSTERS"))
    groups["CHALLENGES"] = re.findall(r'ChallengeDef\s*\{\s*id: "(\w+)"',
        (src/"challenge_data.rs").read_text(encoding="utf8"))
    actions = (FORK/"engine-py/src/lib.rs").read_text(encoding="utf8").split('"ACTION_TYPES",',1)[1]
    groups["ACTIONS"] = re.findall(r'"(\w+)"',actions.split("]",1)[0])
    for (k,keys),n in zip(groups.items(),(150,22,12,18,32,30,24,16,5,8,32,20,19),strict=True):
        if not len(set(keys))==len(keys)==n:
            raise ValueError(f"{k} changed: {len(keys)}")
    if set(groups["SPECTRALS"])!=set(SPECTRAL):
        raise ValueError("spectral keys changed")
    return groups,dict(re.findall(r'\("(v_\w+)", "(v_\w+)"\)',item.split("pub const VOUCHER_REQUIRES:",1)[1].split("];",1)[0]))


def reports(folder=ROOT/"output"):
    data = {}
    for name,filename in FILES.items():
        path = folder/(filename+".json")
        doc = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        for model,digest in WEIGHTS.items():
            if doc and doc["models"][model]["sha256"]!=digest:
                raise ValueError(f"{filename} does not match {model}")
        data[name] = doc
    return data


def passed(folder=ROOT/"output"):
    """Require a named Rust test and recorded success, never a source file alone."""
    path = folder/"paired-1219-rust.log"
    log = path.read_text(encoding="utf8",errors="replace") if path.exists() else ""
    ok = set(re.findall(r"^test (\w+) \.\.\. ok\s*$",log,re.M))
    record = (ROOT/"CONTENT_2026-12-19.md").read_text(encoding="utf8")
    result = set()
    for suite in ("content_coverage","consumable_coverage","rev5_env","manual_order"):
        file = FORK/"engine-py/tests"/(suite+".rs")
        if not file.exists():
            continue
        functions = set(re.findall(r"#\[test\]\s*fn (\w+)\(",file.read_text(encoding="utf8")))
        if suite=="content_coverage" and len(functions)==16 and "content_coverage.rs` 的 16 项均通过" in record:
            result.update(functions)
        result.update(functions & ok)
    return result


def index(rows):
    result = {r["key"]:r for r in rows}
    if len(result)!=len(rows):
        raise ValueError("ambiguous report key")
    return result


def mark(delta,changed=False):
    if delta is None:
        return NO
    if not math.isfinite(delta):
        raise ValueError("nonfinite sensitivity")
    return (YES if abs(delta)>EPS else "≤")+("↻" if changed else "")


def direct(row):
    return tuple(mark(row.get(m,{}).get("abs_delta_logp"),row.get(m,{}).get("greedy_changed")) for m in WEIGHTS)


def intervention(row,field):
    out = []
    for m in WEIGHTS:
        test = row.get(m,{}).get("ablations",{}).get(field,{})
        out.append(mark(test.get("delta"),test.get("greedy_changed")) if test.get("changed_input") else NO)
    return tuple(out)


def aggregate(rows,delta):
    def measure(m):
        values = [delta(row,m) for row in rows]
        used = [mark(v) for v in values if v is not None]
        return f"{used.count(YES)}/{len(used)}" if used else NO
    return tuple(measure(m) for m in WEIGHTS)


@dataclass
class Table:
    title: str
    explanation: str
    rows: list

    def add(self,label,key,test=False,seen=NO,scores=(NO,NO),note=""):
        self.rows.append((label,key,YES if test else NO,seen,*scores,NO,note or NO))

    def render(self):
        return [f"## {self.title}（{len(self.rows)}）","",self.explanation,"",
                "| 中文条目 | 键或字段 | 引擎单例结算 | 身份可见 | 主敏感 | 夜敏感 | 策略会用 | 核验范围 |",
                "|---|---|:---:|:---:|:---:|:---:|:---:|---|",
                *["| "+" | ".join([a,f"`{b}`",*rest])+" |" for a,b,*rest in self.rows],""]


def sections(labels,data,ok):
    groups,requires = inventory()
    cat,spec,know,shop = (data[k] for k in FILES)
    tables = []
    def table(title,about):
        t = Table(title,about,[])
        tables.append(t)
        return t
    def test(name):
        return name in ok
    def known(group,key):
        rows = [index(know.get("models",{}).get(m,{}).get("probes",{}).get(group,{}).get("rows",[])).get(key,{})
                for m in WEIGHTS]
        metric = "abs_delta_logp" if group=="tarot" else "abs_delta_skip_log_odds"
        scores = tuple(mark(r.get(metric),r.get("changed")) for r in rows)
        return (YES if all(rows) else NO),scores

    jokers = index(cat.get("jokers",[]))
    for rare in (True,False):
        t = table("传奇小丑" if rare else "其余小丑",
                  "按小丑 ID 遮挡，比较原动作。结算列只列已核过的具体能力。"
                  +("版本与触发后状态另列。" if rare else "引擎能创建这些小丑，尚未据此核定每项能力。"))
        for k in groups["JOKERS"]:
            if (k in LEGEND)!=rare:
                continue
            row = jokers.get(k,{})
            fn,detail = LEGEND.get(k,("", ""))
            if not detail and row:
                detail = f"目录 ID {row['id']}，稀有度 {int(row['token'][1])}"
            if k=="j_joker":
                fn,detail = "editions_affect_visible_tokens_scoring_and_slots","普通版单出 3，8 × 5 = 40"
            if k=="j_duo":
                fn,detail = "pinned_slots_and_joker_score_order","对子中交换加倍率与乘倍率小丑，实得分变化"
            t.add(labels[k],k,test(fn),YES if row.get("identity_confirmed") else NO,direct(row),detail)

    t = table("传奇触发前后","按行遮掉指定动态字段。特里布莱测的是身份，帕奇欧测的是已生成副本的负片标记。")
    details = {("j_caino",11):"销毁 Q 和 J 后的乘数",("j_yorick",12):"距离升级还差 3 张",
               ("j_yorick",11):"累计弃 23 张后的乘数",("j_chicot",276):"围墙已禁用",
               ("j_triboulet",0):"小丑 ID，单出 Q 与 A 对照",("j_perkeo",1):"离店后第二张隐者的负片位"}
    for (k,col),note in details.items():
        row = next((r for r in spec.get("dynamic",[]) if r["key"]==k and r["column"]==col),{})
        identifier = f"{row['field']}[{col}]" if row else k
        if row and row["field"] in ("jokers","consumables"):
            identifier = f"{row['field']}[{row.get('slot',0)},{col}]"
        t.add(labels[k],identifier,test(LEGEND[k][0]),YES if row else NO,
              intervention(row,"dynamic"),note)

    t = table("幻灵牌","库存 ID 遮挡。使用与出售的对数概率比包含指定目标，需手牌目标时固定为槽 0。"
              "六维通用效果只编码移除、增加、升级、给钱、金额和是否需要目标。")
    spectral = index(spec.get("spectral",{}).get("rows",[]))
    for k in groups["SPECTRALS"]:
        row = spectral.get(k,{})
        note = SPECTRAL[k]+("。六维全零" if row and not any(row["effect"]) else "")
        t.add(labels[k],k,test("spectral_inventory_actions_change_the_game_for_every_key"),
              YES if row.get("id") else NO,intervention(row,"consumables_id"),note)

    t = table("塔罗牌","遮持有 ID，比较原动作。可选描述表里女祭司和皇帝相同。愚者需要上一张使用记录，默认 v5 未开启。")
    for k in groups["TAROTS"]:
        note = {"c_fool":"隐者和节制使用顺序不同，原观测可相同","c_death":"两种点选顺序均测",
                "c_hermit":"负余额、正常翻倍和增量上限","c_temperance":"总卖价与 50 元上限",
                "c_wheel_of_fortune":"分别核成功与失败","c_high_priestess":"按空槽生成星球牌",
                "c_emperor":"按空槽生成塔罗牌","c_magician":"转成幸运牌","c_empress":"转成倍率牌",
                "c_heirophant":"转成奖励牌","c_lovers":"转成万能牌","c_chariot":"转成钢铁牌",
                "c_justice":"转成玻璃牌","c_devil":"转成黄金牌","c_tower":"转成石头牌",
                "c_hanged_man":"销毁两个指定目标","c_strength":"A 转 2、K 转 A",
                "c_star":"转为方片","c_moon":"转为梅花","c_sun":"转为红桃","c_world":"转为黑桃",
                "c_judgement":"生成一张非传奇小丑"}.get(k,"")
        t.add(labels[k],k,test("all_tarots_have_a_settlement_case"),*known("tarot",k),note)

    t = table("星球牌","遮持有 ID，比较原动作。另在快照之后使用星球，核对改变的等级。共用同一组基础效果值。")
    planets = index(cat.get("planets",[]))
    for k in groups["PLANETS"]:
        r = planets.get(k,{})
        t.add(labels[k],k,test("each_planet_upgrades_only_its_hand_and_changes_the_actual_score"),
              YES if r.get("identity_confirmed") else NO,direct(r),HAND.get(r.get("levelled_hand"),""))
    t = table("牌型","每个牌型的等级、基础筹码及倍率占据固定位置。星球 ID 的敏感性不转记到升级后的牌型。")
    for i,(k,name) in enumerate(HAND.items()):
        src = next((key for key,row in planets.items() if row["levelled_hand"]==k),None)
        t.add(name,k,test("each_planet_upgrades_only_its_hand_and_changes_the_actual_score"),YES if src else STATIC,
              note=f"global[{57+6*i}] 等级"+("，"+labels[src] if src else ""))

    for group,title,keys,what in (
        ("ranks","基础点数",RANKS,"仅遮一张牌的点数"),
        ("suits","基础花色",SUITS,"仅遮一张牌的花色"),
        ("cards","基础扑克牌",[s+"_"+r for s in SUITS for r in RANKS],"同时遮同一张牌的点数与花色")):
        t = table(title,what+"。按固定顺序收集每个可打出的公开牌面，保留预览。其他测试用过某点数或花色不计为整张牌的结算验证。")
        entries = index(cat.get(group,[]))
        for key in keys:
            row = entries.get(key,{})
            name = SUITS.get(key,key)
            if group=="cards":
                suit,rank = key.split("_")
                name = SUITS[suit]+rank
            t.add(name,key,False,YES if row.get("identity_confirmed") else NO,direct(row),
                  f"手牌槽 {row['slot']}" if row else "")
    t = table("小丑版本","各版本在五种传奇上分别遮版本码，统计单出 Q 相对 A 的对数概率比变化。基础版为零，无有效遮挡。结算用普通小丑单出 3。")
    editions_ok = test("editions_affect_visible_tokens_scoring_and_slots")
    def rate(rows,field):
        def delta(r,m):
            x = r.get(m,{}).get("ablations",{}).get(field,{})
            return x.get("delta") if x.get("changed_input") else None
        return aggregate(rows,delta)
    for k,points in zip(groups["EDITIONS"],(40,290,120,60,40),strict=True):
        variants = [r for r in spec.get("legendary",[]) if r["edition"]==k[2:]]
        t.add(labels[k],k,editions_ok,YES if variants or editions_ok else STATIC,
              rate(variants,"joker_edition"),f"单例 {points} 分"+("，槽位 5→6" if k=="e_negative" else ""))

    modifiers = spec.get("hand",[])
    for category,title,keys in (("edition","扑克牌版本",groups["EDITIONS"][:4]),
                               ("enhancement","扑克牌增强",groups["ENHANCEMENTS"]),
                               ("seal","蜡封",["gold_seal","red_seal","blue_seal","purple_seal"])):
        t = table(title,"遮手牌槽 0 的对应修饰，比较打出与弃掉该张牌的对数概率比。"
                  +("已核印上蜡封，未据此勾选蜡封后续收益。" if category=="seal" else "右列为预览，结算另查实得结果。"))
        for k in keys:
            token = k.removeprefix("e_").removesuffix("_seal")
            r = next((x for x in modifiers if x["family"]==category and x["key"]==token),{})
            done = (editions_ok if category=="edition" else
                    test("tarot_enhancements_change_the_next_play_or_round_payout") if category=="enhancement" else False)
            note = f"单出预览 {r['plain']['score']}→{r['modified']['score']}" if r else ""
            if k=="e_base":
                note = "普通牌为零值对照"
            if category=="seal":
                note = "赋予方式为"+labels[r["setup_card"]] if r else ""
            if k=="m_lucky":
                note += "，有随机标记"
            t.add(labels[k],k,done,YES if r or (k=="e_base" and modifiers) else STATIC,
                  intervention(r,"modifier"),note)
    stickers = test("sticker_dynamics_and_visible_state")
    t = table("贴纸与负片消耗牌","局内状态与跨局通关记录分开。负片副本测离店后第二张消耗牌的负片位。")
    for k,note in (("eternal","不可出售"),("perishable","剩余一回合，结算后失效"),("rental","购价 1 元，回合扣 3 元")):
        t.add(labels[k],k,stickers,YES if stickers else STATIC,note=note)
    perkeo = next((r for r in spec.get("dynamic",[]) if r["key"]=="j_perkeo"),{})
    t.add(labels["e_negative_consumable"]+"消耗牌","e_negative_consumable",test(LEGEND["j_perkeo"][0]),
          YES if perkeo else STATIC,intervention(perkeo,"dynamic"),"帕奇欧副本增加一个槽位，用掉后恢复")
    t = table("通关标贴","原版有跨局收集记录。此处 Full 只代表开放内容池，未提供每张小丑通关过的最高赌注。")
    for color in STAKE:
        k = color+"_sticker"
        t.add(labels[k],k,note="跨局档案")

    t = table("优惠券","遮已兑券位，比较跳盲与选盲。用开局配置持券，未模拟每一项购买。上位券另核入池前置，该核验不替代兑换效果。")
    for k in groups["VOUCHERS"]:
        found,scores = known("voucher",k)
        detail = "前置为"+labels[requires[k]] if k in requires else "基础券"
        offers = shop.get("vouchers",{}).get(k,0)
        if offers:
            detail += f"，另有 {offers} 个可买样本"
        boss = k in ("v_directors_cut","v_retcon")
        t.add(labels[k],k,boss and test("the_boss_reroll_action_is_legal_exactly_when_the_button_is"),
              found,scores,detail+("，已核重抽" if boss else ""))
    t = table("跳盲标签","在相同小盲选择画面合成替换标签。比较跳盲相对选盲的对数概率，保留其他输入。无真实领取或兑现证据。")
    for k in groups["TAGS"]:
        visible,scores = known("tag",k)
        t.add(labels[k],k,seen="合成" if visible==YES else NO,scores=scores,
              note="同时遮牌型目标" if k=="tag_orbital" else "")
    t = table("小盲、大盲和 Boss","Boss 使用指定敌人的开局，遮公开 Boss ID 后比较跳盲和选盲。未据此推断面对该 Boss 时的表现。")
    for k in groups["BLINDS"]:
        if k in ("bl_small","bl_big"):
            t.add(labels[k],k,k=="bl_small" and test("blue_stake_ladder_and_shop_flags"),STATIC,
                  note="已核起始奖金" if k=="bl_small" else "有盲注类型及门槛字段")
            continue
        fn,note = {
            "bl_needle":(LEGEND["j_chicot"][0],"对照中只可出牌一次，希科禁用后为五次"),
            "bl_psychic":("the_psychic_allows_short_plays_for_zero_points","可提交短手，预览标记拒绝"),
            "bl_final_acorn":("","已核遮挡小丑次序与预览，未核全套结算"),
            "bl_wall":("","另见希科禁用位"),
        }.get(k,("",""))
        t.add(labels[k],k,test(fn),*known("boss",k),note)
    t = table("补充包","逐个保留原版 32 个包键。同类同规格可能只有外观差别。开启时的包 ID 和内容 ID 各有字段，未逐键开包验证。")
    for k in groups["BOOSTERS"]:
        family,num = k.rsplit("_",1)
        t.add(labels[family]+" "+num,k,seen=STATIC,note="global_ids[3]、pack_id")

    t = table("牌组","15 个常规牌组另有独热位置，挑战牌组不占第 16 位。逐套重置核对配置，只有核过具体机制才勾结算。")
    for k in groups["BACKS"]:
        t.add(labels[k],k,k=="b_blue" and test("blue_stake_ladder_and_shop_flags"),
              STATIC if k!="b_challenge" else NO,
              note="起始五次出牌" if k=="b_blue" else "挑战专用" if k=="b_challenge" else "仅核重置")
    t = table("八档赌注","逐注检查蓝牌开局、出牌与弃牌、奖金、分数曲线和贴纸开关。未做贴纸出现频率估计。")
    for c,note in zip(STAKE,("起始 5 出 3 弃","小盲基础奖金为零","第八底注基础分 10 万","永恒开关",
                              "起始 5 出 2 弃","第八底注基础分 20 万","易腐开关","租用开关"),strict=True):
        k = "stake_"+c
        t.add(labels[k],k,test("blue_stake_ladder_and_shop_flags"),STATIC,note=note)
    t = table("挑战","20 个挑战均有建局检查，挑战牌组和白注与常规蓝金分开。未见挑战名字或编号直接作为独立输入。")
    for k in groups["CHALLENGES"]:
        t.add(labels[k],k,note="仅核建局和配置")

    t = table("动作","按引擎编号排列。合法掩码只表示此刻能否操作。这里没有单独遮动作通道测权重，也不按可用性推断策略水平。")
    actions = {
        0:("blue_stake_ladder_and_shop_flags","所选盲注发牌"),
        2:("editions_affect_visible_tokens_scoring_and_slots","实得分随版本改变"),
        3:(LEGEND["j_yorick"][0],"按弃牌张数更新倒计时"),
        4:("","永恒小丑不可卖，未据此勾出售到账"),
        6:("spectral_inventory_actions_change_the_game_for_every_key","十八张幻灵的库存路径"),
        7:("pinned_slots_and_joker_score_order","顺序影响实得分"),
        8:("shop_playing_cards_show_rank_suit_enhancement_and_edition","商店扑克牌购买"),
        12:("aura_pack_pick_attempt_does_not_spend_a_choice_on_a_hidden_miss","光环命中与隐藏版本不命中"),
        14:(LEGEND["j_perkeo"][0],"只核进入商店并保留消耗牌"),
        15:(LEGEND["j_perkeo"][0],"帕奇欧复制时机"),
        16:("swap_is_optional_bounded_and_changes_the_actual_play","须开启手牌移动预算"),
        17:("the_boss_reroll_action_is_legal_exactly_when_the_button_is","核费用和次数"),
        18:("mapped_swap_and_mixed_moves_cannot_replenish_each_other","窗外槽映射和移动预算"),
    }
    for i,(k,label) in enumerate(zip(groups["ACTIONS"],ACTION,strict=True)):
        fn,note = actions.get(i,("",""))
        t.add(f"{i} {label}",k,test(fn),STATIC,note=note)

    t = table("商店与经济","商店取公开档案全部同时可买主券、可离店的样本。"
              + (f"共 {shop['selected']} 行，覆盖 {len(shop['vouchers'])} 种券，"
                 f"{shop['prices'].get('10',0)} 行售价 10 元，{shop['prices'].get('7',0)} 行售价 7 元。" if shop else "")+
              "比较买指定主券相对离店的对数概率。原始合法掩码、信用额度、其他价格和利息线索仍保留。")
    observations = shop.get("rows",[])
    for title,key,field in (("主券售价","shop[6,6]","price"),("手头现金","global[21]","cash"),
                            ("货位券种","shop_id[6]","shop_id"),("全局券种","global_ids[2]","global_voucher_id"),
                            ("两处券种合遮","shop_id + global_ids","both_ids")):
        measure = aggregate(observations,lambda r,m:r[m][field]-r[m]["base"])
        flips = [sum((r[m][field]>0)!=(r[m]["base"]>0) for r in observations) for m in WEIGHTS]
        t.add(title,key,False,YES if observations else NO,measure,
              f"买券与离店相对顺序翻转，主 {flips[0]}、夜 {flips[1]}" if observations else "")
    money = [know.get("models",{}).get(m,{}).get("probes",{}).get("money",{}).get("rows",[]) for m in WEIGHTS]
    money_scores = tuple(f"{sum(r['abs_delta_skip_log_odds']>EPS for r in batch)}/{len(batch)}"
                         if batch else NO for batch in money)
    t.add("选盲时现金","global[21]",seen=YES if all(money) else NO,scores=money_scores,
          note="另测 12 档跳盲与选盲，0 元档本就为零")
    for title,key,note in (
        ("信用下限","global[22]","可支付额要扣除破产线"),
        ("利息、上限与档位","global[23:26]","当前能获得的档位"),
        ("刷新费用及免费次数","global[37:39]","本次刷新"),
        ("卖价","jokers[:,2], consumables[:,2]","分别记录小丑和消耗牌"),
        ("待领回合收入","global[267]","结算画面"),
        ("预估收入","g_x[18]","按公开状态推算"),
        ("距下一档利息和超上限金额","g_x[19:21]","未测利息规划"),
        ("应付租金","g_x[21]","已核租用小丑结算扣款")):
        t.add(title,key,key=="g_x[21]" and stickers,STATIC,note=note)
    t = table("分数、资源与公开历史","分数预览合遮统计 25 个传奇版本局面和 15 个手牌修饰局面。"
              "单独一行的敏感性不外推到每个分量。预览与随机结算可能不同。")
    combined = spec.get("legendary",[])+modifiers
    t.add("分数预览合遮","sub_play + 部分 g_pv",False,YES if combined else NO,rate(combined,"score_preview"),
          "清空全部单手候选预览和汇总第 0、1、2、5、6 列")
    for title,key,note in (
        ("筹码与倍率实得分","筹码 × 倍率","升级前后逐种牌型对照"),
        ("当前盲注门槛","global[13]","计入盲注系数"),
        ("回合累计与进度","global[15:17]","回合得分、目标完成比例"),
        ("底注、回合与通关目标","global[17:21]","目标与当前进度"),
        ("剩余出牌和弃牌","global[26:28]","蓝牌按注核开局次数"),
        ("槽位及已用数量","global[28:35]","手牌、小丑、消耗牌"),
        ("牌堆与弃牌数量","global[35:37]","只读公开统计"),
        ("剩余与已见弃牌组成","deck_remaining, g_r5[64:]","不提供牌堆顺序"),
        ("牌型、得分、筹码、倍率预览","sub_play[:,1:5]","按合法出牌子集计算"),
        ("预计金钱和参与计分张数","sub_play[:,5:8]","含出牌张数"),
        ("过线、拒绝和随机性","sub_play[:,8:12]","含公牛清零提示"),
        ("剩余分与每手机会","g_pv[3:5]","按剩余出牌次数折算"),
        ("三盲基础需求","g_pv[7:10]","小盲、大盲、Boss"),
        ("Boss 触发、失效与限制","global[275:285], [331:344]","独立于 Boss 名称"),
        ("持有与可选标签","global[161:233]","已持有、小盲、大盲分区"),
        ("解锁与发现","global[285:331], g_r5[0:21]","全解锁仍受局内条件限制")):
        settled = (title=="筹码与倍率实得分" and test("each_planet_upgrades_only_its_hand_and_changes_the_actual_score")
                   or title=="剩余出牌和弃牌" and test("blue_stake_ladder_and_shop_flags"))
        t.add(title,key,settled,STATIC,note=note)
    history = know.get("fool_with_history",{})
    t.add("上次使用的塔罗或星球","g_r5[51:63]",test("last_tarot_planet_tracks_use_and_resets_without_changing_the_fool"),
          "可选" if history.get("only_history_changed") else NO,
          note="默认关闭，开启后可区分节制和隐者。冻结权重未用新含义训练")
    return tables


def generate():
    data = reports()
    tables = sections(names(),data,passed())
    lines = [
        "# 小丑牌知识核验清单","",
        "**两份历史权重均不能据此认定掌握全部规则。** 当前清单从已存报告生成，旧权重不再加载。 这里按原版 1.0.1o 的项目目录逐项核对。"
        "同一张卡的身份、动态状态、版本和触发效果分开记录，不把行数相加当成知识覆盖率。","",
        "## 先看证据","",
        "| 范围 | 条目数 | 引擎单例结算 | 实测可见 | 主敏感 | 夜敏感 | 策略会用 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i,t in enumerate(tables):
        counts = [sum(r[j].startswith(YES) for r in t.rows) for j in (2,3,4,5,6)]
        for j in (4,5):
            if any("/" in row[j] for row in t.rows):
                counts[j-2] = "分项见表"
        lines.append(f"| [{t.title}](#part-{i+1}) | {len(t.rows)} | "+" | ".join(map(str,counts))+" |")
    lines += [
        "",
        "汇总只数下表明确勾选的行。0 表示没有取得对应证据，不能推出模型不会。标签的敏感性仅来自合成输入。","",
        "**组合核验**　[只留三张 Q 的 64 种顺序](HELD_ORDER_2026-12-20.md)已核对射月、哑剧演员、致胜之拳、钢铁与红印。"
        "无红印的 8 种布局另核对了 v5 策略分数输入。组合验证单列，不计入单卡或策略掌握统计。","",
        "- **引擎单例结算**　✓ 表示至少一次指定结果有断言并通过。仅建局、注册、预览、入池或看到可用动作均不自动勾选。"
        "组合、随机分支和原版逐帧对照仍需另测。",
        "- **身份可见**　✓ 表示真实引擎构造的局面或归档中核到对应输入。字段表示源码定义的通道。合成表示只在替换后的输入测过。"
        "牌面只在正面可见时核对。动作列的字段指合法动作掩码。",
        "- **主敏感、夜敏感**　✓ 表示绝对变化严格大于 0.0001，≤ 表示测过但未过线，↻ 表示完整贪心动作改变。"
        "分数形式为过线数 / 有效遮挡数。— 表示缺测、没有有效变化可测或证据不足。",
        "- **策略会用**　需要独立局面中对触发条件、目标和后续收益的行为证据。当前没有达到该标准的逐项实验，整列保留。"
        "不把模拟规则、人工指定的动作或静态描述写成训练答案。","",
        "## 阅读边界","",
        "默认按蓝色牌组、金注、全解锁、v5 构造固定公开输入。动作掩码和未遮字段保留，因此预览、价格、利息档或其他状态可能间接提示答案。"
        "置零会产生不常见输入。除另有说明，按每个键一个固定局面处理，比较原完整动作的对数概率。"
        "两份冻结权重均未接入可选规则分支或整张描述表。没有执行模型动作、更新权重或测胜率。","",
        "当两种动作竞争时，比较两者对数概率之差的变化。幻灵牌比较使用与出售，小丑版本比较单出 Q 与 A，手牌修饰比较出与弃，"
        "标签、Boss、已兑券比较跳盲与选盲，商店比较买券与离店。各组检验问题不同，数值不作横向排名。","",
    ]
    missing = [FILES[k] for k,v in data.items() if not v]
    if missing:
        lines += ["**缺少报告**　"+"、".join(missing)+"。相关权重列留空。",""]
    for i,t in enumerate(tables):
        lines += [f'<a id="part-{i+1}"></a>',""]+t.render()
    lines += [
        "## 复核路径","",
        f"- 主权重 SHA-256 为 `{WEIGHTS['main']}`，夜训权重为 `{WEIGHTS['night']}`。",
        "- 基础目录 `output/catalog-1219/report.json` 按英文键查找，来自 [catalog_probe.py](catalog_probe.py)。"
        "小丑、星球、点数、花色和 52 张牌的完整动作及遮挡前后原动作概率均可逐项复查。",
        "- 幻灵、传奇与修饰 `output/special-1219/report.json` 来自 [special_knowledge.py](special_knowledge.py)。"
        "传奇表按目录 ID 测原动作，版本表和动态表另用各自的指定字段。",
        "- 塔罗、已兑券、Boss 和标签 `output/knowledge-1219/report.json` 来自 [knowledge_probe.py](knowledge_probe.py)。"
        "商店 `output/knowledge-1219/shop.json` 来自 [shop_knowledge.py](shop_knowledge.py)，未按后续表现筛样。",
        "- Rust 通过记录 `output/paired-1219-rust.log` 与[规则范围](CONTENT_2026-12-19.md)对应本机 Forkei 的 "
        "`engine-py/tests/{content_coverage,consumable_coverage,manual_order,rev5_env}.rs`。字段查 `engine-py/src/spec.rs`。"
        "原始报告和运行日志位于本机忽略目录。",
        "- [清单生成器](knowledge_checklist.py)只读引擎目录、报告、测试结果和本地原版简中名称。"
        "运行 `python knowledge_checklist.py --check` 核对当前文件，去掉参数重新生成。"
        "运行 `python -m unittest test_knowledge_checklist` 核对判定、去重和覆盖范围。",
    ]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    path = ROOT/"KNOWLEDGE.md"
    doc = generate()
    if args.check:
        if not path.exists() or path.read_text(encoding="utf8")!=doc:
            raise SystemExit("KNOWLEDGE.md is stale")
    else:
        path.write_text(doc,encoding="utf8")
    print(path,len(doc.splitlines()),"lines")
