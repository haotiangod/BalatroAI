//! JSON-lines adapter for the locally pinned Jackdaw + Walter observation build.
//! Only accepts model actions. Does not advance a lane to resolve an invalid input.
use env_now::{
    action::{self, ActionType, FactoredAction, Targets},
    mask::{ActionMask, Legality},
    observation::{Encoder, encode_extra_global},
    red_deck,
    reward::run_won,
};
use jackdaw_core::{
    action::Action,
    area::{AreaId, Areas},
    card::{Card, CostContext, Edition, EditionKind, Facing},
    game::Game,
    rng::Rng,
    run::RunSpec,
    state::Phase,
};
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};

#[derive(Clone)]
struct Lane {
    seed: String,
    g: Game,
    steps: usize,
    cashouts: usize,
    masked_steps: usize,
    actions: [usize; 23],
}
impl Lane {
    fn new(seed: String) -> Self {
        let run = RunSpec {
            back: jackdaw_data::center_by_key("b_blue").unwrap(),
            stake: 8,
            seed: seed.clone(),
            challenge: None,
        };
        Self {
            seed,
            g: Game::new_run(&run).unwrap(),
            steps: 0,
            cashouts: 0,
            masked_steps: 0,
            actions: [0; 23],
        }
    }
    /// Only this surrogate supplies observations, economy, legal actions and pointers.
    /// Keep positions and Bell's public forced selection. Do not alter the live cards.
    fn public(&self) -> Self {
        let mut p = self.clone();
        p.seed.clear();
        p.g.gs.rng = Rng::new("PUBLIC");
        let base = Card::new(
            0,
            jackdaw_data::centers::C_BASE,
            jackdaw_data::card_by_key("S_2"),
            0.,
            &CostContext::default(),
        );
        p.g.gs.areas.for_each_card_mut(|area, c| {
            let id = c.sort_id;
            if matches!(area, AreaId::Deck | AreaId::Discard | AreaId::Play) {
                *c = base.clone();
                c.sort_id = id;
            } else if c.facing == Facing::Back {
                match area {
                    AreaId::Hand => {
                        let forced = c.ability.forced_selection;
                        *c = base.clone();
                        c.sort_id = id;
                        c.ability.forced_selection = forced;
                        // Conservative Aura gate for all unknown editions, including in packs.
                        c.edition = Some(Edition::new(EditionKind::Foil));
                    }
                    AreaId::Jokers => {
                        *c = Card::new(
                            id,
                            jackdaw_data::centers::J_JOKER,
                            None,
                            0.,
                            &CostContext::default(),
                        );
                        // Hide the sell bit for every unknown Joker.
                        c.ability.eternal = true;
                        // Unknown jokers must not unlock edition-only consumables.
                        c.edition = Some(Edition::new(EditionKind::Foil));
                    }
                    _ => panic!("unhandled face-down area {area:?}"),
                }
                c.facing = Facing::Back;
            }
        });
        p
    }
    fn dims(&self) -> [usize; 5] {
        let a = &self.g.gs.areas;
        [
            a.hand().len(),
            a.jokers().len(),
            a.consumables().len(),
            a.shop_jokers().len() + a.shop_vouchers().len() + a.shop_booster().len(),
            a.pack_cards().len(),
        ]
    }
    fn mask(&self) -> ActionMask {
        ActionMask::of(&self.g, Legality::Vanilla)
    }
    fn obs(&self, m: &ActionMask, d: [usize; 5]) -> Value {
        let state = &self.g.gs;
        let n = d.iter().sum::<usize>();
        let size = 235
            + d.iter()
                .zip([15, 19, 7, 9, 15])
                .map(|(a, b)| a * b)
                .sum::<usize>();
        let mut x = vec![0f32; size + 5];
        Encoder::new().encode_padded_v3(state, d, &mut x);
        x[159..211].fill(0.);
        x[230..232].fill(0.);
        let mut ext = vec![0f32; 116];
        encode_extra_global(state, &mut ext);
        ext[4..37].fill(0.);
        ext[49..101].fill(0.);
        let (mut typ, mut ent, mut price) = (vec![0; 23], vec![0; 23 * n], vec![0.; 4 * n]);
        red_deck::encode(&self.g, m, d, &mut typ, &mut ent, &mut price);
        let hidden = state
            .areas
            .hand()
            .iter()
            .chain(state.areas.jokers().iter())
            .any(|c| c.facing == Facing::Back);
        json!([&x[..size], ext, self.dims(), typ, ent, price, hidden])
    }
    /// After encoding, replace the pointer's game. Exact simulation is disabled
    /// in the pinned pointer unless phase == SelectingHand. Only a fresh,
    /// synthetic public table may enter that branch, never a live clone.
    fn prepare_pointers(&mut self, template: Option<&Game>) {
        let gs = &self.g.gs;
        let hidden = gs
            .areas
            .hand()
            .iter()
            .chain(gs.areas.jokers().iter())
            .any(|c| c.facing == Facing::Back);
        let Some(template) = template.filter(|_| !hidden && gs.phase == Phase::SelectingHand)
        else {
            self.g.gs.phase = Phase::GameOver;
            return;
        };
        let mut s = template.clone().gs;
        s.phase = Phase::SelectingHand;
        s.rng = Rng::new("PUBLIC");
        s.areas = Areas::default();
        s.sim.next_sort_id = 0;
        s.dollars = gs.dollars;
        s.chips = gs.chips;
        s.round = gs.round;
        s.skips = gs.skips;
        s.hands_played = gs.hands_played;
        s.hand_size = gs.hand_size;
        s.joker_slots = gs.joker_slots;
        s.consumable_slots = gs.consumable_slots;
        s.probabilities_normal = gs.probabilities_normal;
        s.sets.used_vouchers = gs.sets.used_vouchers;
        s.consumeable_usage = gs.consumeable_usage.clone();
        s.hands = gs.hands;
        s.last_hand_played = gs.last_hand_played;
        s.blind = gs.blind.clone();
        s.blind_on_deck = gs.blind_on_deck;
        s.round_resets = gs.round_resets.clone();
        let cr = &gs.current_round;
        s.current_round.hands_left = cr.hands_left;
        s.current_round.discards_left = cr.discards_left;
        s.current_round.hands_played = cr.hands_played;
        s.current_round.discards_used = cr.discards_used;
        s.current_round.most_played_poker_hand = cr.most_played_poker_hand;
        // Dynamic targets are visible only while that Joker is shown.
        for j in gs.areas.jokers().iter() {
            match j.name() {
                "The Idol" => s.current_round.idol_card = cr.idol_card,
                "Ancient Joker" => s.current_round.ancient_card = cr.ancient_card,
                "Castle" => s.current_round.castle_card = cr.castle_card,
                "Mail-In Rebate" => s.current_round.mail_card = cr.mail_card,
                _ => {}
            }
        }
        for area in [AreaId::Hand, AreaId::Jokers, AreaId::Consumables] {
            for c in gs.areas.get(area).iter() {
                // Recreate public faces in display order, with fresh ids.
                let front = if c.is_stone() {
                    jackdaw_data::card_by_key("S_2")
                } else {
                    c.base.map(|b| b.front)
                };
                let mut card = Card::new(
                    s.next_sort_id(),
                    c.center,
                    front,
                    0.,
                    &CostContext::default(),
                );
                card.debuff = c.debuff;
                card.edition = c.edition;
                card.seal = c.seal;
                card.sell_cost = c.sell_cost;
                card.added_to_deck = true;
                card.ability.forced_selection = c.ability.forced_selection;
                card.ability.perma_bonus = c.ability.perma_bonus;
                if area == AreaId::Jokers {
                    let a = &mut card.ability;
                    let from = &c.ability;
                    a.mult = from.mult;
                    a.x_mult = from.x_mult;
                    a.extra = from.extra;
                    a.caino_xmult = from.caino_xmult;
                    a.yorick_discards = from.yorick_discards;
                    a.loyalty_remaining = from.loyalty_remaining;
                    a.to_do_poker_hand = from.to_do_poker_hand;
                    a.eternal = from.eternal;
                    a.rental = from.rental;
                    a.perishable = from.perishable;
                    a.perish_tally = from.perish_tally;
                }
                s.areas.push(area, card);
            }
        }
        // Counts are public. No face, ordering, original id or per-card history
        // from either pile is transferred. Estimates for deck effects approximate.
        for area in [AreaId::Deck, AreaId::Discard] {
            for _ in 0..gs.areas.get(area).len() {
                let c = Card::new(
                    s.next_sort_id(),
                    jackdaw_data::centers::C_BASE,
                    jackdaw_data::card_by_key("S_2"),
                    0.,
                    &CostContext::default(),
                );
                s.areas.push(area, c);
            }
        }
        self.g = Game::from_state(s);
    }
    fn pointer(&self, mask: &ActionMask, dims: [usize; 5], r: &[i32]) -> Value {
        let (mut card, mut stop, mut pv) = (vec![0; dims[0]], 0, vec![0.; (dims[0] + 1) * 12]);
        red_deck::pointer(
            &self.g,
            mask,
            r[1] as usize,
            r[2] as usize,
            dims,
            &r[3..],
            &mut card,
            &mut stop,
            &mut pv,
        );
        if self.g.gs.phase != Phase::SelectingHand {
            assert!(pv.chunks_exact(12).all(|row| row[..8] == [0.; 8]));
        }
        json!([card, stop, pv])
    }
    fn apply(&mut self, cmd: &[i32], d: [usize; 5], mask: &ActionMask) -> Result<(), String> {
        if cmd.len() < 3 || cmd[0] != -1 {
            return Err("malformed command".into());
        }
        let t = ActionType::from_index(cmd[1] as usize).ok_or("bad type")?;
        if !mask.allows(t) {
            return Err("unavailable action".into());
        }
        let mut f = FactoredAction::new(t);
        let a = &self.g.gs.areas;
        let mut idx = Vec::new();
        for &k in &cmd[3..] {
            let i = k as usize;
            if i >= a.hand().len() || idx.contains(&i) {
                return Err("bad card index".into());
            }
            idx.push(i);
        }
        let mut entity = None;
        if matches!(t.targets(), Targets::Entity | Targets::EntityCards) {
            let slot = usize::try_from(cmd[2]).map_err(|_| "missing entity")?;
            let (start, len) = match t {
                ActionType::SellJoker
                | ActionType::SwapJokersLeft
                | ActionType::SwapJokersRight => (d[0], a.jokers().len()),
                ActionType::SellConsumable | ActionType::UseConsumable => {
                    (d[0] + d[1], a.consumables().len())
                }
                ActionType::PickPackCard => (d[..4].iter().sum(), a.pack_cards().len()),
                ActionType::SwapHandLeft | ActionType::SwapHandRight => (0, a.hand().len()),
                ActionType::BuyCard | ActionType::BuyAndUse => {
                    (d[..3].iter().sum(), a.shop_jokers().len())
                }
                ActionType::RedeemVoucher => (
                    d[..3].iter().sum::<usize>() + a.shop_jokers().len(),
                    a.shop_vouchers().len(),
                ),
                ActionType::OpenBooster => (
                    d[..3].iter().sum::<usize>() + a.shop_jokers().len() + a.shop_vouchers().len(),
                    a.shop_booster().len(),
                ),
                _ => return Err("unknown entity type".into()),
            };
            let local = slot
                .checked_sub(start)
                .filter(|i| *i < len)
                .ok_or("invalid entity slot")?;
            if !mask
                .entity_mask(t)
                .is_some_and(|m| m.get(local) == Some(&true))
            {
                return Err("unavailable entity".into());
            }
            f.entity_target = Some(local as u32);
            entity = Some(local);
        } else if cmd[2] != -1 {
            return Err("unexpected entity".into());
        }
        // Never call the upstream default-target converter for playable cards.
        let action = match t {
            ActionType::PlayHand | ActionType::Discard => {
                if !(1..=5).contains(&idx.len()) {
                    return Err("explicit selection required".into());
                }
                if t == ActionType::PlayHand {
                    Action::PlayHand(idx)
                } else {
                    Action::Discard(idx)
                }
            }
            ActionType::UseConsumable | ActionType::PickPackCard | ActionType::BuyAndUse => {
                let index = entity.ok_or("missing card")?;
                let card = match t {
                    ActionType::UseConsumable => &a.consumables()[index],
                    ActionType::PickPackCard => &a.pack_cards()[index],
                    _ => &a.shop_jokers()[index],
                };
                let (lo, hi, needs) = action::consumable_target_info(card);
                if (needs && !(lo..=hi).contains(&idx.len())) || (!needs && !idx.is_empty()) {
                    return Err("incorrect explicit target count".into());
                }
                let targets = Some(idx);
                match t {
                    ActionType::UseConsumable => Action::UseConsumable { index, targets },
                    ActionType::PickPackCard => Action::PickPackCard { index, targets },
                    _ => Action::BuyAndUse { index, targets },
                }
            }
            _ if idx.is_empty() => action::to_engine(&f, &self.g).map_err(|e| e.to_string())?,
            _ => return Err("unexpected targets".into()),
        };
        self.masked_steps += usize::from(
            a.hand()
                .iter()
                .chain(a.jokers().iter())
                .any(|c| c.facing == Facing::Back),
        );
        self.g
            .step_in_place(&action)
            .map_err(|e| format!("{e:?}"))?;
        self.steps += 1;
        self.actions[t.index()] += 1;
        self.cashouts += usize::from(t == ActionType::CashOut);
        Ok(())
    }
    fn finish(&self, i: usize, err: Option<String>) -> Option<Value> {
        let s = &self.g.gs;
        let won = err.is_none() && run_won(&self.g);
        let capped = self.steps >= 2048 && !won && s.phase != Phase::GameOver && err.is_none();
        if !won && !capped && s.phase != Phase::GameOver && err.is_none() {
            return None;
        }
        Some(
            json!({"lane":i,"seed":self.seed,"won":won,"raw_won":s.won,"ante":s.round_resets.ante,
                    "phase":format!("{:?}",s.phase),"cashouts":self.cashouts,"steps":self.steps,
                    "masked_steps":self.masked_steps,"actions":self.actions,"error":err,"capped":capped}),
        )
    }
}
fn send(v: Value) {
    let mut out = io::stdout().lock();
    writeln!(out, "{v}").unwrap();
    out.flush().unwrap();
}
fn main() {
    let mut args = std::env::args().skip(1);
    let protocol = args.next().unwrap();
    let template = match protocol.as_str() {
        "public-structural-v3" => None,
        "public-estimate-v3" => Some(Lane::new("PUBLIC".into()).g),
        _ => panic!("unknown public protocol"),
    };
    send(json!(protocol));
    let mut lanes: Vec<_> = args.map(Lane::new).collect();
    let mut input = io::stdin().lock().lines();
    while !lanes.is_empty() {
        let mut dims = [1; 5];
        for l in &lanes {
            for (i, v) in l.dims().iter().enumerate() {
                dims[i] = dims[i].max(*v);
            }
        }
        let mut views = lanes.iter().map(Lane::public).collect::<Vec<_>>();
        let masks = views.iter().map(Lane::mask).collect::<Vec<_>>();
        let obs = views
            .iter()
            .zip(&masks)
            .map(|(l, m)| l.obs(m, dims))
            .collect::<Vec<_>>();
        send(json!([dims, obs]));
        for view in &mut views {
            view.prepare_pointers(template.as_ref());
        }
        loop {
            let Some(Ok(line)) = input.next() else { return };
            let rows: Vec<Vec<i32>> = serde_json::from_str(&line).unwrap();
            if rows[0][0] == -1 {
                assert_eq!(rows.len(), lanes.len());
                let mut done = vec![];
                for (i, (l, cmd)) in lanes.iter_mut().zip(rows).enumerate() {
                    let err = l.apply(&cmd, dims, &masks[i]).err();
                    if let Some(end) = l.finish(i, err) {
                        done.push(end);
                    }
                }
                for end in done.iter().rev() {
                    lanes.remove(end["lane"].as_u64().unwrap() as usize);
                }
                send(json!(done));
                break;
            }
            let mut result = vec![];
            for r in rows {
                let i = r[0] as usize;
                result.push(views[i].pointer(&masks[i], dims, &r));
            }
            send(json!(result));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::card::Seal;
    fn card(id: u32, key: &str) -> Card {
        Card::new(
            id,
            jackdaw_data::center_by_key(key).unwrap(),
            None,
            0.,
            &CostContext::default(),
        )
    }
    fn hand() -> Lane {
        let mut a = Lane::new("MASKTEST".into());
        a.g.step_in_place(&Action::SelectBlind).unwrap();
        a
    }
    fn inputs(l: &Lane) -> Vec<Value> {
        prepped(l, None)
    }
    fn prepped(l: &Lane, template: Option<&Game>) -> Vec<Value> {
        let mut p = l.public();
        let mask = p.mask();
        let d = p.dims().map(|i| i.max(1));
        let mut result = vec![p.obs(&mask, d)];
        p.prepare_pointers(template);
        for t in [0, 1, 11, 14] {
            let slot = match t {
                11 => d[0] + d[1],
                14 => d[..4].iter().sum(),
                _ => 0,
            } as i32;
            let mut row = vec![0, t, slot];
            for j in 0..=5 {
                result.push(p.pointer(&mask, d, &row));
                row.push(j);
            }
        }
        result
    }
    #[test]
    fn public_estimate_ignores_private_state_and_shuts_off_for_backs() {
        let a = hand();
        let base = Lane::new("PUBLIC".into()).g;
        let mut b = a.clone();
        b.g.gs.rng = Rng::new("HIDDEN");
        b.g.gs.current_round.voucher = Some(jackdaw_data::center_by_key("v_blank").unwrap());
        b.g.gs.areas.swap(AreaId::Deck, 0, 1);
        b.g.gs.areas.deck_mut()[0].seal = Some(Seal::Red);
        b.g.gs.areas.hand_mut()[0]
            .base
            .as_mut()
            .unwrap()
            .times_played = 123.;
        let x = prepped(&a, Some(&base));
        assert_eq!(x, prepped(&b, Some(&base)));
        assert_eq!(x[1][2][0], 1.);
        assert_eq!(x[2][2][a.dims()[0] * 12], 1.);
        b.g.gs.areas.hand_mut()[0].facing = Facing::Back;
        assert_eq!(inputs(&b), prepped(&b, Some(&base)));
        let mut c = a.clone();
        let mut j = card(100, "j_mime");
        j.facing = Facing::Back;
        c.g.gs.areas.push(AreaId::Jokers, j);
        assert_eq!(inputs(&c), prepped(&c, Some(&base)));
    }
    #[test]
    fn no_implicit_play_even_after_repeated_moves() {
        let mut a = hand();
        let d = a.dims().map(|i| i.max(1));
        for _ in 0..12 {
            let mask = a.public().mask();
            a.apply(&[-1, 17, 1], d, &mask).unwrap();
        }
        let mask = a.public().mask();
        assert!(mask.allows(ActionType::SwapHandLeft));
        for bad in [
            &[-1, -1, -1][..],
            &[-1, 0, -1],
            &[-1, 0, -1, 1, 1],
            &[-1, 17, -1],
        ] {
            assert!(a.apply(bad, d, &mask).is_err());
        }
        assert_eq!(a.steps, 12);
        assert_eq!(a.actions[0], 0);
        assert_eq!(a.g.gs.current_round.hands_played, 0.);
        a.apply(&[-1, 0, -1, 0], d, &mask).unwrap();
        assert_eq!(a.actions[0], 1);
    }
    #[test]
    fn no_actual_rng_deck_order_or_stop_scores() {
        let a = hand();
        let mut b = a.clone();
        b.g.gs.rng = Rng::new("DIFFERENT");
        b.g.gs.areas.swap(AreaId::Deck, 0, 5);
        b.g.gs.areas.deck_mut()[1].seal = Some(Seal::Gold);
        let x = inputs(&a);
        assert_eq!(x, inputs(&b));
        assert_eq!(x[2][1], 1); // STOP after one card
        assert!(
            x[1][2]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v.as_f64().unwrap() > 0.)
        );
    }
    #[test]
    fn face_down_identity_stickers_prices_targets_and_masks() {
        let mut a = hand();
        let mut joker = card(100, "j_blueprint");
        joker.facing = Facing::Back;
        a.g.gs.areas.push(AreaId::Jokers, joker);
        a.g.gs.areas.push(AreaId::Consumables, card(101, "c_aura"));
        a.g.gs.areas.hand_mut()[0].facing = Facing::Back;
        let mut b = a.clone();
        let mut other = card(100, "j_shortcut");
        other.facing = Facing::Back;
        other.ability.eternal = true;
        other.sell_cost = 77.;
        b.g.gs.areas.jokers_mut()[0] = other;
        let mut back = Card::new(
            a.g.gs.areas.hand()[0].sort_id,
            jackdaw_data::centers::M_WILD,
            jackdaw_data::card_by_key("H_3"),
            0.,
            &CostContext::default(),
        );
        back.facing = Facing::Back;
        back.seal = Some(Seal::Red);
        back.edition = Some(Edition::new(EditionKind::Polychrome));
        b.g.gs.areas.hand_mut()[0] = back;
        let x = inputs(&a);
        assert_eq!(x, inputs(&b));
        assert_eq!(x[0][3][9], 0);
        assert_eq!(x[13][0][0], 0);
        assert_eq!(a.g.gs.areas.hand()[0].edition, None);
        for l in [&mut a, &mut b] {
            l.g.gs.areas.push(AreaId::PackCards, card(102, "c_aura"));
            l.g.gs.phase = Phase::PackOpening;
        }
        assert_eq!(inputs(&a), inputs(&b));
        assert_eq!(inputs(&a)[19][0][0], 0);
    }
    #[test]
    fn visible_changes_and_bell_still_reach_policy() {
        let mut a = hand();
        let old = inputs(&a);
        a.g.gs.dollars += 5.;
        assert_ne!(old[0], inputs(&a)[0]);
        a.g.gs.areas.hand_mut()[0].facing = Facing::Back;
        a.g.gs.areas.hand_mut()[0].ability.forced_selection = true;
        assert_eq!(inputs(&a)[0][0][235 + 14], 1.);
    }
}
