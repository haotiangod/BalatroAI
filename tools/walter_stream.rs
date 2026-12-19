// public-train-v1. The pinned v3 Lane and its public preview path are supplied
// by build_walter_train.py. No alternative action is ever selected by the worker.
const PROTOCOL: &str = "public-train-v1";

fn shop_restriction(l: &Lane) -> bool {
    let s = &l.g.gs;
    s.phase == Phase::Shop
        || (s.phase == Phase::PackOpening
            && s.pack.as_ref().is_some_and(|p| {
                p.return_phase == Phase::Shop
                    && matches!(
                        p.kind.as_str(),
                        "Celestial" | "Standard" | "Buffoon" | "Spectral"
                    )
            }))
}

fn train_mask(l: &Lane) -> Result<ActionMask, String> {
    let mut m = l.mask();
    if shop_restriction(l) {
        // Jackdaw moves held jokers or dealt hand cards, never the shop
        // stock or pack contents. Only the four specified swap types change.
        for t in [
            ActionType::SwapJokersLeft,
            ActionType::SwapJokersRight,
            ActionType::SwapHandLeft,
            ActionType::SwapHandRight,
        ] {
            m.type_mask[t.index()] = false;
        }
        if !m.type_mask.iter().any(|&v| v) {
            return Err("shop swap restriction leaves no legal action".into());
        }
    }
    Ok(m)
}

struct Batch {
    dims: [usize; 5],
    obs: Vec<Value>,
    views: Vec<Lane>,
    masks: Vec<ActionMask>,
}

impl Batch {
    fn new(lanes: &[Lane], template: Option<&Game>) -> Result<Self, String> {
        let mut dims = [1; 5];
        for l in lanes {
            for (width, count) in dims.iter_mut().zip(l.dims()) {
                *width = (*width).max(count);
            }
        }
        let mut b = Batch {
            dims,
            obs: Vec::new(),
            views: Vec::new(),
            masks: Vec::new(),
        };
        for lane in lanes {
            let mut view = lane.public();
            let mask = train_mask(&view)?;
            let mut row = view.obs(&mask, dims);
            if view.g.gs.phase != Phase::GameOver
                && !run_won(&view.g)
                && !row[3].as_array().unwrap().iter().any(|x| x == 1)
            {
                return Err("no executable public action".into());
            }
            row.as_array_mut().unwrap().push(draw::draw_info(lane));
            b.obs.push(row);
            b.masks.push(mask);
            if template.is_some() {
                view.prepare_pointers(template);
                b.views.push(view);
            }
        }
        Ok(b)
    }

    // Check against the *encoded* mask, including Walter's per-entity gates.
    // A pointer query for Play/Discard uses a zero placeholder instead of -1.
    fn validate(&self, i: usize, r: &[i32], query: bool) -> Result<(), String> {
        let row = self.obs.get(i).ok_or("lane out of range")?;
        if !(3..=8).contains(&r.len()) || (!query && r[0] != -1) {
            return Err("malformed row".into());
        }
        let t = ActionType::from_index(r[1] as usize).ok_or("bad action type")?;
        if row[3][t.index()] != 1 {
            return Err("action unavailable in the public mask".into());
        }
        if query && !matches!(t.targets(), Targets::Cards | Targets::EntityCards) {
            return Err("not a card pointer".into());
        }
        if matches!(t.targets(), Targets::Entity | Targets::EntityCards) {
            let n = self.dims.iter().sum::<usize>();
            let slot = r[2] as usize;
            if slot >= n || row[4][t.index() * n + slot] != 1 {
                return Err("unavailable public entity".into());
            }
        } else if r[2] != -1 && !(query && r[2] == 0) {
            return Err("unexpected entity".into());
        }
        let m = &self.masks[i];
        for (k, c) in r[3..].iter().enumerate() {
            if m.card_mask.get(*c as usize) != Some(&true) || r[3..3 + k].contains(c) {
                return Err("invalid or repeated card".into());
            }
        }
        if !query
            && !r[3..].is_empty()
            && m.forced_card.is_some_and(|f| !r[3..].contains(&(f as i32)))
        {
            return Err("missing forced card".into());
        }
        if !r[3..].is_empty() && t.targets() == Targets::EntityCards {
            let selected = self.views[i].pointer(m, self.dims, &r[..3]);
            if r[3..].iter().any(|&c| selected[0][c as usize] != 1) {
                return Err("card target unavailable".into());
            }
        }
        Ok(())
    }

    fn pointers(&self, rows: &[Vec<i32>]) -> Result<Value, String> {
        let mut replies = Vec::with_capacity(rows.len());
        for r in rows {
            let i = *r.first().ok_or("empty pointer row")? as usize;
            self.validate(i, r, true)?;
            replies.push(self.views[i].pointer(&self.masks[i], self.dims, r));
        }
        Ok(Value::Array(replies))
    }
}

struct Stream {
    lanes: Vec<Lane>,
    prefix: String,
    next: u64,
    completed: Vec<u64>,
    total: u64,
}

impl Stream {
    fn new(seeds: Vec<String>) -> Result<Self, String> {
        let first = seeds.first().ok_or("at least one seed required")?;
        if first.len() < 8
            || !first.is_ascii()
            || !first[..2].bytes().all(|b| b.is_ascii_uppercase())
        {
            return Err("expected two uppercase letters and a six-digit starting index".into());
        }
        let prefix = first[..2].to_string();
        let mut next = first[2..]
            .parse::<u64>()
            .map_err(|_| "invalid starting index")?;
        for s in &seeds {
            if *s != format!("{prefix}{next:06}") {
                return Err("starting lanes must have consecutive seed numbers".into());
            }
            next = next.checked_add(1).ok_or("seed range exhausted")?;
        }
        Ok(Self {
            prefix,
            next,
            completed: vec![0; seeds.len()],
            total: 0,
            lanes: seeds.into_iter().map(Lane::new).collect(),
        })
    }

    fn step(&mut self, b: &Batch, rows: &[Vec<i32>]) -> Result<Value, String> {
        if rows.len() != self.lanes.len() {
            return Err("one action per lane required".into());
        }
        for (i, r) in rows.iter().enumerate() {
            b.validate(i, r, false)
                .map_err(|e| format!("lane {i}: {e}"))?;
        }
        // Run the engine once per action on temporary copies. A rejection in
        // the last lane leaves all live games and the seed cursor untouched.
        let mut staged = self.lanes.clone();
        for (i, (lane, r)) in staged.iter_mut().zip(rows).enumerate() {
            lane.apply(r, b.dims, &b.masks[i])
                .map_err(|e| format!("lane {i}: {e}"))?;
        }
        let mut done = Vec::new();
        let mut next = self.next;
        for (i, lane) in staged.iter_mut().enumerate() {
            if let Some(mut end) = lane.finish(i, None) {
                let seed = format!("{}{next:06}", self.prefix);
                next = next.checked_add(1).ok_or("seed range exhausted")?;
                end["next_seed"] = json!(seed);
                end["completed"] = json!(self.completed[i] + 1);
                end["total_completed"] = json!(self.total + done.len() as u64 + 1);
                done.push(end);
                *lane = Lane::new(seed);
            }
        }
        self.lanes = staged;
        self.next = next;
        for e in &done {
            self.completed[e["lane"].as_u64().unwrap() as usize] += 1;
        }
        self.total += done.len() as u64;
        Ok(Value::Array(done))
    }
}

// Estimates, not exact hidden-state rollouts. Start from the v3 synthetic
// scoring table (fresh ids, visible faces, public counters only). Restore
// the visible sort setting and shuffle a newly built unordered inventory.
// Neither the original game RNG nor a real ordered pile enters a branch.
fn branch(stream: &Stream, batch: &Batch, req: &Value) -> Result<Value, String> {
    let i = req["branch"].as_u64().ok_or("invalid branch lane")? as usize;
    let seed = req["seed"].as_u64().ok_or("invalid branch seed")?;
    let cmds: [Vec<i32>; 2] =
        serde_json::from_value(req["actions"].clone()).map_err(|_| "need two explicit actions")?;
    for r in &cmds {
        batch.validate(i, r, false)?;
    }
    let original = &stream.lanes[i];
    let view = &batch.views[i];
    if view.g.gs.phase != Phase::SelectingHand {
        return Ok(json!({"skip":"requires fully visible hand"}));
    }
    let Some(mut cards) = draw::public_deck(original) else {
        return Ok(json!({"skip":"uncertain deck"}));
    };
    let mut clean = view.g.gs.clone();
    let live = &original.g.gs;
    clean.hand_sort = live.hand_sort;
    clean.bankrupt_at = live.bankrupt_at;
    clean.interest_cap = live.interest_cap;
    clean.interest_amount = live.interest_amount;
    clean.discount_percent = live.discount_percent;
    clean.unused_discards = live.unused_discards;
    clean.tags = live.tags.clone();
    clean.round_bonus = live.round_bonus.clone();
    clean.last_tarot_planet = live.last_tarot_planet;
    clean.areas.clear(AreaId::Deck);
    for c in &mut cards {
        c.sort_id = clean.next_sort_id();
    }
    clean.areas.set(AreaId::Deck, cards);
    let mut outcomes = Vec::with_capacity(8);
    let mut done = Vec::with_capacity(8);
    let mut clears = Vec::with_capacity(8);
    for r in &cmds {
        for world in 0..4 {
            let mut s = clean.clone();
            s.rng = Rng::new(&format!("BRANCH-{seed}-{world}"));
            s.areas.shuffle(AreaId::Deck, &mut s.rng, "public-draw");
            let mut sample = Lane {
                seed: String::new(),
                g: Game::from_state(s),
                steps: view.steps,
                cashouts: view.cashouts,
                masked_steps: view.masked_steps,
                actions: view.actions,
            };
            if sample.apply(r, batch.dims, &batch.masks[i]).is_err() {
                return Ok(json!({"skip":"action unsupported by public estimate"}));
            }
            clears.push(u8::from(
                sample.g.gs.phase == Phase::RoundEval || run_won(&sample.g),
            ));
            done.push(sample.finish(i, None));
            outcomes.push(sample);
        }
    }
    let b = Batch::new(&outcomes, None)?;
    Ok(json!({"dims":b.dims, "obs":b.obs, "done":done, "clears":clears}))
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() != Some(PROTOCOL) {
        return Err("expected public-train-v1".into());
    }
    let mut stream = Stream::new(args.collect())?;
    let template = Lane::new("PUBLIC".into()).g;
    send(json!(PROTOCOL));
    let mut input = io::stdin().lock().lines();
    loop {
        let batch = Batch::new(&stream.lanes, Some(&template))?;
        {
            let mut out = io::stdout().lock();
            serde_json::to_writer(&mut out, &(batch.dims, &batch.obs))
                .map_err(|e| e.to_string())?;
            writeln!(out)
                .and_then(|_| out.flush())
                .map_err(|e| e.to_string())?;
        }
        loop {
            let Some(line) = input.next() else {
                return Ok(());
            };
            let line = line.map_err(|e| e.to_string())?;
            if line.trim_start().starts_with('{') {
                let answer = serde_json::from_str::<Value>(&line)
                    .map_err(|e| e.to_string())
                    .and_then(|req| branch(&stream, &batch, &req));
                send(answer.unwrap_or_else(|err| json!({"error":err})));
                continue;
            }
            let rows = match serde_json::from_str::<Vec<Vec<i32>>>(&line) {
                Ok(rows) if !rows.is_empty() => rows,
                _ => {
                    send(json!({"error":"expected nonempty action or pointer batch"}));
                    continue;
                }
            };
            let step = rows[0].first() == Some(&-1);
            let result = if step {
                stream.step(&batch, &rows)
            } else {
                batch.pointers(&rows)
            };
            match result {
                Ok(reply) => {
                    send(reply);
                    if step {
                        break;
                    }
                }
                Err(e) => send(json!({"error":e})),
            }
        }
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use jackdaw_core::state::PackState;

    fn start(n: u64) -> (Stream, Game) {
        let mut s = Stream::new((0..n).map(|i| format!("ZT{i:06}")).collect()).unwrap();
        for l in &mut s.lanes {
            l.g.step_in_place(&Action::SelectBlind).unwrap();
        }
        (s, Lane::new("PUBLIC".into()).g)
    }

    fn add(l: &mut Lane, area: AreaId, key: &str) {
        let g = &mut l.g.gs;
        let card = Card::new(
            g.next_sort_id(),
            jackdaw_data::center_by_key(key).unwrap(),
            None,
            0.,
            &CostContext::default(),
        );
        g.areas.push(area, card);
    }

    #[test]
    fn failed_batch_rolls_back_every_lane_and_no_silent_stop() {
        let (mut s, template) = start(2);
        let batch = Batch::new(&s.lanes, Some(&template)).unwrap();
        let p = batch.pointers(&[vec![0, 0, 0], vec![0, 0, 0, 1]]).unwrap();
        assert_eq!(p[0][1], 0);
        assert_eq!(p[1][1], 1);
        assert_eq!(p[1][0][1], 0);
        let before = s.lanes[0].g.gs.clone();
        for invalid in [
            vec![-1, 0, -1],
            vec![-1, 0, -1, 2, 2],
            vec![-1, 0, -1, 99],
            vec![-1, 32, -1],
            vec![-1, -1, -1],
        ] {
            assert!(s.step(&batch, &[vec![-1, 0, -1, 0], invalid]).is_err());
            assert_eq!(before, s.lanes[0].g.gs);
            assert_eq!(s.lanes[0].steps, 0);
            assert_eq!(s.next, 2);
        }
    }

    #[test]
    fn resets_allocate_distinct_consecutive_seeds_across_lanes_and_batches() {
        assert!(Stream::new(vec!["ZT000001".into(), "ZT000003".into()]).is_err());
        let (mut s, template) = start(2);
        for l in &mut s.lanes {
            l.steps = 2047;
        }
        let b = Batch::new(&s.lanes, Some(&template)).unwrap();
        let done = s.step(&b, &[vec![-1, 17, 1], vec![-1, 18, 0]]).unwrap();
        assert_eq!(done[0]["next_seed"], "ZT000002");
        assert_eq!(done[1]["next_seed"], "ZT000003");
        assert_eq!(done[0]["capped"], true);
        assert_eq!(s.lanes[0].steps, 0);
        assert_eq!(s.lanes[1].g.gs.phase, Phase::BlindSelect);
        s.lanes[1].steps = 2047;
        let b = Batch::new(&s.lanes, Some(&template)).unwrap();
        let done = s.step(&b, &[vec![-1, 2, -1], vec![-1, 2, -1]]).unwrap();
        assert_eq!(done[0]["seed"], "ZT000003");
        assert_eq!(done[0]["next_seed"], "ZT000004");
        assert_eq!(done[0]["completed"], 2);
        assert_eq!(done[0]["total_completed"], 3);
    }

    #[test]
    fn only_four_shop_pack_kinds_and_shop_itself_restrict_swaps() {
        let (mut s, template) = start(1);
        let l = &mut s.lanes[0];
        add(l, AreaId::Jokers, "j_joker");
        add(l, AreaId::Jokers, "j_mime");
        let verify = |lane: &Lane, restricted: bool| {
            let raw = lane.mask();
            let b = Batch::new(std::slice::from_ref(lane), Some(&template)).unwrap();
            let n = b.dims.iter().sum::<usize>();
            for t in 0..23 {
                let changed = restricted && (15..=18).contains(&t);
                assert_eq!(b.masks[0].type_mask[t], raw.type_mask[t] && !changed);
                if changed {
                    assert_eq!(b.obs[0][3][t], 0);
                    assert!((0..n).all(|k| b.obs[0][4][t * n + k] == 0));
                }
            }
        };
        verify(l, false);
        l.g.gs.phase = Phase::Shop;
        verify(l, true);
        for phase in [Phase::Shop, Phase::BlindSelect] {
            for kind in ["Arcana", "Spectral", "Celestial", "Buffoon", "Standard"] {
                l.g.gs.phase = Phase::PackOpening;
                l.g.gs.pack = Some(PackState {
                    kind: kind.into(),
                    choices_remaining: 1.,
                    dealt: vec![],
                    return_phase: phase,
                });
                verify(l, phase == Phase::Shop && kind != "Arcana");
            }
        }
    }

    #[test]
    fn death_uses_both_selected_cards_and_obeys_explicit_drag() {
        let (mut s, template) = start(1);
        add(&mut s.lanes[0], AreaId::Consumables, "c_death");
        let b = Batch::new(&s.lanes, Some(&template)).unwrap();
        let slot = (b.dims[0] + b.dims[1]) as i32;
        let left = s.lanes[0].g.gs.areas.hand()[0].base.unwrap().front;
        let right = s.lanes[0].g.gs.areas.hand()[1].base.unwrap().front;
        assert_ne!(left, right);
        assert!(s.step(&b, &[vec![-1, 11, slot, 0]]).is_err());
        for (drag, source) in [(false, right), (true, left)] {
            let mut t = Stream::new(vec!["ZT000000".into()]).unwrap();
            t.lanes[0] = s.lanes[0].clone();
            if drag {
                t.step(&b, &[vec![-1, 17, 1]]).unwrap();
            }
            let view = Batch::new(&t.lanes, Some(&template)).unwrap();
            t.step(&view, &[vec![-1, 11, slot, 1, 0]]).unwrap();
            let copies = t.lanes[0]
                .g
                .gs
                .areas
                .hand()
                .iter()
                .filter(|c| c.base.unwrap().front == source)
                .count();
            assert_eq!(copies, 2);
        }
    }

    #[test]
    fn worlds_are_paired_and_ignore_live_order_rng_and_unrevealed_voucher() {
        let (mut s, template) = start(1);
        let req = json!({"branch":0,"seed":713,"actions":[[-1,1,-1,0,1],[-1,1,-1,0,1]]});
        let evaluate = |s: &Stream| {
            let b = Batch::new(&s.lanes, Some(&template)).unwrap();
            branch(s, &b, &req).unwrap()
        };
        let before = s.lanes[0].g.gs.clone();
        let a = evaluate(&s);
        assert_eq!(s.lanes[0].g.gs, before);
        assert_eq!(a["obs"].as_array().unwrap().len(), 8);
        for w in 0..4 {
            assert_eq!(a["obs"][w], a["obs"][w + 4]);
        }
        assert!((1..4).any(|w| a["obs"][0] != a["obs"][w]));
        s.lanes[0].g.gs.areas.swap(AreaId::Deck, 0, 1);
        s.lanes[0].g.gs.rng = Rng::new("OTHER");
        s.lanes[0].g.gs.current_round.voucher = jackdaw_data::center_by_key("v_blank");
        assert_eq!(evaluate(&s), a);
        s.lanes[0].g.gs.areas.hand_mut()[2].facing = Facing::Back;
        assert!(evaluate(&s)["skip"].is_string());
    }
}
