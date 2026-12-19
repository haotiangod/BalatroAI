//! Public, single-hand permutation diagnostics. No candidate can become an action.
use super::*;
use jackdaw_core::{lua, trace::ScoreKind};
use std::collections::HashSet;

const MAX: usize = 720;
const JOKERS: usize = 0;
const PLAY: usize = 1;
const HELD: usize = 2;

// For each physical destination, carry the public slot of the card placed there.
// The selected and unselected cards permute separately, even when interleaved.
type Layout = [Vec<usize>; 3];

fn original(view: &Lane, chosen: &[i32]) -> Result<Layout, String> {
    let a = &view.g.gs.areas;
    let mut played: Vec<_> = chosen.iter().map(|&i| i as usize).collect();
    played.sort_unstable();
    if !(1..=5).contains(&played.len())
        || played.last().unwrap() >= &a.hand().len()
        || played.windows(2).any(|p| p[0] == p[1])
    {
        return Err("invalid play for order estimate".into());
    }
    let held = (0..a.hand().len())
        .filter(|i| !played.contains(i))
        .collect();
    Ok([(0..a.jokers().len()).collect(), played, held])
}

fn simulate(view: &Lane, base: &Layout, order: &Layout, trace: bool) -> Option<Game> {
    if view.g.gs.phase != Phase::SelectingHand {
        return None;
    }
    let mut g = view.g.clone();
    for axis in 0..3 {
        if base[axis] == order[axis] {
            continue;
        }
        let area = if axis == JOKERS {
            AreaId::Jokers
        } else {
            AreaId::Hand
        };
        let mut now = base[axis].clone();
        for (i, &card) in order[axis].iter().enumerate() {
            if now[i] != card {
                let j = now.iter().position(|&p| p == card)?;
                g.gs.areas.swap(area, base[axis][i], base[axis][j]);
                now.swap(i, j);
            }
        }
    }
    g.set_record_scoring(trace);
    g.set_roll_bound(Some(jackdaw_core::rng::RollBound::Low));
    g.step_in_place(&Action::PlayHand(base[PLAY].clone()))
        .ok()?;
    Some(g)
}

fn total(g: &Game) -> Option<f64> {
    let score = g.gs.sim.last_score.as_ref()?.total;
    score.is_finite().then_some(score.max(0.0))
}

pub(super) fn score(view: &Lane, chosen: &[i32]) -> Option<f64> {
    let base = original(view, chosen).ok()?;
    total(&simulate(view, &base, &base, false)?)
}

// Use the engine's actual operations, including conditional activations. Only
// independent main-phase Jokers qualify. An unfamiliar effect, copy, edition
// or interaction goes through the full simulator. Equality of two final
// scores alone never authorizes removing a permutation.
struct MainOps {
    before: (f64, f64),
    ops: Vec<Vec<(Option<f64>, Option<f64>, Option<f64>)>>,
}
impl MainOps {
    fn capture(view: &Lane, g: &Game, base: &Layout) -> Option<Self> {
        let jokers = view.g.gs.areas.jokers();
        if jokers.iter().any(|c| {
            c.edition.is_some()
                || !matches!(
                    c.center().key,
                    "j_joker"
                        | "j_half"
                        | "j_abstract"
                        | "j_mystic_summit"
                        | "j_jolly"
                        | "j_zany"
                        | "j_mad"
                        | "j_crazy"
                        | "j_droll"
                        | "j_sly"
                        | "j_wily"
                        | "j_clever"
                        | "j_devious"
                        | "j_crafty"
                        | "j_duo"
                        | "j_trio"
                        | "j_family"
                        | "j_order"
                        | "j_tribe"
                        | "j_banner"
                        | "j_blue_joker"
                        | "j_ice_cream"
                        | "j_golden"
                        | "j_credit_card"
                        | "j_to_the_moon"
                        | "j_delayed_grat"
                )
        }) {
            return None;
        }
        let events = &g.last_play()?.events;
        let mut ops = vec![Vec::new(); jokers.len()];
        let mut prev = None;
        let mut start = None;
        for e in events {
            if let Some(i) = jokers.iter().position(|c| Some(c.sort_id) == e.card) {
                if e.kind != ScoreKind::Joker || e.target.is_some() || e.swap || e.dollars.is_some()
                {
                    return None;
                }
                if start.is_none() {
                    start = Some(prev?);
                }
                ops[i].push((e.chips, e.mult, e.x_mult));
            } else if start.is_some() {
                // e.g. Observatory. Do not move the scoring boundary.
                return None;
            }
            prev = Some((e.hand_chips, e.hand_mult));
        }
        let replay = Self {
            before: start.or(prev)?,
            ops,
        };
        let end = g.gs.sim.last_score.as_ref()?;
        (replay.eval(&base[JOKERS]) == (end.chips, end.mult)).then_some(replay)
    }

    fn eval(&self, order: &[usize]) -> (f64, f64) {
        let (mut chips, mut mult) = self.before;
        for &i in order {
            for &(c, m, x) in &self.ops[i] {
                if let Some(v) = c {
                    chips = lua::add(chips, v);
                }
                if let Some(v) = m {
                    mult = lua::add(mult, v);
                }
                if let Some(v) = x {
                    mult = lua::mul(mult, v);
                }
            }
        }
        (chips, mult)
    }
}

// Legal adjacent edges partition the Joker row into independent movable
// segments. Never cross pinned slots. For the hand, crossing a locked edge
// would change which positions a subsequence can occupy, so decline that case.
type Segment = (usize, usize, usize);
fn segments(base: &Layout, mask: &ActionMask, enabled: [bool; 3]) -> Result<Vec<Segment>, String> {
    let mut groups = Vec::new();
    let edge = |t: ActionType, i: usize| {
        mask.allows(t) && mask.entity_mask(t).is_some_and(|m| m.get(i) == Some(&true))
    };
    if enabled[JOKERS] {
        let n = base[JOKERS].len();
        let mut lo = 0;
        for hi in 1..=n {
            if hi == n || !edge(ActionType::SwapJokersRight, hi - 1) {
                if hi - lo > 1 {
                    groups.push((JOKERS, lo, hi));
                }
                lo = hi;
            }
        }
    }
    for axis in [PLAY, HELD] {
        if enabled[axis] && base[axis].len() > 1 {
            let n = base[PLAY].len() + base[HELD].len();
            if !(0..n - 1).all(|i| edge(ActionType::SwapHandRight, i)) {
                return Err("hand contains a locked edge".into());
            }
            groups.push((axis, 0, base[axis].len()));
        }
    }
    Ok(groups)
}

fn space(groups: &[Segment]) -> Option<usize> {
    groups.iter().try_fold(1usize, |acc, &(_, lo, hi)| {
        (2..=hi - lo).try_fold(acc, usize::checked_mul)
    })
}

// Factoradic digits with the identity at rank zero. Only visit the requested
// ranks. A large joint space never requires building the Cartesian product.
fn at_rank(base: &Layout, groups: &[Segment], mut rank: usize) -> Layout {
    let mut p = base.clone();
    for &(axis, lo, hi) in groups {
        for i in lo..hi {
            let width = hi - i;
            p[axis].swap(i, i + rank % width);
            rank /= width;
        }
    }
    p
}

fn plans(base: &Layout, groups: &[Segment], limit: usize, seed: u64) -> Vec<Layout> {
    let size = space(groups);
    if let Some(n) = size.filter(|n| *n <= limit) {
        return (0..n).map(|i| at_rank(base, groups, i)).collect();
    }
    let mut rng = Rng::new(&format!("ORDER-{seed}"));
    let mut candidates = vec![base.clone()];
    let mut seen = HashSet::from([base.clone()]);
    let mut add = |p: Layout| {
        if seen.insert(p.clone()) {
            candidates.push(p);
        }
        candidates.len() >= limit
    };
    // Keep local comparisons. Round-robin between axes. At least half of a
    // tight budget is left for non-local samples, including joint changes.
    let mut local = Vec::new();
    for &(axis, lo, hi) in groups {
        let mut items = Vec::new();
        for i in lo..hi - 1 {
            let mut p = base.clone();
            p[axis].swap(i, i + 1);
            items.push(p);
        }
        local.push(items.into_iter());
    }
    let mut near = 0;
    for _ in 0..limit / 2 {
        let mut changed = false;
        for items in &mut local {
            if near >= limit / 2 {
                break;
            }
            if let Some(p) = items.next() {
                near += 1;
                changed = true;
                if add(p) {
                    return candidates;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for _ in 0..limit * 5 {
        let mut p = base.clone();
        for &(axis, lo, hi) in groups {
            for i in lo..hi - 1 {
                let j = rng.random_range("slot", i as i64, hi as i64 - 1) as usize;
                p[axis].swap(i, j);
            }
        }
        if add(p) {
            return candidates;
        }
    }
    // Fill any collisions deterministically in O(limit), even for huge rows.
    for i in 1..limit {
        if add(at_rank(base, groups, i)) {
            break;
        }
    }
    candidates
}

pub(super) fn search(
    view: &Lane,
    mask: &ActionMask,
    chosen: &[i32],
    req: &Value,
) -> Result<Value, String> {
    let base = original(view, chosen)?;
    let budget = req["budget"]
        .as_u64()
        .filter(|v| (2..=MAX as u64).contains(v))
        .ok_or("order budget must be 2..720, including current")? as usize;
    let seed = req["seed"]
        .as_u64()
        .ok_or("missing independent order seed")?;
    let enabled: [bool; 3] =
        serde_json::from_value(req["axes"].clone()).map_err(|_| "invalid order axes")?;
    if !enabled.contains(&true) {
        return Err("no axes requested".into());
    }
    let groups = segments(&base, mask, enabled)?;
    let n = space(&groups);
    let plans = plans(&base, &groups, budget, seed);
    let g = simulate(view, &base, &base, enabled[JOKERS]).ok_or("public play failed")?;
    let current = total(&g).ok_or("no public baseline score")?;
    let replay = if enabled[JOKERS] {
        MainOps::capture(view, &g, &base)
    } else {
        None
    };
    let mut fast = 0;
    let mut better = 0;
    let mut best = current;
    let mut adjacent = Vec::new();
    let mut scores = HashSet::from([current.to_bits()]);
    let mut axes = [0; 4];
    let mut details = Vec::new();
    for p in plans.iter().skip(1) {
        let score = if let Some(ops) = &replay
            && p[PLAY..] == base[PLAY..]
        {
            let (c, m) = ops.eval(&p[JOKERS]);
            fast += 1;
            lua::floor(lua::mul(c, m))
        } else {
            simulate(view, &base, p, false)
                .as_ref()
                .and_then(total)
                .ok_or("public trial failed")?
        };
        if !score.is_finite() {
            return Err("invalid public score".into());
        }
        let diff: Vec<_> = (0..3).filter(|&i| base[i] != p[i]).collect();
        axes[if diff.len() == 1 { diff[0] } else { 3 }] += 1;
        if diff == [JOKERS] {
            let row = &p[JOKERS];
            let changed: Vec<_> = (0..row.len()).filter(|&i| row[i] != i).collect();
            if changed.len() == 2 && changed[1] == changed[0] + 1 {
                adjacent.push(json!([changed[0], changed[1], score]));
            }
        }
        scores.insert(score.to_bits());
        best = best.max(score);
        better += usize::from(score > current);
        if req["details"] == true {
            details.push(json!([p, score]));
        }
    }
    Ok(
        json!({"current":current,"max_observed":best,"adjacent":adjacent,
        "space":n,"budget":budget,"tested":plans.len(),"complete":n==Some(plans.len()),
        "simulations":plans.len()-fast,"trace_replays":fast,"distinct_scores":scores.len(),
        "better":better,"changed_axes":axes,"details":details}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(keys: &[&str], hand: &[(&str, &str)]) -> Lane {
        let mut l = Lane::new("XF000000".into());
        l.g.step_in_place(&Action::SelectBlind).unwrap();
        let s = &mut l.g.gs;
        s.areas.clear(AreaId::Hand);
        for &(key, front) in hand {
            let c = Card::new(
                s.next_sort_id(),
                jackdaw_data::center_by_key(key).unwrap(),
                Some(jackdaw_data::card_by_key(front).unwrap()),
                0.,
                &CostContext::default(),
            );
            s.areas.push(AreaId::Hand, c);
        }
        for key in keys {
            let c = Card::new(
                s.next_sort_id(),
                jackdaw_data::center_by_key(key).unwrap(),
                None,
                0.,
                &CostContext::default(),
            );
            s.areas.push(AreaId::Jokers, c);
        }
        l
    }
    const PAIR: [(&str, &str); 2] = [("c_base", "S_2"), ("c_base", "H_2")];
    fn batch(l: &Lane) -> Batch {
        Batch::new(std::slice::from_ref(l), Some(&Lane::new("PUBLIC".into()).g)).unwrap()
    }
    fn run(b: &Batch, chosen: &[i32], axes: [bool; 3], budget: usize) -> Value {
        search(
            &b.views[0],
            &b.masks[0],
            chosen,
            &json!({
                "axes":axes,"budget":budget,"seed":7,"details":true
            }),
        )
        .unwrap()
    }
    const J: [bool; 3] = [true, false, false];

    #[test]
    fn distant_move_matters_even_when_no_adjacent_gain_and_trace_matches_engine() {
        let l = fixture(&["j_duo", "j_golden", "j_joker", "j_jolly", "j_sly"], &PAIR);
        let b = batch(&l);
        let view = &b.views[0];
        let before = view.g.gs.clone();
        let v = run(&b, &[1, 0], J, 120);
        assert_eq!(v["current"], 1024.);
        assert_eq!(v["max_observed"], 1792.);
        assert_eq!(v["adjacent"].as_array().unwrap().len(), 4);
        assert!(
            v["adjacent"]
                .as_array()
                .unwrap()
                .iter()
                .all(|r| r[2] == v["current"])
        );
        assert_eq!(v["tested"], 120);
        assert_eq!(v["distinct_scores"], 4);
        assert_eq!(v["trace_replays"], 119);
        let base = original(view, &[0, 1]).unwrap();
        let mut unique = HashSet::from([base.clone()]);
        for row in v["details"].as_array().unwrap() {
            let p: Layout = serde_json::from_value(row[0].clone()).unwrap();
            assert_eq!(
                row[1],
                total(&simulate(view, &base, &p, false).unwrap()).unwrap()
            );
            assert!(unique.insert(p));
        }
        assert_eq!(unique.len(), 120);
        assert_eq!(view.g.gs, before);
    }

    #[test]
    fn copies_editions_and_interactions_never_replay() {
        for key in ["j_blueprint", "j_brainstorm", "j_baseball"] {
            let l = fixture(&[key, "j_joker", "j_duo"], &PAIR);
            let v = run(&batch(&l), &[0, 1], J, 120);
            assert_eq!(v["simulations"], 6);
            assert_eq!(v["trace_replays"], 0);
            assert!(v["distinct_scores"].as_u64().unwrap() > 1);
        }
        let mut l = fixture(&["j_golden", "j_duo"], &PAIR);
        l.g.gs.areas.get_mut(AreaId::Jokers)[0].edition = Some(Edition::new(EditionKind::Holo));
        let v = run(&batch(&l), &[0, 1], J, 120);
        assert_eq!(v["simulations"], 2);
        assert_eq!(v["distinct_scores"], 2);
    }

    #[test]
    fn fixed_play_and_held_use_physical_slots_not_pointer_order() {
        let l = fixture(
            &[],
            &[("m_mult", "S_2"), ("c_base", "S_3"), ("m_glass", "H_2")],
        );
        let b = batch(&l);
        let v = run(&b, &[2, 0], [false, true, false], 120);
        assert_eq!(v, run(&b, &[0, 2], [false, true, false], 120));
        assert_eq!(v["current"], 168.);
        assert_eq!(v["details"][0][1], 112.);
        let l = fixture(
            &["j_shoot_the_moon", "j_baron"],
            &[("c_base", "S_Q"), ("c_base", "S_2"), ("c_base", "S_K")],
        );
        let v = run(&batch(&l), &[1], [false, false, true], 120);
        assert_eq!(v["current"], 147.);
        assert_eq!(v["details"][0][1], 101.);
        assert_eq!(v["details"][0][0][PLAY], json!([1]));
    }

    #[test]
    fn permutation_budget_includes_current_and_never_crosses_a_pin() {
        let mut l = fixture(
            &[
                "j_duo", "j_joker", "j_golden", "j_jolly", "j_sly", "j_tribe",
            ],
            &PAIR,
        );
        let b = batch(&l);
        let all = run(&b, &[0, 1], J, 720);
        assert_eq!(all["tested"], 720);
        assert_eq!(all["complete"], true);
        let v = run(&b, &[0, 1], [true, true, true], 120);
        assert_eq!(v["space"], 1440);
        assert_eq!(v["tested"], 120);
        assert_eq!(v["complete"], false);
        assert_eq!(v, run(&b, &[0, 1], [true, true, true], 120));
        assert!(v["changed_axes"][3].as_u64().unwrap() > 0);
        l.g.gs.areas.get_mut(AreaId::Jokers)[2].pinned = true;
        let v = run(&batch(&l), &[0, 1], J, 720);
        assert_eq!(v["tested"], 12);
        for row in v["details"].as_array().unwrap() {
            assert_eq!(row[0][JOKERS][2], 2);
            assert!(row[0][JOKERS][0].as_u64().unwrap() < 2);
            assert!(row[0][JOKERS][1].as_u64().unwrap() < 2);
        }
    }

    #[test]
    fn bounded_joint_samples_are_distinct_even_above_factorial_overflow() {
        let base: Layout = [(0..8).collect(), (0..5).collect(), (5..32).collect()];
        let groups = [(0, 0, 8), (1, 0, 5), (2, 0, 27)];
        assert_eq!(space(&groups), None);
        for budget in [2, 9, 120, 720] {
            let p = plans(&base, &groups, budget, 99);
            assert_eq!(p[0], base);
            assert_eq!(p.into_iter().collect::<HashSet<_>>().len(), budget);
        }
    }
}
